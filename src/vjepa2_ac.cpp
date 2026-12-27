// V-JEPA 2-AC action-conditioned predictor (jepa.pred.kind == "ac").
//
// Reference: facebookresearch/vjepa2, src/models/ac_predictor.py::VisionTransformerPredictorAC
// (forward at :136-190), src/models/utils/modules.py::ACRoPEAttention (:114-262),
// ::ACBlock (:437-503) and ::build_action_block_causal_attention_mask (:12-24).  The executable
// spec is scripts/jepa_convert/selftest.py::ac_predictor_forward; docs/gguf-schema.md "vjepa2_ac".
//
//   x    = pred.embed(context)                                  # [T*HW, Dp]
//   a_t  = pred.action_embed(action_t)                          # [T, Dp]
//   s_t  = pred.state_embed(state_t)                            # [T, Dp]
//   seq  = per frame t: [a_t, s_t, x_{t,0} .. x_{t,HW-1}]       # T*(2+HW) rows   (:146-153)
//   24 pre-LN blocks, full-width attention under an action-block-causal mask, 3-D RoPE on q/k
//   seq  = seq minus the 2 conditioning rows of every frame     # [T*HW, Dp]      (:184-185)
//   out  = pred.proj(pred.norm(seq))                            # [T*HW, enc_dim] (:187-188)
//
// Two details of the reference are easy to get wrong and are what the token-id trick below buys:
//
//  * RoPE positions.  Patch token (t, h, w) is rotated on the (T, grid, grid) grid exactly as the
//    encoder's tokens are (separate_positions, modules.py:154-173).  The action and state tokens
//    are rotated on the DEPTH axis only, with pos = t, and their h/w slots are left alone
//    (modules.py:186-198: `rotate_queries_or_keys(q[..., :d_dim], pos=arange(T))`, `q[..., d_dim:]`
//    untouched).  A grid id of `t*grid*grid` has h = w = 0, whose cos/sin rows are exactly 1 and 0 —
//    the identity rotation — so ONE id list feeds jepa_rope3d_tables_ids for every row:
//        action/state of frame t -> id  t*grid*grid
//        patch (t, h, w)         -> id  t*grid*grid + h*grid + w
//    (modules.py:180-181 also rescales h/w by grid_size/H; the released checkpoint runs at its own
//    grid, where the factor is 1; the loader does not check a file against that grid yet.)
//
//  * The mask is block-causal over FRAMES, not over tokens: every row of frame t sees every row of
//    frames 0..t, including the conditioning rows (build_action_block_causal_attention_mask fills
//    whole N_T x N_T blocks).  It is built on the host and handed to jepa_attn_opts::mask, exactly
//    as src/lewm.cpp does.
//
// The K action candidates of a planning step live on the graph's batch axis (ne[3] of q/k/v), so
// attention never mixes them and one call scores K sequences; on the CPU at f32 that is bit-identical
// to K sequential calls (tests/test-predictor.cpp gates it).
#include "predictor-internal.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

// ---------------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------------
static bool ac_check(const jepa_context * ctx, const char * fn) {
    const jepa_model * m = ctx->model;
    if (!m->hp.pred.present || m->hp.pred.kind != "ac") {
        jepa_log("jepa: %s: '%s' has no action-conditioned predictor (jepa.pred.kind = '%s')\n",
                 fn, m->hp.name.c_str(), m->hp.pred.kind.c_str());
        return false;
    }
    return true;
}

jepa_rope3d_params jepa_ac_rope_params(const jepa_model & m, int n_frames) {
    const jepa_pred_hparams & p = m.hp.pred;
    jepa_rope3d_params rp;
    rp.grid_h = rp.grid_w = p.grid_size;
    rp.grid_t = n_frames;
    rp.head_dim = p.head_dim_eff();
    rp.theta = m.hp.enc.rope_theta;
    rp.interpolate = false;                       // ACRoPEAttention never interpolates
    rp.variant = p.rope_freq_layout == "interleaved" ? JEPA_ROPE3D_VJEPA2_1 : JEPA_ROPE3D_VJEPA2;
    return rp;
}

// ---------------------------------------------------------------------------------------------
// graph
// ---------------------------------------------------------------------------------------------
// shared  : [enc_dim, n_shared*HW, 1] F32 — context frames every batch item has in common (the
//           OBSERVED frames of a rollout, whose latents no candidate can change), or nullptr.
//           Projected once and broadcast over the batch instead of being replicated B times by the
//           caller: `pred.embed` is a [1408 -> 1024] matmul over 256 rows per frame, and for a
//           64-candidate planning step that is 64x the host copy, the upload and that matmul saved.
// tail    : [enc_dim, n_tail*HW, B] F32 — the per-candidate frames (what the rollout predicted),
//           or nullptr. At least one of `shared` / `tail` must be given; T = n_shared + n_tail.
// act_in  : [action_dim, T, B] F32   (always per-candidate: the last observed frame already carries
// st_in   : [state_dim,  T, B] F32    the candidate's first planned action, and both are 2 rows)
// mask    : [N, N] F16 additive block-causal mask (nullptr for T == 1) with N = T*(n_cond+HW)
// cos/sin : [head_dim, 1, N] F32
// n_out   : how many trailing frames to project (T for every prefix, 1 for the next frame only)
// returns [out_dim, n_out*HW, B] F32
ggml_tensor * jepa_build_ac(jepa_context * ctx, ggml_tensor * shared, ggml_tensor * tail,
                            ggml_tensor * act_in, ggml_tensor * st_in,
                            ggml_tensor * mask, ggml_tensor * cos_t, ggml_tensor * sin_t, int n_out) {
    const jepa_model * m = ctx->model;
    const jepa_pred_hparams & p = m->hp.pred;
    ggml_context * g = ctx->ctx_g;
    const int64_t Dp = p.embed_dim;
    const int64_t HW = (int64_t) p.grid_size * p.grid_size;
    const int64_t K = p.n_cond_tokens;
    const int64_t T = act_in->ne[1];
    const int64_t B = act_in->ne[2];
    GGML_ASSERT(shared || tail);

    // 1. context projection and the two conditioning streams
    ggml_tensor * ew = m->require("pred.embed.weight");
    ggml_tensor * eb = m->get("pred.embed.bias");
    ggml_tensor * x = nullptr;
    if (shared) {
        x = jepa_build_linear(g, shared, ew, eb);                  // [Dp, n_shared*HW, 1]
        if (B > 1) x = ggml_repeat_4d(g, x, Dp, x->ne[1], B, 1);   // broadcast over the candidates
    }
    if (tail) {
        ggml_tensor * xt = jepa_build_linear(g, tail, ew, eb);     // [Dp, n_tail*HW, B]
        x = x ? ggml_concat(g, x, xt, 1) : xt;
    }
    ggml_tensor * a = jepa_build_linear(g, act_in, m->require("pred.action_embed.weight"), m->get("pred.action_embed.bias"));
    ggml_tensor * s = jepa_build_linear(g, st_in,  m->require("pred.state_embed.weight"),  m->get("pred.state_embed.bias"));

    // 2. interleave: [Dp, K, T, B] conditioning rows in front of [Dp, HW, T, B] patch rows.
    //    ggml_concat on axis 1 of the 4-D views IS the reference's
    //    `torch.cat([a, s, x], dim=2).flatten(1, 2)` (ac_predictor.py:148-153) — same row order,
    //    one node per stream instead of one per frame.
    ggml_tensor * cond = ggml_concat(g, ggml_reshape_4d(g, a, Dp, 1, T, B),
                                        ggml_reshape_4d(g, s, Dp, 1, T, B), 1);   // [Dp, 2, T, B]
    ggml_tensor * seq = ggml_concat(g, cond, ggml_reshape_4d(g, x, Dp, HW, T, B), 1);  // [Dp, K+HW, T, B]
    const int64_t N = T * (K + HW);
    seq = ggml_reshape_3d(g, seq, Dp, N, B);

    // 3. blocks
    jepa_block_opts opts;
    opts.ln_eps = p.ln_eps;
    opts.act = p.act;
    opts.n_head = p.n_head;
    opts.head_dim = p.head_dim_eff();
    opts.attn.flash = ctx->params.use_flash_attn;
    opts.attn.kv_type = jepa_context_kv_type(ctx);
    if (opts.attn.flash && !jepa_gpu_flash_ok(ctx, opts.head_dim)) opts.attn.flash = false;
    opts.attn.mask = mask;
    opts.qk_hook = [&](ggml_context * gc, ggml_tensor * t, bool /*is_k*/) {
        return jepa_rope3d_apply(gc, t, cos_t, sin_t);
    };
    for (int i = 0; i < p.n_layer; i++) {
        seq = jepa_build_block(g, seq, m->pred_layers[i], opts);
    }

    // 4. drop the conditioning rows of every frame, keeping the last `n_out` frames.
    //    A [Dp, HW, n_out, B] view of the [Dp, K+HW, T, B] block, offset by K rows and by the
    //    (T - n_out) leading frames — the reference's `x[:, :, cond_tokens:, :]` (ac_predictor.py:185).
    ggml_tensor * s4 = ggml_reshape_4d(g, seq, Dp, K + HW, T, B);
    ggml_tensor * rows = ggml_cont(g, ggml_view_4d(g, s4, Dp, HW, n_out, B,
                                                   s4->nb[1], s4->nb[2], s4->nb[3],
                                                   (size_t) K * s4->nb[1] + (size_t) (T - n_out) * s4->nb[2]));
    rows = ggml_reshape_3d(g, rows, Dp, (int64_t) n_out * HW, B);

    // 5. final norm and projection back to the encoder width
    rows = jepa_build_layer_norm(g, rows, m->require("pred.norm.weight"), m->get("pred.norm.bias"), p.ln_eps);
    ggml_tensor * out = jepa_build_linear(g, rows, m->require("pred.proj.weight"), m->get("pred.proj.bias"));
    ggml_set_name(out, "ac_predictor_out");
    ggml_set_output(out);
    return out;
}

// ---------------------------------------------------------------------------------------------
// introspection
// ---------------------------------------------------------------------------------------------
extern "C" int jepa_ac_tokens_per_frame(const jepa_model * model) {
    if (!model || !model->hp.pred.present || model->hp.pred.kind != "ac") return 0;
    return model->hp.pred.grid_size * model->hp.pred.grid_size;
}
extern "C" int jepa_ac_action_dim(const jepa_model * model) {
    if (!model || !model->hp.pred.present || model->hp.pred.kind != "ac") return 0;
    return model->hp.pred.action_dim;
}
extern "C" int jepa_ac_state_dim(const jepa_model * model) {
    if (!model || !model->hp.pred.present || model->hp.pred.kind != "ac") return 0;
    return model->hp.pred.state_dim;
}
extern "C" int jepa_ac_max_frames(const jepa_model * model) {
    if (!model || !model->hp.pred.present || model->hp.pred.kind != "ac") return 0;
    return model->hp.pred.n_frames;
}
extern "C" bool jepa_ac_normalize_reps(const jepa_model * model) {
    if (!model || !model->hp.pred.present || model->hp.pred.kind != "ac") return false;
    return model->hp.pred.normalize_reps;
}

extern "C" void jepa_ac_normalize(const jepa_model * model, float * rows, int64_t n_rows, int64_t dim) {
    if (!rows || n_rows <= 0 || dim <= 0) return;
    const float eps = model && model->hp.pred.present ? model->hp.pred.norm_reps_eps : 1e-5f;
    for (int64_t r = 0; r < n_rows; r++) {
        float * v = rows + r * dim;
        double mu = 0;
        for (int64_t i = 0; i < dim; i++) mu += v[i];
        mu /= (double) dim;
        double var = 0;
        for (int64_t i = 0; i < dim; i++) { const double d = v[i] - mu; var += d * d; }
        var /= (double) dim;
        const float inv = 1.0f / sqrtf((float) var + eps);
        for (int64_t i = 0; i < dim; i++) v[i] = (float) ((v[i] - (float) mu) * inv);
    }
}

// Meta's pose update, notebooks/utils/mpc_utils.py::compute_new_pose (:166-190):
//   xyz      += action[0:3]
//   rotation  = R(action[3:6]) @ R(pose[3:6]), both scipy Rotation.from_euler("xyz") (LOWERCASE =
//               EXTRINSIC, i.e. R = Rz(c) Ry(b) Rx(a)), then decomposed back to extrinsic xyz
//   gripper   = clip(pose[6] + action[6], 0, 1)
// The decomposition of R = Rz(c) Ry(b) Rx(a) is b = asin(-R20), a = atan2(R21, R22),
// c = atan2(R10, R00); at |R20| = 1 (gimbal lock) scipy pins the third angle to 0, which is the
// branch below. Verified against scipy on random poses in scripts/parity/dump_reference.py (max |d| is
// recorded in the vjepa2-ac-vitg manifest).
extern "C" void jepa_ac_next_state(const jepa_model * model, const float * state, const float * action,
                                   float * out) {
    const int dim = model ? jepa_ac_state_dim(model) : 7;
    if (!state || !action || !out || dim < 7) {
        if (out && state && dim > 0) memcpy(out, state, (size_t) dim * sizeof(float));
        return;
    }
    auto euler_to_mat = [](const float * e, double R[3][3]) {
        const double ca = cos(e[0]), sa = sin(e[0]);
        const double cb = cos(e[1]), sb = sin(e[1]);
        const double cc = cos(e[2]), sc = sin(e[2]);
        R[0][0] = cb * cc; R[0][1] = sa * sb * cc - ca * sc; R[0][2] = ca * sb * cc + sa * sc;
        R[1][0] = cb * sc; R[1][1] = sa * sb * sc + ca * cc; R[1][2] = ca * sb * sc - sa * cc;
        R[2][0] = -sb;     R[2][1] = sa * cb;                R[2][2] = ca * cb;
    };
    double Rp[3][3], Rd[3][3], R[3][3];
    euler_to_mat(state + 3, Rp);
    euler_to_mat(action + 3, Rd);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            R[i][j] = Rd[i][0] * Rp[0][j] + Rd[i][1] * Rp[1][j] + Rd[i][2] * Rp[2][j];
        }
    }
    double s = -R[2][0];
    if (s > 1.0) s = 1.0;
    if (s < -1.0) s = -1.0;
    const double beta = asin(s);
    double alpha, gamma;
    if (fabs(s) < 1.0 - 1e-9) {
        alpha = atan2(R[2][1], R[2][2]);
        gamma = atan2(R[1][0], R[0][0]);
    } else {   // gimbal lock: only alpha -/+ gamma is determined; scipy reports gamma = 0
        alpha = atan2(-R[1][2], R[1][1]);
        gamma = 0.0;
    }
    for (int i = 0; i < 3; i++) out[i] = state[i] + action[i];
    out[3] = (float) alpha;
    out[4] = (float) beta;
    out[5] = (float) gamma;
    float grip = state[6] + action[6];
    if (grip < 0.0f) grip = 0.0f;
    if (grip > 1.0f) grip = 1.0f;
    out[6] = grip;
    for (int i = 7; i < dim; i++) out[i] = state[i];
}

extern "C" void jepa_ac_energy(const float * pred, const float * goal, int n_batch,
                               int64_t n_rows, int64_t dim, float * out) {
    if (!pred || !goal || !out || n_batch <= 0 || n_rows <= 0 || dim <= 0) return;
    const int64_t per = n_rows * dim;
    for (int b = 0; b < n_batch; b++) {
        const float * a = pred + (int64_t) b * per;
        double acc = 0;
        for (int64_t i = 0; i < per; i++) acc += std::fabs((double) a[i] - (double) goal[i]);
        out[b] = (float) (acc / (double) per);
    }
}

// ---------------------------------------------------------------------------------------------
// one predictor call
// ---------------------------------------------------------------------------------------------
// One predictor call.
//   shared_rows / n_shared : context frames common to every batch item (device-resident when
//                            `shared_dev` is given, otherwise uploaded from `shared_rows`)
//   tail_rows / n_tail     : per-candidate frames, [n_batch, n_tail*HW, enc_dim]
static int ac_predict_split(jepa_context * ctx, ggml_tensor * shared_dev, const float * shared_rows,
                            int n_shared, const float * tail_rows, int n_tail, int n_batch,
                            const float * actions, const float * states, int n_out, jepa_output * out) {
    const jepa_model * m = ctx->model;
    const jepa_pred_hparams & p = m->hp.pred;
    const int64_t enc_dim = m->hp.enc.embed_dim;
    const int64_t Dp = p.embed_dim;
    const int64_t HW = (int64_t) p.grid_size * p.grid_size;
    const int64_t K = p.n_cond_tokens;
    const int64_t A = p.action_dim, S = p.state_dim;
    const int64_t T = (int64_t) n_shared + n_tail, B = n_batch;
    const int n_frames = (int) T;

    if (T <= 0 || B <= 0) {
        jepa_log("jepa: jepa_ac_predict: need n_frames > 0 and n_batch > 0 (got %d / %d)\n", n_frames, n_batch);
        return -1;
    }
    // The interleave in jepa_build_ac builds exactly the two rows the released checkpoint has --
    // action, then state. Meta's `use_extrinsics=True` variant would add a third
    // (`extrinsics_encoder`), which no released file sets and which this graph does not build; a file
    // declaring one would otherwise get a sequence short of what its mask and its RoPE ids describe.
    if (K != 2) {
        jepa_log("jepa: jepa_ac_predict: jepa.pred.n_cond_tokens is %lld, but this graph builds exactly "
                 "2 conditioning rows per frame (%s) -- an extrinsics-conditioned predictor is not "
                 "implemented\n", (long long) K,
                 p.cond_order.empty() ? "action,state" : p.cond_order.c_str());
        return -1;
    }
    if (p.n_frames > 0 && T > p.n_frames) {
        jepa_log("jepa: jepa_ac_predict: %d context frames, but the predictor's block-causal mask was "
                 "built for %d frame slots (jepa.pred.n_frames)\n", n_frames, p.n_frames);
        return -1;
    }
    const int64_t N = T * (K + HW);
    // Everything below is the caller's arithmetic, so it is checked against the same
    // $JEPA_MAX_GRAPH_MIB ceiling jepa_encode and jepa_predict apply. The mask is the one N^2 term.
    {
        const double per_row = 3.0 * Dp + (double) p.ffn_dim + 8.0 * Dp;
        const double need = (double) N * (double) B * per_row * sizeof(float)
                          + 2.0 * (double) N * (double) N;    // the F16 mask
        const size_t budget = ctx->max_graph_bytes ? ctx->max_graph_bytes : JEPA_DEFAULT_MAX_GRAPH_BYTES;
        if (need >= (double) budget) {
            jepa_log("jepa: jepa_ac_predict: %lld frames x %lld candidates is %lld rows and needs about "
                     "%.1f MiB of graph memory, over the %.1f MiB limit — raise $JEPA_MAX_GRAPH_MIB, "
                     "shorten the context or score fewer candidates per call\n",
                     (long long) T, (long long) B, (long long) N, need / (1024.0 * 1024.0),
                     (double) budget / (1024.0 * 1024.0));
            return -1;
        }
    }
    if (!ctx->params.use_flash_attn || !jepa_gpu_flash_ok(ctx, p.head_dim_eff())) {
        if (!jepa_gpu_naive_attn_fits(ctx, N * B, p.n_head, "the AC predictor")) return -1;
    }

    // RoPE ids: conditioning rows of frame t sit at h = w = 0, whose rotation is the identity, so
    // they get exactly the depth-only rotation the reference applies to them (file header).
    std::vector<int32_t> ids((size_t) N);
    {
        size_t r = 0;
        for (int64_t t = 0; t < T; t++) {
            const int32_t base = (int32_t) (t * HW);
            for (int64_t c = 0; c < K; c++) ids[r++] = base;
            for (int64_t i = 0; i < HW; i++) ids[r++] = base + (int32_t) i;
        }
    }
    const jepa_rope3d_params rp = jepa_ac_rope_params(*m, (int) T);
    std::vector<float> cosv, sinv;
    jepa_rope3d_tables_ids(rp, ids.data(), (int) ids.size(), cosv, sinv);

    // Host-built block-causal mask over frames: row block t sees key blocks 0..t
    // (build_action_block_causal_attention_mask, modules.py:12-24). F16 serves both
    // ggml_flash_attn_ext (which requires it) and ggml_soft_max_ext (docs/ggml-notes.md §2).
    std::vector<ggml_fp16_t> mdata;
    const bool want_mask = T > 1 && p.frame_causal;
    if (want_mask) {
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
        mdata.assign((size_t) N * N, ninf);
        const int64_t NT = K + HW;
        for (int64_t t1 = 0; t1 < T; t1++) {
            for (int64_t i = 0; i < NT; i++) {
                ggml_fp16_t * row = mdata.data() + (size_t) (t1 * NT + i) * N;
                for (int64_t j = 0; j < (t1 + 1) * NT; j++) row[j] = zero;
            }
        }
    }

    const size_t nodes = (size_t) p.n_layer * 128 + 512;
    jepa_graph_begin(ctx, nodes);
    ggml_context * g = ctx->ctx_g;
    // The shared prefix is either a tensor the caller already owns on the device (a cached context
    // handle) or a graph input filled from `shared_rows`.
    ggml_tensor * shared = shared_dev;
    if (!shared && n_shared > 0) {
        shared = ggml_new_tensor_3d(g, GGML_TYPE_F32, enc_dim, (int64_t) n_shared * HW, 1);
        ggml_set_name(shared, "ac_context_shared");
        ggml_set_input(shared);
    }
    ggml_tensor * tail = nullptr;
    if (n_tail > 0) {
        tail = ggml_new_tensor_3d(g, GGML_TYPE_F32, enc_dim, (int64_t) n_tail * HW, B);
        ggml_set_name(tail, "ac_context_tail");
        ggml_set_input(tail);
    }
    ggml_tensor * act_in = ggml_new_tensor_3d(g, GGML_TYPE_F32, A, T, B);
    ggml_tensor * st_in  = ggml_new_tensor_3d(g, GGML_TYPE_F32, S, T, B);
    ggml_set_name(act_in, "ac_action");
    ggml_set_name(st_in,  "ac_state");
    ggml_set_input(act_in);
    ggml_set_input(st_in);
    ggml_tensor * mask = nullptr;
    if (want_mask) {
        mask = ggml_new_tensor_2d(g, GGML_TYPE_F16, N, N);
        ggml_set_input(mask);
    }
    ggml_tensor * cos_t = ggml_new_tensor_3d(g, GGML_TYPE_F32, rp.head_dim, 1, N);
    ggml_tensor * sin_t = ggml_new_tensor_3d(g, GGML_TYPE_F32, rp.head_dim, 1, N);
    ggml_set_input(cos_t);
    ggml_set_input(sin_t);

    ggml_tensor * y = jepa_build_ac(ctx, shared, tail, act_in, st_in, mask, cos_t, sin_t, n_out);
    if (!y) return -1;
    ggml_build_forward_expand(ctx->gf, y);
    if (!jepa_graph_alloc(ctx)) return -1;
    if (shared && !shared_dev) {
        ggml_backend_tensor_set(shared, shared_rows, 0, (size_t) enc_dim * n_shared * HW * sizeof(float));
    }
    if (tail) {
        ggml_backend_tensor_set(tail, tail_rows, 0, (size_t) enc_dim * n_tail * HW * B * sizeof(float));
    }
    ggml_backend_tensor_set(act_in, actions, 0, (size_t) A * T * B * sizeof(float));
    ggml_backend_tensor_set(st_in,  states,  0, (size_t) S * T * B * sizeof(float));
    if (mask) ggml_backend_tensor_set(mask, mdata.data(), 0, mdata.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(cos_t, cosv.data(), 0, cosv.size() * sizeof(float));
    ggml_backend_tensor_set(sin_t, sinv.data(), 0, sinv.size() * sizeof(float));
    if (jepa_graph_compute(ctx) != 0) return -1;

    out->n_tokens = (int64_t) n_out * HW * B;
    out->dim = y->ne[0];
    out->data = (float *) malloc(ggml_nbytes(y));
    if (!out->data) return -1;
    ggml_backend_tensor_get(y, out->data, 0, ggml_nbytes(y));
    return 0;
}

// jepa_ac_predict / _predict_all: the whole context is the caller's and differs per item, so it all
// goes down the per-candidate path.
static int ac_predict(jepa_context * ctx, const float * context, int n_frames, int n_batch,
                      const float * actions, const float * states, int n_out, jepa_output * out) {
    return ac_predict_split(ctx, nullptr, nullptr, 0, context, n_frames, n_batch,
                            actions, states, n_out, out);
}

static int ac_entry(jepa_context * ctx, const float * context, int n_frames, int n_batch,
                    const float * actions, const float * states, bool all_frames, jepa_output * out,
                    const char * fn) {
    if (!ctx || !context || !actions || !states || !out) return -1;
    if (!ac_check(ctx, fn)) return -1;
    return ac_predict(ctx, context, n_frames, n_batch, actions, states,
                      all_frames ? n_frames : 1, out);
}

extern "C" int jepa_ac_predict(jepa_context * ctx, const float * context, int n_frames, int n_batch,
                               const float * actions, const float * states, jepa_output * out) {
    return ac_entry(ctx, context, n_frames, n_batch, actions, states, false, out, "jepa_ac_predict");
}

extern "C" int jepa_ac_predict_all(jepa_context * ctx, const float * context, int n_frames, int n_batch,
                                   const float * actions, const float * states, jepa_output * out) {
    return ac_entry(ctx, context, n_frames, n_batch, actions, states, true, out, "jepa_ac_predict_all");
}

// ---------------------------------------------------------------------------------------------
// rollout
// ---------------------------------------------------------------------------------------------
// The engine behind every rollout entry point.
//   seed_dev    : device-resident [enc_dim, n_seed*HW] latents of the observed frames (a cached
//                 context handle), or nullptr to upload `seed_rows` once per step instead
//   seed_rows   : [n_seed*HW, enc_dim] host copy, used when seed_dev is null
//   seed_actions: [n_seed-1, action_dim] the actions BETWEEN the observed frames, or nullptr to
//                 reuse each candidate's first planned action for them
//   seed_states : [n_seed, state_dim] the poses AT the observed frames
//   actions     : [n_cand * horizon, action_dim];  states: [n_cand * horizon, state_dim] or nullptr
//   out         : [n_cand * horizon * HW, enc_dim]
static int ac_rollout(jepa_context * ctx, ggml_tensor * seed_dev, const float * seed_rows, int n_seed,
                      const float * seed_actions, const float * seed_states,
                      const float * actions, const float * states,
                      int n_cand, int horizon, float * out, const char * fn) {
    const jepa_model * m = ctx->model;
    const jepa_pred_hparams & p = m->hp.pred;
    const int64_t enc_dim = m->hp.enc.embed_dim;
    const int64_t HW = (int64_t) p.grid_size * p.grid_size;
    const int64_t A = p.action_dim, S = p.state_dim;
    if (n_seed <= 0 || n_cand <= 0 || horizon <= 0) {
        jepa_log("jepa: %s: need n_seed > 0, n_cand > 0 and horizon > 0 (got %d / %d / %d)\n",
                 fn, n_seed, n_cand, horizon);
        return -1;
    }
    const int64_t n_seq = (int64_t) n_seed + horizon - 1;   // frames the last step conditions on
    if (p.n_frames > 0 && n_seq > p.n_frames) {
        jepa_log("jepa: %s: %d seed frames + %d steps reaches a %lld-frame context, over the "
                 "predictor's %d frame slots (jepa.pred.n_frames)\n", fn, n_seed, horizon,
                 (long long) n_seq, p.n_frames);
        return -1;
    }
    // Only the per-candidate tail is replicated, so this is the buffer that scales with n_cand.
    const size_t budget = ctx->max_graph_bytes ? ctx->max_graph_bytes : JEPA_DEFAULT_MAX_GRAPH_BYTES;
    const double tail_bytes = (double) n_cand * (horizon - 1) * HW * enc_dim * sizeof(float);
    if (tail_bytes >= (double) budget) {
        jepa_log("jepa: %s: %d candidates x %d predicted frames x %lld tokens need %.1f MiB "
                 "for the rollout buffer alone, over the %.1f MiB limit ($JEPA_MAX_GRAPH_MIB)\n",
                 fn, n_cand, horizon - 1, (long long) HW, tail_bytes / (1024.0 * 1024.0),
                 (double) budget / (1024.0 * 1024.0));
        return -1;
    }

    const int64_t per_frame = HW * enc_dim;
    const int64_t n_tail_max = horizon - 1;          // predicted frames the last step conditions on
    // Per-candidate tail (the predicted frames only); the observed prefix is shared and never copied.
    // At horizon 1 there is no tail at all -- nothing is ever fed back -- and allocating one anyway
    // costs n_cand * tokens_per_frame * enc_dim floats for nothing (144 MiB at the CEM defaults).
    std::vector<float> tail;
    if (n_tail_max > 0) tail.resize((size_t) n_cand * n_tail_max * per_frame);
    std::vector<float> st((size_t) n_cand * n_seq * S);
    std::vector<float> act((size_t) n_cand * n_seq * A);
    for (int c = 0; c < n_cand; c++) {
        memcpy(st.data() + (size_t) c * n_seq * S, seed_states, (size_t) n_seed * S * sizeof(float));
    }

    double total_ms = 0;
    std::vector<float> act_buf, st_buf;
    for (int step = 0; step < horizon; step++) {
        const int64_t T = (int64_t) n_seed + step;       // context frames for this step
        const int64_t n_tail = T - n_seed;               // of which predicted
        // Frame j carries the action that drives the step it starts and the pose AT frame j.
        // Observed frames before the last take `seed_actions` (real history) when the caller has it;
        // the last observed frame is where planning starts, so it takes the candidate's action 0.
        for (int c = 0; c < n_cand; c++) {
            float * ac = act.data() + (size_t) c * n_seq * A;
            float * sc = st.data() + (size_t) c * n_seq * S;
            for (int64_t j = 0; j < T; j++) {
                if (j < (int64_t) n_seed - 1) {
                    if (seed_actions) memcpy(ac + j * A, seed_actions + j * A, (size_t) A * sizeof(float));
                    else              memcpy(ac + j * A, actions + (size_t) c * horizon * A, (size_t) A * sizeof(float));
                    continue;
                }
                int64_t k = j - ((int64_t) n_seed - 1);
                if (k > (int64_t) step) k = step;
                memcpy(ac + j * A, actions + ((size_t) c * horizon + k) * A, (size_t) A * sizeof(float));
                if (j >= n_seed) {
                    // Pose of the frame this step produced: the caller's, or Meta's own update
                    // (compute_new_pose of the previous pose and the action that drove that step).
                    if (states) {
                        memcpy(sc + j * S, states + ((size_t) c * horizon + (j - n_seed)) * S,
                               (size_t) S * sizeof(float));
                    } else {
                        jepa_ac_next_state(m, sc + (j - 1) * S, ac + (j - 1) * A, sc + j * S);
                    }
                }
            }
        }
        act_buf.resize((size_t) n_cand * T * A);
        st_buf.resize((size_t) n_cand * T * S);
        for (int c = 0; c < n_cand; c++) {
            memcpy(act_buf.data() + (size_t) c * T * A, act.data() + (size_t) c * n_seq * A,
                   (size_t) T * A * sizeof(float));
            memcpy(st_buf.data() + (size_t) c * T * S, st.data() + (size_t) c * n_seq * S,
                   (size_t) T * S * sizeof(float));
        }
        // The tail rows have to be contiguous per candidate for this step's length, which they are:
        // candidate c owns slots [c*n_tail_max, c*n_tail_max + n_tail).
        std::vector<float> tail_buf;
        const float * tail_ptr = nullptr;
        if (n_tail > 0) {
            if (n_tail == n_tail_max) {
                tail_ptr = tail.data();
            } else {
                tail_buf.resize((size_t) n_cand * n_tail * per_frame);
                for (int c = 0; c < n_cand; c++) {
                    memcpy(tail_buf.data() + (size_t) c * n_tail * per_frame,
                           tail.data() + (size_t) c * n_tail_max * per_frame,
                           (size_t) n_tail * per_frame * sizeof(float));
                }
                tail_ptr = tail_buf.data();
            }
        }
        jepa_output step_out = {};
        if (ac_predict_split(ctx, seed_dev, seed_rows, n_seed, tail_ptr, (int) n_tail, n_cand,
                             act_buf.data(), st_buf.data(), 1, &step_out) != 0) {
            return -1;
        }
        total_ms += ctx->last_compute_ms;
        // step_out is [n_cand * HW, enc_dim]: the next frame of every candidate.
        if (p.normalize_reps) jepa_ac_normalize(m, step_out.data, (int64_t) n_cand * HW, enc_dim);
        for (int c = 0; c < n_cand; c++) {
            const float * pred = step_out.data + (size_t) c * per_frame;
            memcpy(out + ((size_t) c * horizon + step) * per_frame, pred, (size_t) per_frame * sizeof(float));
            if (n_tail < n_tail_max) {
                memcpy(tail.data() + ((size_t) c * n_tail_max + n_tail) * per_frame, pred,
                       (size_t) per_frame * sizeof(float));
            }
        }
        free(step_out.data);
    }
    ctx->last_compute_ms = total_ms;
    return 0;
}

extern "C" int jepa_ac_rollout_ex(jepa_context * ctx, const float * context, int n_seed,
                                  const float * seed_actions, const float * seed_states,
                                  const float * actions, const float * states,
                                  int n_cand, int horizon, float * out) {
    if (!ctx || !context || !seed_states || !actions || !out) return -1;
    if (!ac_check(ctx, "jepa_ac_rollout_ex")) return -1;
    return ac_rollout(ctx, nullptr, context, n_seed, seed_actions, seed_states, actions, states,
                      n_cand, horizon, out, "jepa_ac_rollout_ex");
}

extern "C" int jepa_ac_rollout(jepa_context * ctx, const float * context, int n_seed,
                               const float * seed_states, const float * actions, const float * states,
                               int n_cand, int horizon, float * out) {
    return jepa_ac_rollout_ex(ctx, context, n_seed, nullptr, seed_states, actions, states,
                              n_cand, horizon, out);
}

// ---------------------------------------------------------------------------------------------
// cached context (plan item 7.2)
// ---------------------------------------------------------------------------------------------
// A planner encodes once and then scores thousands of candidate action sequences against that one
// encode, over many CEM iterations and many receding-horizon steps. The observed frames are the same
// bytes every time, so the handle keeps them ON THE DEVICE and the graph references that tensor
// directly: no host replication across the K candidates, no re-upload per step, and `pred.embed` runs
// on them once per graph instead of K times.
struct jepa_ac_context {
    jepa_context *        owner   = nullptr;
    ggml_context *        ctx     = nullptr;   // tensor metadata (no_alloc)
    ggml_backend_buffer_t buf     = nullptr;   // the latent bytes, on the compute device
    ggml_tensor *         slab    = nullptr;   // [enc_dim, cap*HW] F32
    ggml_tensor *         view    = nullptr;   // [enc_dim, n_frames*HW, 1] over the used part
    int                   n_frames = 0;
    int                   cap      = 0;
    std::vector<float>    actions;             // [cap, action_dim] history between the frames
    std::vector<float>    states;              // [cap, state_dim]  pose at each frame
};

// Point `view` at the slab's first n_frames frames: [enc_dim, n*HW, 1].
//
// This is called once per _new / _update / _trim, and it must NOT allocate: a ggml_context is a bump
// allocator that never frees, so creating a fresh ggml_view_3d each time would walk off the end of
// the pool and abort inside ggml_new_object() — which is exactly what a receding-horizon planner
// does, one _update per observation. The view object is therefore created once, immediately after
// the backend buffer exists (so its data pointer is valid), and afterwards only its extents move.
// ne[0] and the data pointer never change; ne[1] is the row count and nb[2]/nb[3] follow from it.
static void ac_ctx_review(jepa_ac_context * h) {
    const jepa_pred_hparams & p = h->owner->model->hp.pred;
    const int64_t HW = (int64_t) p.grid_size * p.grid_size;
    const int64_t D = h->owner->model->hp.enc.embed_dim;
    const int64_t rows = (int64_t) h->n_frames * HW;
    if (!h->view) {
        h->view = ggml_view_3d(h->ctx, h->slab, D, rows, 1,
                               h->slab->nb[1], h->slab->nb[1] * rows, 0);
        return;
    }
    h->view->ne[1] = rows;
    h->view->nb[2] = h->slab->nb[1] * rows;
    h->view->nb[3] = h->view->nb[2];
}

extern "C" jepa_ac_context * jepa_ac_context_new(jepa_context * ctx, const float * latents, int n_frames,
                                                 const float * actions, const float * states) {
    if (!ctx || !latents || !states || n_frames <= 0) return nullptr;
    if (!ac_check(ctx, "jepa_ac_context_new")) return nullptr;
    const jepa_model * m = ctx->model;
    const jepa_pred_hparams & p = m->hp.pred;
    const int64_t HW = (int64_t) p.grid_size * p.grid_size;
    const int64_t D = m->hp.enc.embed_dim;
    const int cap = p.n_frames > 0 ? p.n_frames : n_frames;
    if (n_frames > cap) {
        jepa_log("jepa: jepa_ac_context_new: %d frames, but the predictor has %d frame slots "
                 "(jepa.pred.n_frames)\n", n_frames, cap);
        return nullptr;
    }
    const double bytes = (double) cap * HW * D * sizeof(float);
    const size_t budget = ctx->max_graph_bytes ? ctx->max_graph_bytes : JEPA_DEFAULT_MAX_GRAPH_BYTES;
    if (bytes >= (double) budget) {
        jepa_log("jepa: jepa_ac_context_new: %d frame slots of %lld tokens need %.1f MiB on the device, "
                 "over the %.1f MiB limit ($JEPA_MAX_GRAPH_MIB)\n", cap, (long long) HW,
                 bytes / (1024.0 * 1024.0), (double) budget / (1024.0 * 1024.0));
        return nullptr;
    }

    jepa_ac_context * h = new jepa_ac_context();
    h->owner = ctx;
    h->cap = cap;
    h->n_frames = n_frames;
    // Two tensors ever live here: the slab and the one view ac_ctx_review keeps re-pointing. The
    // headroom is for the ggml_context's own bookkeeping, not for growth — nothing below allocates
    // per frame, which is the point (see ac_ctx_review).
    ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
    h->ctx = ggml_init(ip);
    if (!h->ctx) { delete h; return nullptr; }
    h->slab = ggml_new_tensor_2d(h->ctx, GGML_TYPE_F32, D, (int64_t) cap * HW);
    ggml_set_name(h->slab, "ac_cached_context");
    h->buf = ggml_backend_alloc_ctx_tensors(h->ctx, ctx->backend);
    if (!h->buf) {
        jepa_log("jepa: jepa_ac_context_new: cannot allocate %.1f MiB on %s\n",
                 bytes / (1024.0 * 1024.0), jepa_model_device_name(m));
        ggml_free(h->ctx);
        delete h;
        return nullptr;
    }
    ggml_backend_tensor_set(h->slab, latents, 0, (size_t) n_frames * HW * D * sizeof(float));
    ac_ctx_review(h);
    h->actions.assign((size_t) cap * p.action_dim, 0.0f);
    h->states.assign((size_t) cap * p.state_dim, 0.0f);
    memcpy(h->states.data(), states, (size_t) n_frames * p.state_dim * sizeof(float));
    if (actions && n_frames > 1) {
        memcpy(h->actions.data(), actions, (size_t) (n_frames - 1) * p.action_dim * sizeof(float));
    }
    return h;
}

extern "C" void jepa_ac_context_free(jepa_ac_context * h) {
    if (!h) return;
    if (h->buf) ggml_backend_buffer_free(h->buf);
    if (h->ctx) ggml_free(h->ctx);
    delete h;
}

extern "C" int jepa_ac_context_n_frames(const jepa_ac_context * h) { return h ? h->n_frames : 0; }
extern "C" int jepa_ac_context_capacity(const jepa_ac_context * h) { return h ? h->cap : 0; }

extern "C" int jepa_ac_context_update(jepa_ac_context * h, const float * latents, const float * action,
                                      const float * state) {
    if (!h || !latents || !action || !state) return -1;
    const jepa_model * m = h->owner->model;
    const jepa_pred_hparams & p = m->hp.pred;
    const int64_t HW = (int64_t) p.grid_size * p.grid_size;
    const int64_t D = m->hp.enc.embed_dim;
    if (h->n_frames >= h->cap) {
        jepa_log("jepa: jepa_ac_context_update: the handle holds %d frames, its capacity (and the "
                 "predictor's frame slots) is %d — call jepa_ac_context_trim first\n", h->n_frames, h->cap);
        return -1;
    }
    ggml_backend_tensor_set(h->slab, latents, (size_t) h->n_frames * HW * D * sizeof(float),
                            (size_t) HW * D * sizeof(float));
    memcpy(h->actions.data() + (size_t) (h->n_frames - 1) * p.action_dim, action,
           (size_t) p.action_dim * sizeof(float));
    memcpy(h->states.data() + (size_t) h->n_frames * p.state_dim, state,
           (size_t) p.state_dim * sizeof(float));
    h->n_frames++;
    ac_ctx_review(h);
    return 0;
}

extern "C" int jepa_ac_context_trim(jepa_ac_context * h, int n_keep) {
    if (!h || n_keep <= 0) return -1;
    if (n_keep >= h->n_frames) return 0;
    const jepa_model * m = h->owner->model;
    const jepa_pred_hparams & p = m->hp.pred;
    const int64_t HW = (int64_t) p.grid_size * p.grid_size;
    const int64_t D = m->hp.enc.embed_dim;
    const int drop = h->n_frames - n_keep;
    // Shift the kept frames to the front. A device round-trip, but a planner does this once per
    // observation, not once per candidate.
    std::vector<float> keep((size_t) n_keep * HW * D);
    ggml_backend_tensor_get(h->slab, keep.data(), (size_t) drop * HW * D * sizeof(float),
                            keep.size() * sizeof(float));
    ggml_backend_tensor_set(h->slab, keep.data(), 0, keep.size() * sizeof(float));
    memmove(h->actions.data(), h->actions.data() + (size_t) drop * p.action_dim,
            (size_t) (n_keep - 1) * p.action_dim * sizeof(float));
    memmove(h->states.data(), h->states.data() + (size_t) drop * p.state_dim,
            (size_t) n_keep * p.state_dim * sizeof(float));
    h->n_frames = n_keep;
    ac_ctx_review(h);
    return 0;
}

extern "C" int jepa_ac_rollout_cached(jepa_context * ctx, jepa_ac_context * h,
                                      const float * actions, const float * states,
                                      int n_cand, int horizon, float * out) {
    if (!ctx || !h || !actions || !out) return -1;
    if (!ac_check(ctx, "jepa_ac_rollout_cached")) return -1;
    if (h->owner != ctx) {
        jepa_log("jepa: jepa_ac_rollout_cached: the handle was built for a different jepa_context; its "
                 "latents live on that context's device\n");
        return -1;
    }
    const jepa_pred_hparams & p = ctx->model->hp.pred;
    return ac_rollout(ctx, h->view, nullptr, h->n_frames,
                      h->n_frames > 1 ? h->actions.data() : nullptr, h->states.data(),
                      actions, states, n_cand, horizon, out, "jepa_ac_rollout_cached");
    (void) p;
}

// ---------------------------------------------------------------------------------------------
// CEM planner (plan item 7.2)
// ---------------------------------------------------------------------------------------------
// A line-for-line port of notebooks/utils/mpc_utils.py::cem (:28-163), the loop V-JEPA 2-AC's paper
// plans with. Per iteration it samples `samples` action trajectories from a diagonal Gaussian, rolls
// them all out through the world model in ONE batched graph per horizon step, scores the final frame
// against the goal with the L1 energy, keeps the `topk` elites and moves the mean and standard
// deviation towards them with momentum.
//
// Two details of the reference are load-bearing and easy to miss:
//
//  * only FOUR of the seven action dimensions are sampled -- translation (0..2) and the gripper (6).
//    The three rotation dimensions are hard zeros (mpc_utils.py:98-105). The Gaussian, the clamps
//    and the momentum all live in that 4-d space; `action_dim` 7 is only the layout handed to the
//    predictor.
//  * `selected.std(0)` is torch's default, which is the UNBIASED estimator (n-1 in the denominator).
//    With topk = 4 that is a factor 1.155 against the biased one, applied every iteration.
//
// The sampling order is Meta's: iteration, then horizon step, then the `samples` rows of one
// `torch.randn(samples, 4)` call. `noise` is consumed in exactly that order, which is what lets a
// fixture recorded from their loop be replayed here (tests/fixtures/ref/vjepa2-ac-vitg, `cem`).
extern "C" jepa_ac_cem_params jepa_ac_cem_default_params(void) {
    jepa_ac_cem_params p;
    p.samples = 100;                 // mpc_utils.py:39
    p.topk = 10;                     // :40
    p.cem_steps = 100;               // :34
    p.horizon = 1;                   // :33 (`rollout`)
    p.maxnorm = 0.05f;               // :42
    p.gripper_clamp = 0.75f;         // :95
    p.momentum_mean = 0.25f;         // :35
    p.momentum_std = 0.95f;          // :36
    p.momentum_mean_gripper = 0.15f; // :37
    p.momentum_std_gripper = 0.15f;  // :38
    p.round_gripper = 0.25f;         // :158 round_small_elements(..., 0.25)
    p.seed = 0;
    return p;
}

// xorshift128+ and Box-Muller. Deliberately NOT torch's RNG: a run that has to match a PyTorch one
// passes `noise` instead (the fixture records exactly what torch.randn returned).
namespace {
struct cem_rng {
    uint64_t s0, s1;
    explicit cem_rng(uint32_t seed) : s0(0x9E3779B97F4A7C15ull ^ seed), s1(0xBF58476D1CE4E5B9ull + seed) {
        for (int i = 0; i < 8; i++) next_u64();
    }
    uint64_t next_u64() {
        uint64_t x = s0, y = s1;
        s0 = y;
        x ^= x << 23;
        s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
        return s1 + y;
    }
    float uniform01() {   // (0, 1]
        return (float) (((next_u64() >> 11) + 1) * (1.0 / 9007199254740993.0));
    }
    float normal() {
        const float u1 = uniform01(), u2 = uniform01();
        return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853071795864769f * u2);
    }
};
}  // namespace

extern "C" int jepa_ac_plan(jepa_context * ctx, jepa_ac_context * handle, const float * goal,
                            const jepa_ac_cem_params * params, const float * noise,
                            float * out_actions, float * out_energy) {
    if (!ctx || !handle || !goal || !params || !out_actions) return -1;
    if (!ac_check(ctx, "jepa_ac_plan")) return -1;
    const jepa_model * m = ctx->model;
    const jepa_pred_hparams & p = m->hp.pred;
    const int64_t enc_dim = m->hp.enc.embed_dim;
    const int64_t HW = (int64_t) p.grid_size * p.grid_size;
    const int A = p.action_dim;
    const jepa_ac_cem_params & q = *params;
    if (q.samples <= 0 || q.topk <= 0 || q.topk > q.samples || q.cem_steps <= 0 || q.horizon <= 0) {
        jepa_log("jepa: jepa_ac_plan: need samples > 0, 0 < topk <= samples, cem_steps > 0 and "
                 "horizon > 0 (got %d / %d / %d / %d)\n", q.samples, q.topk, q.cem_steps, q.horizon);
        return -1;
    }
    if (A < 7) {
        jepa_log("jepa: jepa_ac_plan: this CEM samples translation (0..2) and the gripper (6), so it "
                 "needs action_dim >= 7; the model's is %d\n", A);
        return -1;
    }
    const int K = q.samples, H = q.horizon;

    // mean/std live in the 4-d sampled space [dx, dy, dz, dgripper] (mpc_utils.py:67-81)
    std::vector<float> mean((size_t) H * 4, 0.0f), sd((size_t) H * 4, 0.0f);
    for (int h = 0; h < H; h++) {
        sd[(size_t) h * 4 + 0] = sd[(size_t) h * 4 + 1] = sd[(size_t) h * 4 + 2] = q.maxnorm;
        sd[(size_t) h * 4 + 3] = 1.0f;
    }
    std::vector<float> acts((size_t) K * H * A, 0.0f);
    std::vector<float> roll((size_t) K * H * HW * enc_dim);
    std::vector<float> energy((size_t) K);
    std::vector<int> order((size_t) K);
    cem_rng rng(q.seed);

    for (int it = 0; it < q.cem_steps; it++) {
        // -- sample, in Meta's order: horizon step, then the K rows of one randn(K, 4)
        for (int h = 0; h < H; h++) {
            for (int c = 0; c < K; c++) {
                float v[4];
                for (int j = 0; j < 4; j++) {
                    const float z = noise
                        ? noise[(((size_t) it * H + h) * K + c) * 4 + j]
                        : rng.normal();
                    v[j] = z * sd[(size_t) h * 4 + j] + mean[(size_t) h * 4 + j];
                }
                for (int j = 0; j < 3; j++) {
                    if (v[j] < -q.maxnorm) v[j] = -q.maxnorm;
                    if (v[j] >  q.maxnorm) v[j] =  q.maxnorm;
                }
                if (v[3] < -q.gripper_clamp) v[3] = -q.gripper_clamp;
                if (v[3] >  q.gripper_clamp) v[3] =  q.gripper_clamp;
                float * a = acts.data() + ((size_t) c * H + h) * A;
                for (int j = 0; j < A; j++) a[j] = 0.0f;
                a[0] = v[0]; a[1] = v[1]; a[2] = v[2];
                a[6] = v[3];
            }
        }
        // -- roll every candidate out through the cached context, then score the FINAL frame
        if (jepa_ac_rollout_cached(ctx, handle, acts.data(), nullptr, K, H, roll.data()) != 0) return -1;
        // TODO: this gather exists only because jepa_ac_energy wants contiguous rows; at K = 256 it
        // copies 369 MiB per iteration. A strided variant taking (stride, offset) would let it read
        // `roll` in place and delete the copy.
        std::vector<float> last((size_t) K * HW * enc_dim);
        for (int c = 0; c < K; c++) {
            memcpy(last.data() + (size_t) c * HW * enc_dim,
                   roll.data() + ((size_t) c * H + (H - 1)) * HW * enc_dim,
                   (size_t) HW * enc_dim * sizeof(float));
        }
        jepa_ac_energy(last.data(), goal, K, HW, enc_dim, energy.data());

        // -- elites: the topk SMALLEST energies (torch topk(largest=False)); ties by lower index
        for (int c = 0; c < K; c++) order[(size_t) c] = c;
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return energy[(size_t) a] < energy[(size_t) b]; });
        if (out_energy) out_energy[it] = energy[(size_t) order[0]];

        // -- momentum update of mean and std, in the 4-d space (mpc_utils.py:132-150)
        for (int h = 0; h < H; h++) {
            double mu[4] = {0, 0, 0, 0};
            for (int e = 0; e < q.topk; e++) {
                const float * a = acts.data() + ((size_t) order[(size_t) e] * H + h) * A;
                mu[0] += a[0]; mu[1] += a[1]; mu[2] += a[2]; mu[3] += a[6];
            }
            for (int j = 0; j < 4; j++) mu[j] /= (double) q.topk;
            double var[4] = {0, 0, 0, 0};
            for (int e = 0; e < q.topk; e++) {
                const float * a = acts.data() + ((size_t) order[(size_t) e] * H + h) * A;
                const double d[4] = { a[0] - mu[0], a[1] - mu[1], a[2] - mu[2], a[6] - mu[3] };
                for (int j = 0; j < 4; j++) var[j] += d[j] * d[j];
            }
            // torch's .std() is unbiased: n-1 in the denominator (1 elite would give NaN there, as
            // it does in torch, so it is left to the caller not to ask for topk == 1).
            const double denom = q.topk > 1 ? (double) (q.topk - 1) : 1.0;
            for (int j = 0; j < 4; j++) var[j] = sqrt(var[j] / denom);
            float * mn = mean.data() + (size_t) h * 4;
            float * st = sd.data() + (size_t) h * 4;
            for (int j = 0; j < 3; j++) {
                mn[j] = (float) (mu[j] * (1.0 - q.momentum_mean) + mn[j] * q.momentum_mean);
                st[j] = (float) (var[j] * (1.0 - q.momentum_std) + st[j] * q.momentum_std);
            }
            mn[3] = (float) (mu[3] * (1.0 - q.momentum_mean_gripper) + mn[3] * q.momentum_mean_gripper);
            st[3] = (float) (var[3] * (1.0 - q.momentum_std_gripper) + st[3] * q.momentum_std_gripper);
        }
    }

    // -- the plan: the mean, with the rotation zeroed and small gripper commands rounded away
    for (int h = 0; h < H; h++) {
        float * a = out_actions + (size_t) h * A;
        for (int j = 0; j < A; j++) a[j] = 0.0f;
        a[0] = mean[(size_t) h * 4 + 0];
        a[1] = mean[(size_t) h * 4 + 1];
        a[2] = mean[(size_t) h * 4 + 2];
        const float g = mean[(size_t) h * 4 + 3];
        a[6] = fabsf(g) < q.round_gripper ? 0.0f : g;
    }
    return 0;
}
