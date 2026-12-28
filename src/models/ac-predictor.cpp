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
//    as src/models/lewm.cpp does.
//
// The K action candidates of a planning step live on the graph's batch axis (ne[3] of q/k/v), so
// attention never mixes them and one call scores K sequences; on the CPU at f32 that is bit-identical
// to K sequential calls (tests/test-predictor.cpp gates it).
#include "models/ac.h"
#include "core/api-guard.h"
#include "core/log.h"
#include "core/output.h"
#include "graph/attention.h"
#include "graph/builders.h"
#include "graph/exec.h"

#include <cmath>
#include <vector>

bool jepa_ac_check(const jepa_context * ctx, const char * fn) {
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
    ggml_context * g = ctx->ctx_g.get();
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

// ---------------------------------------------------------------------------------------------
// one predictor call
// ---------------------------------------------------------------------------------------------
int jepa_ac_predict_split(jepa_context * ctx, ggml_tensor * shared_dev, const float * shared_rows,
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
    ggml_context * g = ctx->ctx_g.get();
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

    jepa_rows res;
    if (!res.alloc((int64_t) n_out * HW * B, y->ne[0])) return -1;
    ggml_backend_tensor_get(y, res.data(), 0, res.n_bytes());
    res.release_to(out);
    return 0;
}

// jepa_ac_predict / _predict_all: the whole context is the caller's and differs per item, so it all
// goes down the per-candidate path.
static int ac_predict(jepa_context * ctx, const float * context, int n_frames, int n_batch,
                      const float * actions, const float * states, int n_out, jepa_output * out) {
    return jepa_ac_predict_split(ctx, nullptr, nullptr, 0, context, n_frames, n_batch,
                            actions, states, n_out, out);
}

static int ac_entry(jepa_context * ctx, const float * context, int n_frames, int n_batch,
                    const float * actions, const float * states, bool all_frames, jepa_output * out,
                    const char * fn) {
    if (!ctx || !context || !actions || !states || !out) return -1;
    if (!jepa_ac_check(ctx, fn)) return -1;
    return ac_predict(ctx, context, n_frames, n_batch, actions, states,
                      all_frames ? n_frames : 1, out);
}

extern "C" int jepa_ac_predict(jepa_context * ctx, const float * context, int n_frames, int n_batch,
                               const float * actions, const float * states, jepa_output * out) try {
    return ac_entry(ctx, context, n_frames, n_batch, actions, states, false, out, "jepa_ac_predict");
} JEPA_API_CATCH(-1)

extern "C" int jepa_ac_predict_all(jepa_context * ctx, const float * context, int n_frames, int n_batch,
                                   const float * actions, const float * states, jepa_output * out) try {
    return ac_entry(ctx, context, n_frames, n_batch, actions, states, true, out, "jepa_ac_predict_all");
} JEPA_API_CATCH(-1)
