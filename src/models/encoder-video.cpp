// Video encoder: V-JEPA 2, V-JEPA 2.1 and LeVJEPA.
//
// What the families share: tubelet patchify -> one mul_mat, 3-D RoPE on q/k of every block
// (host-side cos/sin tables uploaded once per input shape, src/graph/rope3d.*), final enc.norm.
// V-JEPA 2.1 adds the 1-frame image tokenizer (enc.patch_embed_img) and the img/video modality
// vector added to every token.  LeVJEPA adds a CLS token in front of the patch tokens (with an
// identity row in the RoPE tables, because the reference rotates the patch rows only) and the
// block-causal attention mask below; its tubelet is 1, so a 16-frame clip is 16 token planes.
// Exact conventions: scripts/jepa_convert/VJEPA_NOTES.md S3-S4 and its numpy twin
// vjepa2_numpy_ref.py, plus the levjepa note in docs/gguf-schema.md and the numpy oracle
// scripts/jepa_convert/selftest.py::levjepa_encoder_forward.
#include "models/encoder.h"
#include "core/log.h"
#include "core/output.h"
#include "graph/attention.h"
#include "graph/exec.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>

bool jepa_video_shape_for(const jepa_model * m, int n_frames, int height, int width, jepa_video_shape & vs, bool log) {
    const jepa_enc_hparams & e = m->hp.enc;
    const int P = e.patch_size;
    if (P <= 0 || n_frames <= 0 || height <= 0 || width <= 0) return false;
    if (height % P != 0 || width % P != 0) {
        if (log) jepa_log("jepa: input %dx%d is not a multiple of the patch size %d\n", height, width, P);
        return false;
    }
    vs.image_path = false;
    vs.tubelet = e.tubelet_size > 0 ? e.tubelet_size : 1;
    if (n_frames == 1 && e.image_patch_embed && m->patch_embed_img_w) {
        // V-JEPA 2.1 native image path: 1x16x16 patches + the image modality vector.
        vs.image_path = true;
        vs.tubelet = 1;
    }
    if (n_frames % vs.tubelet != 0) {
        if (log) jepa_log("jepa: %d frames is not a multiple of the tubelet size %d (an image has to be fed to this "
                          "model as a %d-frame clip, i.e. repeated)\n", n_frames, vs.tubelet, vs.tubelet);
        return false;
    }
    vs.gt = n_frames / vs.tubelet;
    vs.gh = height / P;
    vs.gw = width / P;
    vs.n_prefix  = (e.cls_token ? 1 : 0) + e.n_registers;   // levjepa: the CLS row (see n_rows())
    vs.n_tokens  = (int64_t) vs.gt * vs.gh * vs.gw;
    vs.patch_dim = (int64_t) e.in_chans * vs.tubelet * P * P;
    ggml_tensor * pe = vs.image_path ? m->patch_embed_img_w : m->patch_embed_w;
    if (!pe || pe->ne[0] != vs.patch_dim) {
        if (log) jepa_log("jepa: patch embedding %s takes rows of %lld values, this shape needs %lld\n",
                          vs.image_path ? "enc.patch_embed_img.weight" : "enc.patch_embed.weight",
                          pe ? (long long) pe->ne[0] : 0LL, (long long) vs.patch_dim);
        return false;
    }
    // RoPE positions are decoded from the ACTUAL patch grid (what Meta's V-JEPA 2.1 does). HF's
    // VJEPA2RopeAttention instead hard-codes grid_size = crop_size / patch_size from the config
    // (modeling_vjepa2.py:235), so the two only agree at the checkpoint's native resolution.
    if (log && m->hp.family == JEPA_FAMILY_VJEPA2 && e.grid_size() > 0 && (vs.gh != e.grid_size() || vs.gw != e.grid_size())) {
        jepa_log("jepa: note: %dx%d gives a %dx%d patch grid, but this checkpoint was trained at %dx%d; RoPE "
                 "positions use the actual grid here, HF uses the config one, so the outputs will differ\n",
                 width, height, vs.gw, vs.gh, e.grid_size(), e.grid_size());
    }
    return true;
}

jepa_rope3d_params jepa_encoder_rope_params(const jepa_model * m, int gt, int gh, int gw) {
    const jepa_enc_hparams & e = m->hp.enc;
    jepa_rope3d_params rp;
    rp.grid_t = gt; rp.grid_h = gh; rp.grid_w = gw;
    rp.head_dim = e.head_dim();
    rp.theta = e.rope_theta;
    // "interleaved" = V-JEPA 2.1 (true rotation); "tiled" / unset = V-JEPA 2 (the HF/Meta layout).
    rp.variant = e.rope_freq_layout == "interleaved" ? JEPA_ROPE3D_VJEPA2_1 : JEPA_ROPE3D_VJEPA2;
    rp.interpolate = e.rope_interpolate;
    rp.train_grid_h = rp.train_grid_w = e.rope_ref_grid;
    return rp;
}

// Host side of the block-causal mask. F16 serves both consumers: ggml_flash_attn_ext requires it,
// ggml_soft_max_ext accepts it (docs/ggml-notes.md S2), so one buffer covers the flash and the
// naive path and both backends. The table is [n_kv, n_q] with the query on the row -- ne[0] is the
// key axis. It is built once per jepa_encode() call, shared by every layer and every clip of that
// call, and uploaded into the graph once per clip; it is not cached across calls.
//
// It is also the only R^2 term in this graph, which is what video_graph_bytes() budgets: R*R F16
// on the host plus the same again in the graph arena. 39 MiB at the released 16-frame shape
// (R = 3137), 600 MiB at 64 frames (R = 12545).
void jepa_block_causal_mask_f16(int gt, int gh, int gw, int n_prefix, std::vector<ggml_fp16_t> & out) {
    const int64_t tpf = (int64_t) gh * gw;                 // patch tokens per temporal slot
    const int64_t np  = n_prefix;
    const int64_t N   = np + (int64_t) gt * tpf;
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
    out.assign((size_t) N * N, ninf);
    for (int64_t i = 0; i < np; i++) {                     // prefix rows read the whole clip
        for (int64_t j = 0; j < N; j++) out[(size_t) i * N + j] = zero;
    }
    for (int64_t q = 0; q < N - np; q++) {                 // patch queries: same slot or earlier
        const int64_t fq = q / tpf;
        ggml_fp16_t * row = out.data() + (size_t) (np + q) * N;
        // the prefix columns stay -inf: the CLS is a read-only sink for the patch tokens
        for (int64_t k = 0; k <= fq; k++) {
            for (int64_t j = k * tpf; j < (k + 1) * tpf; j++) row[np + j] = zero;
        }
    }
}

ggml_tensor * jepa_build_encoder_video(jepa_context * ctx, ggml_tensor * inp,
                                       ggml_tensor * cos_t, ggml_tensor * sin_t, bool image_path,
                                       ggml_tensor * mask, bool hier) {
    const jepa_model * m = ctx->model;
    const jepa_enc_hparams & e = m->hp.enc;
    ggml_context * g = ctx->ctx_g.get();
    const int64_t D = e.embed_dim;

    ggml_tensor * pw = image_path ? m->patch_embed_img_w : m->patch_embed_w;
    ggml_tensor * pb = image_path ? m->patch_embed_img_b : m->patch_embed_b;
    ggml_tensor * x = jepa_build_linear(g, inp, pw, pb);                        // [D, N]
    if (e.modality_embed) {
        ggml_tensor * mod = image_path ? m->mod_embed_img : m->mod_embed_video;
        if (!mod) {
            jepa_log("jepa: jepa.enc.modality_embed is set but enc.mod_embed_%s is missing\n", image_path ? "img" : "video");
            return nullptr;
        }
        x = ggml_add(g, x, mod);
    }
    // levjepa: CLS goes in front of the patch tokens, after the patch embedding and with no
    // position information of any kind -- the RoPE tables carry an identity row for it instead
    // (jepa_encode_video). Video never batches, so no broadcast over ne[2] is needed here.
    if (e.n_registers > 0) {
        if (!m->reg_tokens || m->reg_tokens->ne[1] != e.n_registers) {
            jepa_log("jepa: jepa.enc.n_registers is %d but enc.reg_tokens is missing or mis-shaped\n", e.n_registers);
            return nullptr;
        }
        x = ggml_concat(g, m->reg_tokens, x, 1);
    }
    if (e.cls_token) {
        if (!m->cls_token) {
            jepa_log("jepa: jepa.enc.cls_token is set but enc.cls_token is missing\n");
            return nullptr;
        }
        x = ggml_concat(g, ggml_reshape_2d(g, m->cls_token, D, 1), x, 1);
    }
    jepa_block_opts opts = jepa_encoder_block_opts(ctx);
    opts.attn.mask = mask;
    opts.qk_hook = [cos_t, sin_t](ggml_context * c, ggml_tensor * t, bool /*is_k*/) {
        return jepa_rope3d_apply(c, t, cos_t, sin_t);   // q and k (not v), before the 1/sqrt(d) scale
    };
    ggml_tensor * levels = nullptr;
    for (int i = 0; i < e.n_layer; i++) {
        x = jepa_build_block(g, x, m->enc_layers[i], opts);
        if (!hier) continue;
        for (size_t k = 0; k < e.hier_layers.size(); k++) {
            if (e.hier_layers[k] != i) continue;
            ggml_tensor * lvl = jepa_build_layer_norm(g, x, m->hier_norms[k].first, m->hier_norms[k].second, e.ln_eps);
            levels = levels ? ggml_concat(g, levels, lvl, 0) : lvl;   // hier_layers is ascending (checked at load)
        }
    }
    if (hier) {
        ggml_set_name(levels, "hier_hidden_states");
        ggml_set_output(levels);
        return levels;
    }
    // 2.1: enc.norm is norms_block[-1], which is what VisionTransformer.forward returns.
    x = jepa_build_layer_norm(g, x, m->norm_w, m->norm_b, e.ln_eps);
    ggml_set_name(x, "last_hidden_state");
    ggml_set_output(x);
    return x;
}

static size_t video_graph_nodes(const jepa_model * m) {
    // ~40 nodes per block: LN 3 + qkv 2 + 3 views + 2x5 RoPE (src/graph/rope3d.cpp) + attention 7 + out 2
    // + ffn 5 + 2 adds. The 96 is left as headroom, not a tight bound.
    return (size_t) m->hp.enc.n_layer * 96 + 256;
}

// Rough peak of one video encoder graph: the per-token activations of encoder_graph_bytes (video
// never batches, so always one item) plus, for a block-causal file, the R x R F16 attention mask
// counted twice -- the host buffer and the graph input it is uploaded to are alive at the same
// time. Everything else here is linear in R; the mask is not, and at 64 frames it is the larger
// half of the total.
static size_t video_graph_bytes(const jepa_model * m, int64_t n_rows, bool block_causal) {
    const size_t act = jepa_encoder_graph_bytes(m, 1, n_rows);
    if (!block_causal) return act;
    const double mask = 2.0 * 2.0 * (double) n_rows * (double) n_rows;   // host + device, 2 B/entry
    return mask >= (double) (SIZE_MAX - act) ? SIZE_MAX : act + (size_t) mask;
}

int jepa_encode_video(jepa_context * ctx, const jepa_input * in, jepa_output * out, bool hier) {
    const jepa_model * m = ctx->model;
    const jepa_enc_hparams & e = m->hp.enc;
    jepa_video_shape vs;
    if (!jepa_video_shape_for(m, in->n_frames, in->height, in->width, vs, true)) return -1;
    if (ctx->params.verbose) {
        char prefix_note[48] = "";
        if (vs.n_prefix > 0) {
            snprintf(prefix_note, sizeof(prefix_note), " + %d prefix (CLS/registers)", vs.n_prefix);
        }
        jepa_log("jepa: %s path: %d frames %dx%d -> grid %dx%dx%d = %lld tokens%s (tubelet %d, patch %d)%s\n",
                 vs.image_path ? "image" : "video", in->n_frames, in->height, in->width, vs.gt, vs.gh, vs.gw,
                 (long long) vs.n_tokens, prefix_note, vs.tubelet, e.patch_size,
                 e.block_causal() ? ", block-causal attention" : "");
    }

    const int64_t D = hier ? (int64_t) e.embed_dim * (int64_t) e.hier_layers.size() : e.embed_dim;  // output width
    const int64_t N = vs.n_tokens;          // patch tokens: the RoPE grid and the patchify output
    const int64_t R = vs.n_rows();          // rows that actually go through the blocks (N + CLS)
    // --no-flash is the only honest F32 attention path on a GPU (docs/architecture.md
    // "Attention and precision") but its score
    // matrix is 4*N^2*H bytes — 0.30 GiB at 2048 tokens and 15 GiB at 18432. Say so before trying.
    if (!ctx->params.use_flash_attn &&
        !jepa_gpu_naive_attn_fits(ctx, R, e.n_head, "the video encoder with --no-flash")) return -1;

    // Same $JEPA_MAX_GRAPH_MIB budget jepa_encode_image applies, and for the same reason: a clip
    // long enough to be a mistake should say so rather than allocate. There is no batch to shrink
    // here, so an over-budget clip is a refusal.
    const double mib = 1024.0 * 1024.0;
    const size_t budget = ctx->max_graph_bytes ? ctx->max_graph_bytes : JEPA_DEFAULT_MAX_GRAPH_BYTES;
    // the hierarchical output keeps its levels and their running concatenation alive to the end
    const size_t need = video_graph_bytes(m, R, e.block_causal()) +
                        (hier ? (size_t) (2 * R * D) * sizeof(float) : 0);
    if (need > budget) {
        jepa_log("jepa: one %lld-row clip of '%s' needs about %.1f MiB of graph memory%s, over the "
                 "%.1f MiB limit — raise $JEPA_MAX_GRAPH_MIB or feed a shorter or smaller clip\n",
                 (long long) R, m->hp.name.c_str(), (double) need / mib,
                 e.block_causal() ? " (most of it the R x R attention mask, held on the host and on the device)" : "",
                 (double) budget / mib);
        return -1;
    }
    if (e.block_causal()) {
        const double mask_mib = 2.0 * (double) R * (double) R / mib;   // one copy
        static std::atomic<bool> warned_mask{false};
        if (mask_mib > 64.0 && !warned_mask.exchange(true)) {
            jepa_log("jepa: %lld rows put the block-causal attention mask at %.0f MiB (R x R F16), held "
                     "once on the host and once in the graph — it is the one part of this graph that "
                     "grows with the square of the clip length\n", (long long) R, mask_mib);
        }
    }
    const int64_t n_clips = in->n_batch;
    jepa_rows res;
    if (!res.alloc(n_clips * R, D)) return -1;

    // RoPE tables: identical for every clip of this shape, so build them once and upload per graph.
    // A prefix token is not on the grid and the reference never rotates it, so it gets an identity
    // row (cos 1, sin 0) rather than being fed a position — jepa_rope3d_apply stays untouched.
    std::vector<float> rope_cos, rope_sin;
    jepa_rope3d_tables(jepa_encoder_rope_params(m, vs.gt, vs.gh, vs.gw), rope_cos, rope_sin);
    const int hd = e.head_dim();
    if (vs.n_prefix > 0) {
        rope_cos.insert(rope_cos.begin(), (size_t) vs.n_prefix * hd, 1.0f);
        rope_sin.insert(rope_sin.begin(), (size_t) vs.n_prefix * hd, 0.0f);
    }

    // Block-causal attention (jepa.enc.attn_mode): one [R, R] F16 buffer shared by every layer and
    // every clip of this call, re-uploaded into each clip's graph.
    std::vector<ggml_fp16_t> mask_data;
    if (e.block_causal()) {
        jepa_block_causal_mask_f16(vs.gt, vs.gh, vs.gw, (int) vs.n_prefix, mask_data);
    }

    const size_t clip_floats = (size_t) in->n_chans * in->n_frames * in->height * in->width;
    std::vector<float> rows;
    double total_ms = 0;
    for (int64_t b = 0; b < n_clips; b++) {
        jepa_patchify(in->data + (size_t) b * clip_floats, in->n_chans, in->n_frames, in->height, in->width,
                      e.patch_size, vs.tubelet, rows, nullptr, nullptr, nullptr);

        jepa_graph_begin(ctx, video_graph_nodes(m));
        ggml_tensor * inp = ggml_new_tensor_2d(ctx->ctx_g.get(), GGML_TYPE_F32, vs.patch_dim, N);
        ggml_set_name(inp, "patches");
        ggml_set_input(inp);
        ggml_tensor * cos_t = ggml_new_tensor_3d(ctx->ctx_g.get(), GGML_TYPE_F32, hd, 1, R);
        ggml_tensor * sin_t = ggml_new_tensor_3d(ctx->ctx_g.get(), GGML_TYPE_F32, hd, 1, R);
        ggml_set_name(cos_t, "rope_cos"); ggml_set_input(cos_t);
        ggml_set_name(sin_t, "rope_sin"); ggml_set_input(sin_t);
        ggml_tensor * mask = nullptr;
        if (!mask_data.empty()) {
            mask = ggml_new_tensor_2d(ctx->ctx_g.get(), GGML_TYPE_F16, R, R);
            ggml_set_name(mask, "attn_mask");
            ggml_set_input(mask);
        }
        ggml_tensor * y = jepa_build_encoder_video(ctx, inp, cos_t, sin_t, vs.image_path, mask, hier);
        if (!y) return -1;
        ggml_build_forward_expand(ctx->gf, y);
        if (!jepa_graph_alloc(ctx)) return -1;
        ggml_backend_tensor_set(inp, rows.data(), 0, rows.size() * sizeof(float));
        ggml_backend_tensor_set(cos_t, rope_cos.data(), 0, rope_cos.size() * sizeof(float));
        ggml_backend_tensor_set(sin_t, rope_sin.data(), 0, rope_sin.size() * sizeof(float));
        if (mask) ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));
        if (jepa_graph_compute(ctx) != 0) return -1;
        total_ms += ctx->last_compute_ms;
        ggml_backend_tensor_get(y, res.data() + (size_t) b * R * D, 0, (size_t) R * D * sizeof(float));
    }
    ctx->last_batch = 1;      // still one clip per graph, see the note in jepa_encode()
    ctx->last_compute_ms = total_ms;
    res.release_to(out);
    return 0;
}
