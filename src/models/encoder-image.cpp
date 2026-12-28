// Image encoder: ijepa, hfvit, and the ViT that lewm and hjepa read.

#include "models/encoder.h"
#include "core/log.h"
#include "core/output.h"
#include "graph/attention.h"
#include "graph/exec.h"

#include <algorithm>
#include <cstring>

jepa_block_opts jepa_encoder_block_opts(const jepa_context * ctx) {
    const jepa_enc_hparams & e = ctx->model->hp.enc;
    jepa_block_opts o;
    o.ln_eps = e.ln_eps;
    o.act = e.act;
    o.n_head = e.n_head;
    o.head_dim = e.head_dim();
    o.attn.flash = ctx->params.use_flash_attn;
    o.attn.kv_type = jepa_context_kv_type(ctx);
    return o;
}

ggml_tensor * jepa_build_encoder_image(jepa_context * ctx, ggml_tensor * inp, int gh, int gw) {
    const jepa_model * m = ctx->model;
    const jepa_enc_hparams & e = m->hp.enc;
    ggml_context * g = ctx->ctx_g.get();
    const int64_t D = e.embed_dim;
    const int64_t n_patches = (int64_t) gh * gw;
    const int64_t B = inp->ne[2];      // items in this graph; every tensor below carries them on ne[2]
    GGML_ASSERT(inp->ne[1] == n_patches);

    ggml_tensor * x = jepa_build_linear(g, inp, m->patch_embed_w, m->patch_embed_b);   // [D, N, B]
    // The prefix tokens are the same vector for every item, but ggml_concat wants matching ne[2],
    // so they are broadcast to [D, n_prefix, B] first (a copy; B == 1 keeps the old op sequence).
    if (e.n_registers > 0) {
        GGML_ASSERT(m->reg_tokens && m->reg_tokens->ne[1] == e.n_registers);
        ggml_tensor * reg = m->reg_tokens;
        if (B > 1) reg = ggml_repeat_4d(g, reg, D, e.n_registers, B, 1);
        x = ggml_concat(g, reg, x, 1);
    }
    if (e.cls_token) {
        ggml_tensor * cls = ggml_reshape_2d(g, m->cls_token, D, 1);
        if (B > 1) cls = ggml_repeat_4d(g, cls, D, 1, B, 1);
        x = ggml_concat(g, cls, x, 1);
    }
    if (m->pos_embed) {
        if (m->pos_embed->ne[1] != x->ne[1]) {
            jepa_log("jepa: token grid %dx%d (+%d prefix) = %lld tokens does not match enc.pos_embed (%lld rows); "
                     "position-table interpolation is not implemented yet — feed a %dx%d input\n",
                     gh, gw, (int) (x->ne[1] - n_patches), (long long) x->ne[1], (long long) m->pos_embed->ne[1],
                     e.img_size, e.img_size);
            return nullptr;
        }
        x = ggml_add(g, x, m->pos_embed);
    }
    const jepa_block_opts opts = jepa_encoder_block_opts(ctx);
    for (int i = 0; i < e.n_layer; i++) {
        x = jepa_build_block(g, x, m->enc_layers[i], opts);
    }
    x = jepa_build_layer_norm(g, x, m->norm_w, m->norm_b, e.ln_eps);
    ggml_set_name(x, "last_hidden_state");
    ggml_set_output(x);
    return x;
}

static size_t encoder_graph_nodes(const jepa_model * m) {
    return (size_t) m->hp.enc.n_layer * 40 + 64;
}

// Rough peak of the ggml activation arena for one encoder graph of `n` items x `n_tokens` tokens:
// the fused qkv (3D wide), the FFN hidden (ffn_dim) and a handful of D-wide residuals/norms alive at
// the same time, all F32. It is a deliberate *ceiling* — the real arena reuses blocks, so measured
// peak RSS grows by ~3.0 MiB per LeJEPA item against the 4.3 MiB predicted here, and ~11.5 MiB per
// I-JEPA ViT-H item against 18.8 MiB. That is all a "this B is absurd" guard needs.
size_t jepa_encoder_graph_bytes(const jepa_model * m, int64_t n, int64_t n_tokens) {
    const jepa_enc_hparams & e = m->hp.enc;
    const double per_token = 3.0 * e.embed_dim + (double) e.ffn_dim + 8.0 * e.embed_dim;
    const double bytes = (double) n * (double) n_tokens * per_token * sizeof(float);
    return bytes >= (double) SIZE_MAX ? SIZE_MAX : (size_t) bytes;
}

// One graph for up to ctx->max_batch (batch, frame) slices. The image families have no temporal
// dimension, so every slice is an independent sequence: it gets its own column of the ggml batch
// dimension (ne[2] on [D, N, B] activations, ne[3] on the [head_dim, N, n_head, B] attention
// tensors), which both ggml_mul_mat and ggml_flash_attn_ext iterate as an outer loop. No item ever
// attends to another item's tokens, and every per-item dot product runs over exactly the same
// values in the same order as the B == 1 graph — hence the bit-identical rows tests/test-batch.cpp
// asserts. Output rows stay concatenated in (batch, frame) order.
int jepa_encode_image(jepa_context * ctx, const jepa_input * in, jepa_output * out) {
    const jepa_model * m = ctx->model;
    const jepa_enc_hparams & e = m->hp.enc;
    if (in->height % e.patch_size != 0 || in->width % e.patch_size != 0) {
        jepa_log("jepa: input %dx%d is not a multiple of the patch size %d\n", in->height, in->width, e.patch_size);
        return -1;
    }
    const int gh = in->height / e.patch_size, gw = in->width / e.patch_size;
    const int64_t n_patches = (int64_t) gh * gw;
    const int64_t n_tokens  = n_patches + (e.cls_token ? 1 : 0) + e.n_registers;
    const int64_t D = e.embed_dim;
    const int64_t K = (int64_t) e.in_chans * e.patch_size * e.patch_size;
    const int64_t n_items = (int64_t) in->n_batch * in->n_frames;
    const size_t  plane = (size_t) in->height * in->width;

    // how many items go into one graph
    int64_t bmax = ctx->max_batch > 0 ? ctx->max_batch : JEPA_DEFAULT_MAX_BATCH;
    if (bmax > n_items) bmax = n_items;
    const size_t budget = ctx->max_graph_bytes ? ctx->max_graph_bytes : JEPA_DEFAULT_MAX_GRAPH_BYTES;
    if (jepa_encoder_graph_bytes(m, bmax, n_tokens) > budget) {
        // shrink rather than fail when a single item still fits — only a genuinely absurd request errors
        while (bmax > 1 && jepa_encoder_graph_bytes(m, bmax, n_tokens) > budget) bmax /= 2;
        const double mib = 1024.0 * 1024.0;
        if (jepa_encoder_graph_bytes(m, 1, n_tokens) > budget) {
            jepa_log("jepa: one %lld-token item of '%s' needs about %.1f MiB of graph activations, over the "
                     "%.1f MiB limit — raise $JEPA_MAX_GRAPH_MIB or feed fewer/smaller items\n",
                     (long long) n_tokens, m->hp.name.c_str(),
                     (double) jepa_encoder_graph_bytes(m, 1, n_tokens) / mib, (double) budget / mib);
            return -1;
        }
        if (ctx->params.verbose) {
            jepa_log("jepa: batch capped at %lld items (~%.1f MiB of graph activations, limit %.1f MiB)\n",
                     (long long) bmax, (double) jepa_encoder_graph_bytes(m, bmax, n_tokens) / mib,
                     (double) budget / mib);
        }
    }

    // In double, because `n_items * n_tokens` is exactly the multiply that would overflow: both
    // factors are the caller's and int64 wraps silently into a small, wrong allocation.
    if ((double) n_items * (double) n_tokens * (double) D * sizeof(float) >= (double) SIZE_MAX) {
        jepa_log("jepa: %lld items x %lld tokens x %lld dims does not fit in memory\n",
                 (long long) n_items, (long long) n_tokens, (long long) D);
        return -1;
    }
    const int64_t out_rows = n_items * n_tokens;
    if (out_rows <= 0) {
        jepa_log("jepa: %lld items x %lld tokens is not a positive row count\n",
                 (long long) n_items, (long long) n_tokens);
        return -1;
    }
    jepa_rows res;
    if (!res.alloc(out_rows, D)) return -1;

    std::vector<float> chw((size_t) e.in_chans * plane), rows, batch_rows;
    double total_ms = 0;
    for (int64_t base = 0; base < n_items; base += bmax) {
        const int64_t nb = std::min(bmax, n_items - base);
        batch_rows.resize((size_t) nb * n_patches * K);
        for (int64_t j = 0; j < nb; j++) {
            const int64_t item = base + j, b = item / in->n_frames, t = item % in->n_frames;
            // gather the (b, t) slice into CHW
            for (int c = 0; c < e.in_chans; c++) {
                const float * src = in->data + (((size_t) b * in->n_chans + c) * in->n_frames + t) * plane;
                memcpy(chw.data() + (size_t) c * plane, src, plane * sizeof(float));
            }
            jepa_patchify(chw.data(), e.in_chans, 1, in->height, in->width, e.patch_size, 1, rows, nullptr, nullptr, nullptr);
            memcpy(batch_rows.data() + (size_t) j * n_patches * K, rows.data(), rows.size() * sizeof(float));
        }

        jepa_graph_begin(ctx, encoder_graph_nodes(m));
        ggml_tensor * inp = ggml_new_tensor_3d(ctx->ctx_g.get(), GGML_TYPE_F32, K, n_patches, nb);
        ggml_set_name(inp, "patches");
        ggml_set_input(inp);
        ggml_tensor * y = jepa_build_encoder_image(ctx, inp, gh, gw);   // [D, n_tokens, nb]
        if (!y) return -1;
        ggml_build_forward_expand(ctx->gf, y);
        if (!jepa_graph_alloc(ctx)) return -1;
        GGML_ASSERT(batch_rows.size() * sizeof(float) == ggml_nbytes(inp));
        GGML_ASSERT(y->type == GGML_TYPE_F32);
        ggml_backend_tensor_set(inp, batch_rows.data(), 0, batch_rows.size() * sizeof(float));
        if (jepa_graph_compute(ctx) != 0) return -1;
        total_ms += ctx->last_compute_ms;
        // y is contiguous [D, n_tokens, nb], i.e. exactly nb * n_tokens rows of D in item order
        ggml_backend_tensor_get(y, res.data() + (size_t) base * n_tokens * D, 0,
                                (size_t) nb * n_tokens * D * sizeof(float));
    }
    ctx->last_batch = (int) bmax;
    ctx->last_compute_ms = total_ms;
    res.release_to(out);
    return 0;
}
