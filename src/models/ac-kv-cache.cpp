#include "models/ac-kv-cache.h"
#include "core/log.h"
#include "graph/attention.h"

#include <atomic>

std::unique_ptr<jepa_ac_kv_cache> jepa_ac_kv_cache_new(jepa_context * ctx, int capacity, int n_batch) {
    const jepa_pred_hparams & p = ctx->model->hp.pred;
    if (!ctx->ac_kv_cache || !p.frame_causal || capacity <= 0) return nullptr;

    const int     head_dim = p.head_dim_eff();
    const bool    flash    = ctx->params.use_flash_attn && jepa_gpu_flash_ok(ctx, head_dim);
    const ggml_type type   = flash ? jepa_context_kv_type(ctx) : GGML_TYPE_F32;   // what attention reads
    const int64_t rows     = p.n_cond_tokens + (int64_t) p.grid_size * p.grid_size;
    const double  frame    = (double) n_batch * rows;
    const double  bytes    = 2.0 * p.n_layer * capacity * frame * head_dim * p.n_head * ggml_type_size(type);

    bool fits = bytes <= (double) jepa_graph_budget(ctx);
    if (fits && ctx->is_gpu) {
        size_t dfree = 0, dtotal = 0;
        ggml_backend_dev_memory(ctx->dev, &dfree, &dtotal);
        fits = bytes + jepa_activation_bytes(frame * capacity, p.embed_dim, p.ffn_dim) <= 0.85 * (double) dfree;
    }
    if (fits) {
        auto kv = std::make_unique<jepa_ac_kv_cache>();
        kv->rows = rows;
        kv->capacity = capacity;
        ggml_init_params ip = { ggml_tensor_overhead() * (2 * (size_t) p.n_layer + 1), nullptr, true };
        kv->ctx.reset(ggml_init(ip));
        if (!kv->ctx) return nullptr;
        for (int i = 0; i < p.n_layer; i++) {
            for (auto * side : { &kv->k, &kv->v }) {
                side->push_back(ggml_new_tensor_4d(kv->ctx.get(), type, head_dim, p.n_head, capacity * rows, n_batch));
            }
        }
        kv->buf.reset(ggml_backend_alloc_ctx_tensors(kv->ctx.get(), ctx->backend.get()));
        if (kv->buf) return kv;
    }
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
        jepa_log("jepa: a rollout of %d candidates needs a %.0f MiB key/value cache, over $JEPA_MAX_GRAPH_MIB "
                 "(%.0f MiB) or the free memory; every step recomputes the earlier frames instead\n",
                 n_batch, bytes / (1024.0 * 1024.0), (double) jepa_graph_budget(ctx) / (1024.0 * 1024.0));
    }
    return nullptr;
}

void jepa_ac_kv_cache_extend(jepa_context * ctx, const jepa_ac_kv_cache & kv, int il, ggml_tensor ** k, ggml_tensor ** v) {
    ggml_context * g = ctx->ctx_g.get();
    const int64_t held = kv.n_frames * kv.rows;
    auto extend = [&](ggml_tensor * cache, ggml_tensor * x) {
        x = cache->type == x->type ? ggml_cont(g, x) : ggml_cast(g, x, cache->type);
        if (held + x->ne[2] <= cache->ne[2]) {
            ggml_tensor * dst = ggml_view_4d(g, cache, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                                             cache->nb[1], cache->nb[2], cache->nb[3], (size_t) held * cache->nb[2]);
            ggml_build_forward_expand(ctx->gf, ggml_cpy(g, x, dst));
        }
        if (held == 0) return x;
        ggml_tensor * past = ggml_view_4d(g, cache, x->ne[0], x->ne[1], held, x->ne[3],
                                          cache->nb[1], cache->nb[2], cache->nb[3], 0);
        return ggml_concat(g, past, x, 2);
    };
    *k = extend(kv.k[(size_t) il], *k);
    *v = extend(kv.v[(size_t) il], *v);
}
