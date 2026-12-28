#include "graph/attention.h"
#include "core/log.h"

#include <atomic>

ggml_type jepa_context_kv_type(const jepa_context * ctx) {
    // On a GPU the F32-K/V policy cannot be honoured and asking for it only costs a conversion
    // pass. ggml_cuda_flash_attn_ext_get_alloc_size / launch_fattn set need_f16_K = need_f16_V for
    // the MMA and tile kernels and convert an F32 K or V into a scratch buffer before the kernel
    // runs, and the MMA kernel's PV accumulator is half2 regardless; ggml_flash_attn_ext_set_prec
    // is likewise a no-op there (only mul_mat reads it). docs/architecture.md "Attention and
    // precision": the two
    // settings agreeing to three digits (rel 5.21e-03 vs 5.25e-03) with F32 K/V *slower*. The
    // honest F32 attention path on a GPU is --no-flash, which is free at I-JEPA's 256 tokens and
    // 2.8x at 2048, and whose score matrix is 4*N^2*H bytes.
    if (ctx->is_gpu) {
        if (ctx->params.flash_kv == JEPA_KV_F32) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true)) {
                jepa_log("jepa: F32 K/V was requested but no GPU flash-attention kernel keeps K/V in F32 — "
                         "they are converted to F16 before the kernel runs and the PV accumulator is F16 "
                         "either way (docs/architecture.md 'Attention and precision'). Use "
                         "--no-flash for an F32 attention path.\n");
            }
        }
        return GGML_TYPE_F16;
    }
    switch (ctx->params.flash_kv) {
        case JEPA_KV_F16: return GGML_TYPE_F16;
        case JEPA_KV_F32: return GGML_TYPE_F32;
        default:          return ctx->model->hp.file_type == 0 ? GGML_TYPE_F32 : GGML_TYPE_F16;
    }
}

bool jepa_gpu_flash_ok(const jepa_context * ctx, int head_dim) {
    if (!ctx->is_gpu) return true;
    // The one gap at jepa.cpp's shapes. ggml_cuda_get_best_fattn_kernel (fattn.cu) switches on
    // K->ne[0] over {40,64,72,80,96,112,128,192,256,320,512,576} and returns
    // BEST_FATTN_KERNEL_NONE in default: — 32 is in none of the MMA, vec or tile instantiations.
    // It hits the V-JEPA 2 / 2.1 masked predictors (384-d, 12 heads) and nothing else: the encoders
    // are head_dim 64 (ViT-L/B) or 80 (I-JEPA ViT-H), and the LeWM predictor is 64.
    if (head_dim != 32) return true;
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
        jepa_log("jepa: no GPU flash-attention kernel exists at head_dim 32, so this predictor uses the "
                 "naive mul_mat + soft_max_ext path (fully F32, and supported) — "
                 "docs/architecture.md 'GPU backend'\n");
    }
    return false;
}

bool jepa_gpu_naive_attn_fits(const jepa_context * ctx, int64_t n_rows, int n_head, const char * what) {
    if (!ctx->is_gpu || n_rows <= 0 || n_head <= 0) return true;
    // The naive path materialises the [n_kv, n_q, n_head] F32 score matrix; the graph allocator
    // reuses that block for the softmax output, so 4*N^2*H is the real peak
    // (docs/architecture.md "GPU backend";
    // measured 0.76 GiB at N=4096, H=12 against 4*4096^2*12 = 0.75 GiB).
    const double bytes = 4.0 * (double) n_rows * (double) n_rows * (double) n_head;
    size_t dfree = 0, dtotal = 0;
    ggml_backend_dev_memory(ctx->dev, &dfree, &dtotal);
    const double budget = 0.85 * (double) dfree;   // leave room for the weights already resident
    if (bytes <= budget) return true;
    jepa_log("jepa: %s needs a %.1f GiB attention score matrix (%lld rows x %d heads, F32) but only "
             "%.1f GiB is free on %s. head_dim 32 has no GPU flash kernel, so there is no smaller "
             "form of this graph — run this shape on the CPU (docs/architecture.md 'GPU backend').\n",
             what, bytes / (1024.0 * 1024.0 * 1024.0), (long long) n_rows, n_head,
             (double) dfree / (1024.0 * 1024.0 * 1024.0), ggml_backend_dev_name(ctx->dev));
    return false;
}
