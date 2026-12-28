#include "core/context.h"
#include "core/api-guard.h"
#include "core/log.h"
#include "ggml-cpu.h"

#include <cstdlib>
#include <cstring>
#include <thread>

jepa_context_params jepa_context_default_params(void) {
    jepa_context_params p;
    p.n_threads = 0;
    p.use_flash_attn = true;
    p.verbose = false;
    p.flash_kv = JEPA_KV_AUTO;
    return p;
}

// Whether a GPU context built for `fam` marks every mul_mat GGML_PREC_F32 by default.
//
// Two measurements decide each family, both on docs/performance.md ("Accumulation precision on a
// GPU") and both from committed artifacts. First, the family's GPU parity tier with f16
// accumulation: `tests/results/gpu-prec.json` runs test-parity over every fixture sample of every
// dtype at both settings, and the tiers themselves are unchanged. Second, the speed: f16
// accumulation is a win only where the GEMM is small enough for cuBLAS's F32-output conversion to
// matter, and a loss on long sequences.
//
// Only f16 weights are affected at all. A quantized file takes mmq, which never reaches cuBLAS, and
// ggml's "F32" path is TF32 by way of CUBLAS_GEMM_DEFAULT_TENSOR_OP and cannot be made strict from
// here; the flash-attention accumulator is set separately and is always GGML_PREC_F32.
//
//   ijepa     f32 — f16 accumulation FAILS the image f16 tier (worst token 0.8938 against the 0.90
//                   bar, rel_max 0.2021 against 0.15, on coco_000000039769), for the largest
//                   speed-up in the table: 15.88 -> 8.92 ms. The gate wins.
//   vjepa2    f32 — FAILS the video f16 tier (token-map mean 0.9887 against 0.99, rel_max 0.6953
//                   against 0.5, on bowling). Covers ViT-L, the SSv2 classifier, ViT-g and the
//                   2-AC encoder; 47.54 -> 38.42 ms at 2048 tokens if it had passed.
//   vjepa2_1  f32 — passes every tier, but only its 576-token image shape is faster (4.55 -> 3.53
//                   ms); its 4 608- and 18 432-token clips lose 2-4 %, and clips are the shapes
//                   this family exists for. $JEPA_GPU_PREC=f16 is there for the image case.
//   lewm      f32 — passes every tier with no time to gain: f16 accumulation measures consistently
//                   slower at this size, 0.878-0.881 ms against 0.850-0.853 over four alternating
//                   launches of each, on a 257-token encode that is launch-bound anyway.
//   hfvit     f16 — passes every tier with room (token map 0.999994 -> 0.999988 mean, rel_max
//                   5.8e-03 -> 6.3e-03) and gains 1.11x (1.132 -> 1.018 ms).
//   levjepa   f16 — passes every tier with room (rel_max 4.1e-03 -> 1.6e-02 against a 0.62 bar)
//                   and gains 1.06x (89.85 -> 84.72 ms at 3 137 tokens).
//   vjepa     f32 — no released weights and no fixtures, so nothing is measured: it keeps the
//                   conservative setting.
bool jepa_gpu_prec_f32_default(jepa_family_id fam) {
    switch (fam) {
        case JEPA_FAMILY_HFVIT:
        case JEPA_FAMILY_LEVJEPA:
            return false;
        default:
            return true;
    }
}

jepa_context * jepa_context_new(jepa_model * model, jepa_context_params params) try {
    if (!model) return nullptr;
    auto ctx = std::make_unique<jepa_context>();
    ctx->model  = model;
    ctx->params = params;
    ctx->n_threads = params.n_threads > 0 ? params.n_threads : (int) std::thread::hardware_concurrency();
    if (ctx->n_threads < 1) ctx->n_threads = 1;
    // The compute backend is the model's: weights and activations must share one address space,
    // and a split graph is a bug rather than a feature here (docs/architecture.md "GPU
    // backend"). There is no
    // way to ask for a different one, so a model/context device mismatch cannot be constructed.
    ctx->is_gpu = model->device >= 0;
    if (ctx->is_gpu) {
        ctx->dev = model->dev;
        ctx->backend.reset(ggml_backend_dev_init(ctx->dev, nullptr));
        if (!ctx->backend) {
            jepa_log("jepa: ggml_backend_dev_init(%s) failed\n", ggml_backend_dev_name(ctx->dev));
            return nullptr;
        }
    } else {
        ctx->backend.reset(ggml_backend_cpu_init());
        if (!ctx->backend) {
            jepa_log("jepa: ggml_backend_cpu_init() failed\n");
            return nullptr;
        }
        ctx->dev = ggml_backend_get_device(ctx->backend.get());
        ggml_backend_cpu_set_n_threads(ctx->backend.get(), ctx->n_threads);
    }
    // Graph validation (jepa_graph_validate): mandatory on a GPU, opt-in on the CPU.
    ctx->validate_graph = ctx->is_gpu;
    if (const char * s = getenv("JEPA_VALIDATE_GRAPH")) ctx->validate_graph = atoi(s) != 0;
    // GGML_PREC_F32 mul_mat: a GPU default decided per family, off on the CPU where it means
    // nothing. $JEPA_GPU_PREC selects either value explicitly; docs/architecture.md "Attention and
    // precision" and docs/performance.md "Accumulation precision on a GPU" carry the measurements.
    ctx->prec_f32 = ctx->is_gpu && jepa_gpu_prec_f32_default(model->hp.family);
    if (const char * s = getenv("JEPA_GPU_PREC")) {
        if (strcmp(s, "f16") == 0)      ctx->prec_f32 = false;
        else if (strcmp(s, "f32") == 0) ctx->prec_f32 = true;
        else jepa_log("jepa: ignoring JEPA_GPU_PREC='%s' (expected f16 or f32)\n", s);
    }
    ctx->galloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend.get())));
    // encoder batching knobs, overridable without touching the caller (JEPA_MAX_BATCH=1 = no batching)
    if (const char * s = getenv("JEPA_MAX_BATCH")) {
        const int v = atoi(s);
        if (v > 0) ctx->max_batch = v;
    }
    if (const char * s = getenv("JEPA_MAX_GRAPH_MIB")) {
        const long long v = atoll(s);
        if (v > 0) ctx->max_graph_bytes = (size_t) v << 20;
    }
    return ctx.release();
} JEPA_API_CATCH(nullptr)

void jepa_context_set_max_batch(jepa_context * ctx, int n) {
    if (ctx) ctx->max_batch = n > 0 ? n : 0;
}
int jepa_context_max_batch(const jepa_context * ctx) {
    if (!ctx) return 0;
    return ctx->max_batch > 0 ? ctx->max_batch : JEPA_DEFAULT_MAX_BATCH;
}
int jepa_context_last_batch(const jepa_context * ctx) { return ctx ? ctx->last_batch : 0; }

void jepa_context_set_mul_mat_prec_f32(jepa_context * ctx, bool on) { if (ctx) ctx->prec_f32 = on; }
bool jepa_context_mul_mat_prec_f32(const jepa_context * ctx)        { return ctx && ctx->prec_f32; }

void jepa_context_free(jepa_context * ctx) { delete ctx; }

int    jepa_context_n_threads(const jepa_context * ctx)       { return ctx ? ctx->n_threads : 0; }
double jepa_context_last_compute_ms(const jepa_context * ctx) { return ctx ? ctx->last_compute_ms : 0.0; }
