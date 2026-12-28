#include "core/context.h"
#include "core/api-guard.h"
#include "core/family.h"
#include "core/log.h"
#include "ggml-cpu.h"

#include <cstdarg>
#include <cstdio>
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
    if (const char * s = getenv("JEPA_AC_KV_CACHE")) ctx->ac_kv_cache = atoi(s) != 0;
    // GGML_PREC_F32 mul_mat: a GPU default decided per family, off on the CPU where it means
    // nothing. $JEPA_GPU_PREC selects either value explicitly; docs/architecture.md "Attention and
    // precision" and docs/performance.md "Accumulation precision on a GPU" carry the measurements.
    ctx->prec_f32 = ctx->is_gpu && jepa_family_of(model->hp.family).gpu_prec_f32;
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

double jepa_activation_bytes(double n_rows, int64_t width, int64_t ffn_dim) {
    return n_rows * (3.0 * (double) width + (double) ffn_dim + 8.0 * (double) width) * sizeof(float);
}

bool jepa_fits_budget(const jepa_context * ctx, const char * fn, double bytes, const char * fmt, ...) {
    const double budget = (double) jepa_graph_budget(ctx);
    if (bytes <= budget) return true;
    char what[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(what, sizeof(what), fmt, ap);
    va_end(ap);
    const double mib = 1024.0 * 1024.0;
    jepa_log("jepa: %s: %s needs about %.1f MiB, over the %.1f MiB limit — raise $JEPA_MAX_GRAPH_MIB "
             "or ask for less at once\n", fn, what, bytes / mib, budget / mib);
    return false;
}
