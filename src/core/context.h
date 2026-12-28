// A compute context: one backend, one graph at a time. Not shared between threads.
#pragma once

#include "core/handles.h"
#include "core/model.h"
#include "jepa.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct jepa_context {
    jepa_model *        model   = nullptr;
    jepa_context_params params;
    int                 n_threads = 1;
    jepa_backend_ptr    backend;             // compute backend; always the model's device
    ggml_backend_dev_t  dev     = nullptr;   // its device (null = CPU)
    bool                is_gpu  = false;     // shorthand for model->device >= 0
    bool                validate_graph = false;  // check every node against dev supports_op
    bool                prec_f32 = false;    // GGML_PREC_F32 on every mul_mat (GPU default: true)
    jepa_gallocr_ptr    galloc;              // graph allocator, reused across runs
    std::vector<uint8_t> graph_meta;         // memory for the graph ggml_context
    jepa_ggml_context_ptr ctx_g;             // current graph context (rebuilt per run)
    ggml_cgraph *       gf      = nullptr;   // current graph
    size_t              graph_max_nodes = 0;
    double              last_compute_ms = 0; // wall time of the last ggml_backend_graph_compute
    bool                ac_kv_cache = true;  // keep keys and values across the steps of an AC rollout
    int                 max_batch = 0;       // image items per encoder graph (0 -> JEPA_DEFAULT_MAX_BATCH)
    int                 last_batch = 1;      // items in the graph built last (jepa_context_last_batch)
    size_t              max_graph_bytes = 0; // refuse a batched graph bigger than this (0 -> default)
    std::shared_ptr<void> hjepa_plan;        // src/hjepa-plan.cpp: the f32 weights the planner differentiates through
};

// Image items folded into one encoder graph unless the caller says otherwise. Measured peak-RSS
// growth from B = 1 to B = 32 (docs/performance.md "Batched image encoding"): LeJEPA ViT-S/16
// 52 -> 148 MiB, LeWM ViT-Ti/14 48 -> 107 MiB, I-JEPA ViT-H/14 f16 1230 -> 1597 MiB — i.e.
// ~3-11 MiB of arena per extra item.
#define JEPA_DEFAULT_MAX_BATCH 32
// Hard ceiling on the estimated activation bytes of one encoder graph ($JEPA_MAX_GRAPH_MIB).
#define JEPA_DEFAULT_MAX_GRAPH_BYTES ((size_t) 8 << 30)

// The graph-memory ceiling of this context in bytes ($JEPA_MAX_GRAPH_MIB).
inline size_t jepa_graph_budget(const jepa_context * ctx) {
    return ctx->max_graph_bytes ? ctx->max_graph_bytes : JEPA_DEFAULT_MAX_GRAPH_BYTES;
}

// Rough peak of the ggml activation arena for a transformer over `n_rows` tokens: the fused qkv (3D
// wide), the FFN hidden and a handful of D-wide residuals and norms alive at the same time, all F32.
// It is a deliberate *ceiling* — the real arena reuses blocks, so measured peak RSS grows by ~3.0 MiB
// per LeJEPA image against the 4.3 MiB predicted here, and ~11.5 MiB per I-JEPA ViT-H image against
// 18.8 MiB. That is all a "this request is absurd" guard needs.
double jepa_activation_bytes(double n_rows, int64_t width, int64_t ffn_dim);

// Refuse a request of `bytes` over that ceiling, in the name of the entry point `fn`; the printf-style
// rest says what was asked for. Every size here is the caller's arithmetic, done in double so that it
// cannot wrap, and nothing else stands between it and the allocator.
#if defined(__GNUC__)
__attribute__((format(printf, 4, 5)))
#endif
bool jepa_fits_budget(const jepa_context * ctx, const char * fn, double bytes, const char * fmt, ...);
