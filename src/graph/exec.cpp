#include "graph/exec.h"
#include "core/log.h"
#include "graph/builders.h"

#include <chrono>

void jepa_graph_begin(jepa_context * ctx, size_t max_nodes) {
    jepa_mul_mat_prec_f32 = ctx->prec_f32;   // read by jepa_build_linear while this graph is built
    jepa_act_on_cpu       = !ctx->is_gpu;    // read by jepa_build_act
    if (max_nodes < 64) max_nodes = 64;
    const size_t mem = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + 4096;
    ctx->ctx_g.reset();   // before graph_meta, which its tensors live in, may move
    ctx->gf = nullptr;
    ctx->graph_meta.resize(mem);
    ggml_init_params ip = { mem, ctx->graph_meta.data(), true };
    ctx->ctx_g.reset(ggml_init(ip));
    ctx->gf = ggml_new_graph_custom(ctx->ctx_g.get(), max_nodes, false);
    ctx->graph_max_nodes = max_nodes;
}

// docs/architecture.md "GPU backend": ggml_backend_cuda_graph_compute walks the graph and calls
// ggml_cuda_compute_forward on every node without ever consulting supports_op — that predicate is
// wired only into the *device* interface, which only ggml_backend_sched reads. A node the backend
// cannot really run (the classic being ggml_roll on a strided view, whose CUDA kernel indexes as
// if the tensor were contiguous) therefore produces no error, no warning and a wrong answer. This
// walk is what turns that into a loud failure, and what makes qualifying a new backend one run.
// ggml's own predicate, which is static in ggml-backend.cpp (same four ops).
static bool jepa_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

bool jepa_graph_validate(jepa_context * ctx) {
    if (!ctx->validate_graph || !ctx->dev) return true;
    const int n = ggml_graph_n_nodes(ctx->gf);
    int n_bad = 0;
    for (int i = 0; i < n; i++) {
        ggml_tensor * node = ggml_graph_node(ctx->gf, i);
        // view ops are pure metadata and never dispatch a kernel
        if (node->op == GGML_OP_NONE || jepa_is_view_op(node->op)) continue;
        if (ggml_backend_dev_supports_op(ctx->dev, node)) continue;
        if (++n_bad <= 8) {   // enough to identify the pattern; the count below has the rest
            const ggml_tensor * s0 = node->src[0];
            jepa_log("jepa: node %d '%s' (%s, %s [%lld,%lld,%lld,%lld]) is not supported by %s"
                     "%s\n",
                     i, node->name, ggml_op_name(node->op), ggml_type_name(node->type),
                     (long long) node->ne[0], (long long) node->ne[1],
                     (long long) node->ne[2], (long long) node->ne[3],
                     ggml_backend_dev_name(ctx->dev),
                     s0 && !ggml_is_contiguous(s0) ? "  [src0 is not contiguous]" : "");
        }
    }
    if (n_bad > 0) {
        jepa_log("jepa: %d of %d graph nodes cannot run on %s — refusing to compute, because this "
                 "backend would silently produce a wrong answer "
                 "(docs/architecture.md 'GPU backend'). Run on the CPU, or fix the graph.\n", n_bad, n, ggml_backend_dev_name(ctx->dev));
        return false;
    }
    return true;
}

bool jepa_graph_alloc(jepa_context * ctx) {
    if (!jepa_graph_validate(ctx)) return false;
    if (!ggml_gallocr_alloc_graph(ctx->galloc.get(), ctx->gf)) {
        jepa_log("jepa: ggml_gallocr_alloc_graph failed (%d nodes)\n", ggml_graph_n_nodes(ctx->gf));
        return false;
    }
    return true;
}

int jepa_graph_compute(jepa_context * ctx) {
    auto t0 = std::chrono::steady_clock::now();
    ggml_status st = ggml_backend_graph_compute(ctx->backend.get(), ctx->gf);
    auto t1 = std::chrono::steady_clock::now();
    ctx->last_compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (st != GGML_STATUS_SUCCESS) {
        jepa_log("jepa: ggml_backend_graph_compute failed (status %d)\n", (int) st);
        return -1;
    }
    return 0;
}

int jepa_graph_run(jepa_context * ctx, ggml_tensor * inp, const float * inp_data, size_t inp_bytes,
                   ggml_tensor * out_t, std::vector<float> & out) {
    ggml_build_forward_expand(ctx->gf, out_t);
    if (!jepa_graph_alloc(ctx)) return -1;
    if (inp && inp_data) {
        if (inp_bytes != ggml_nbytes(inp)) {
            jepa_log("jepa: input size mismatch (%zu vs tensor %zu bytes)\n", inp_bytes, ggml_nbytes(inp));
            return -1;
        }
        ggml_backend_tensor_set(inp, inp_data, 0, inp_bytes);
    }
    if (jepa_graph_compute(ctx) != 0) return -1;
    out.resize((size_t) ggml_nelements(out_t));
    if (out_t->type != GGML_TYPE_F32) {
        jepa_log("jepa: output tensor is not F32\n");
        return -1;
    }
    ggml_backend_tensor_get(out_t, out.data(), 0, ggml_nbytes(out_t));
    return 0;
}
