// Building, checking and running one graph on a context's backend.
#pragma once

#include "core/context.h"

#include <vector>

// Start a new graph: (re)creates ctx->ctx_g (no_alloc) and ctx->gf sized for max_nodes nodes.
void jepa_graph_begin(jepa_context * ctx, size_t max_nodes);
// Walk the built graph and check every node against the compute device's supports_op. Returns
// true when the whole graph runs on the backend; otherwise logs each offending node and returns
// false. NOT optional on a GPU: ggml_backend_cuda_graph_compute dispatches every node without
// consulting supports_op, so an unsupported node produces a wrong answer with no error at all
// (docs/architecture.md "GPU backend" — the pre-refactor RoPE chain scored cosine 0.99996,
// which would have
// passed the f16 parity gate). Runs whenever the backend is not the CPU; $JEPA_VALIDATE_GRAPH=1
// forces it on the CPU too and =0 turns it off.
bool jepa_graph_validate(jepa_context * ctx);
// Allocate the graph's tensors with the context's allocator (call after ggml_build_forward_expand;
// input tensors can be filled with ggml_backend_tensor_set afterwards). Validates first.
bool jepa_graph_alloc(jepa_context * ctx);
// Run the current graph on the CPU backend with ctx->n_threads. Returns 0 on success.
int  jepa_graph_compute(jepa_context * ctx);

// Convenience: alloc + set one input + compute + fetch one output.
// Returns 0 on success; out is resized to ggml_nelements(out_t) floats.
int  jepa_graph_run(jepa_context * ctx, ggml_tensor * inp, const float * inp_data, size_t inp_bytes,
                    ggml_tensor * out_t, std::vector<float> & out);
