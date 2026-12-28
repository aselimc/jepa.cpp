// Which attention path a context can take: the K/V dtype, and the GPU's missing kernels.
#pragma once

#include "core/context.h"

// K/V dtype flash attention should use for this context (resolves JEPA_KV_AUTO by file_type).
ggml_type jepa_context_kv_type(const jepa_context * ctx);
// False when this backend has no flash-attention kernel at `head_dim` and the caller must take the
// naive mul_mat + soft_max_ext path instead. Only head_dim 32 (the V-JEPA 2 / 2.1 masked
// predictors) is affected, and only on CUDA: ggml_cuda_get_best_fattn_kernel switches over
// {40,64,72,80,96,112,128,192,256,320,512,576} and returns NONE for anything else, which the graph
// check of jepa_graph_validate would then reject (docs/architecture.md "GPU backend"). Logs once.
bool jepa_gpu_flash_ok(const jepa_context * ctx, int head_dim);
// Refuse a naive-attention graph whose [N, N, n_head] F32 score matrix does not fit on the device.
// Returns true when it fits (always so on the CPU, which pages); logs the sizes when it does not.
bool jepa_gpu_naive_attn_fits(const jepa_context * ctx, int64_t n_rows, int n_head, const char * what);
