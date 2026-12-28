// Graph building blocks shared by every encoder, predictor and head. Tensors are in ggml order:
// ne[0] is the feature dimension.
#pragma once

#include "core/hparams.h"
#include "core/model.h"
#include "ggml.h"

#include <functional>

// Options shared by the attention / block builders.
struct jepa_attn_opts {
    bool      flash    = true;             // ggml_flash_attn_ext vs mul_mat + soft_max_ext
    ggml_type kv_type  = GGML_TYPE_F16;    // dtype K/V are cast to for flash attention (F16 or F32)
    ggml_tensor * mask = nullptr;          // optional additive mask [n_kv, n_q(_pad)] F16 (flash) / F32 (naive)
    float     scale    = 0.0f;             // 0 -> 1/sqrt(head_dim)
};

// Hook applied to the q and k views ([head_dim, n_head, N], row-contiguous) before attention.
// Used by the video encoder for 3-D RoPE. Must return a tensor of the same shape.
using jepa_qk_hook = std::function<ggml_tensor * (ggml_context * ctx, ggml_tensor * x, bool is_k)>;

// Replaces the k and v views a block attends to, after qk_hook. Used to prepend cached frames.
using jepa_kv_hook = std::function<void(ggml_context * ctx, ggml_tensor ** k, ggml_tensor ** v)>;

struct jepa_block_opts {
    float       ln_eps  = 1e-6f;
    jepa_act_id act     = JEPA_ACT_GELU_ERF;
    int         n_head  = 0;
    int         head_dim = 0;              // 0 -> embed_dim / n_head
    jepa_attn_opts attn;
    jepa_qk_hook   qk_hook;               // optional
    jepa_kv_hook   kv_hook;               // optional
};

// Set by jepa_graph_begin from the context it is building for (thread_local: two contexts on two
// devices in two threads keep their own value). When true, jepa_build_linear marks every mul_mat
// GGML_PREC_F32 — a no-op on the CPU backend, and on CUDA the difference between cuBLAS
// accumulating an f16 weight's GEMM in F16 (max rel err 4.6e-03 vs the CPU) and in F32 (2.6e-05,
// 177x better) — docs/architecture.md "Attention and precision".
extern thread_local bool jepa_mul_mat_prec_f32;
// Set the same way. True for a CPU context: jepa_build_act then uses the vectorised erf GELU of
// graph/gelu.h, a custom op that only the CPU backend can run.
extern thread_local bool jepa_act_on_cpu;

// y = norm(x, eps) * w + b   (w / b may be nullptr)
ggml_tensor * jepa_build_layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps);
// y = w x + b   with w [in, out] (PyTorch [out, in]); b may be nullptr
ggml_tensor * jepa_build_linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b);
// Overwrites x on a CPU context when act is JEPA_ACT_GELU_ERF, so pass a tensor nothing else reads.
ggml_tensor * jepa_build_act(ggml_context * ctx, ggml_tensor * x, jepa_act_id act);
// 2-layer MLP: w2(act(w1 x + b1)) + b2
ggml_tensor * jepa_build_mlp2(ggml_context * ctx, ggml_tensor * x,
                              ggml_tensor * w1, ggml_tensor * b1, ggml_tensor * w2, ggml_tensor * b2, jepa_act_id act);
// Multi-head attention. q: [head_dim, n_head, N_q, B], k/v: [head_dim, n_head, N_kv, B]
// (row-contiguous views are fine; B = ne[3] is the independent-item batch, 1 for a single sequence).
// Returns [n_head*head_dim, N_q, B] contiguous F32 (== [n_head*head_dim, N_q] when B == 1).
ggml_tensor * jepa_build_attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                   const jepa_attn_opts & opts);
// q/k/v projection of a block: returns the three [head_dim, n_head, N, B] views (fused or separate),
// with B = x->ne[2] the batch of independent items.
void jepa_build_qkv(ggml_context * ctx, ggml_tensor * x, const jepa_layer & L, int n_head, int head_dim,
                    ggml_tensor ** q, ggml_tensor ** k, ggml_tensor ** v);
// Pre-LN transformer block: x += ls1*attn(ln1(x)); x += ls2*ffn(ln2(x)). x: [D, N] or [D, N, B] F32
// (B independent items; every op broadcasts the weights over it and attention keeps the items apart).
ggml_tensor * jepa_build_block(ggml_context * ctx, ggml_tensor * x, const jepa_layer & L, const jepa_block_opts & opts);
