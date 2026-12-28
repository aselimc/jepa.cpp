#include "graph/builders.h"
#include "graph/gelu.h"

#include <cmath>

ggml_tensor * jepa_build_layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
    x = ggml_norm(ctx, x, eps);
    if (w) x = ggml_mul(ctx, x, w);
    if (b) x = ggml_add(ctx, x, b);
    return x;
}

thread_local bool jepa_mul_mat_prec_f32 = false;
thread_local bool jepa_act_on_cpu       = false;

ggml_tensor * jepa_build_linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    x = ggml_mul_mat(ctx, w, x);
    // On CUDA an f16 weight otherwise runs cuBLAS at CUBLAS_COMPUTE_16F *and* (on Ada, where
    // prefer_f32_output is off) writes the GEMM output as half — F16 accumulation over a 1024- to
    // 5120-long reduction. GGML_PREC_F32 is a no-op on the CPU and on quantized weights (they never
    // reach cuBLAS), and it does not touch f32 weights either, whose "F32" path is TF32 by way of
    // the CUBLAS_GEMM_DEFAULT_TENSOR_OP algo enum and cannot be made strict from here at all.
    if (jepa_mul_mat_prec_f32) ggml_mul_mat_set_prec(x, GGML_PREC_F32);
    if (b) x = ggml_add(ctx, x, b);
    return x;
}

ggml_tensor * jepa_build_act(ggml_context * ctx, ggml_tensor * x, jepa_act_id act) {
    switch (act) {
        case JEPA_ACT_GELU_ERF:  return jepa_act_on_cpu ? jepa_build_gelu_erf_cpu(ctx, x) : ggml_gelu_erf(ctx, x);
        case JEPA_ACT_GELU_TANH: return ggml_gelu(ctx, x);
        case JEPA_ACT_SILU:      return ggml_silu(ctx, x);
        case JEPA_ACT_RELU:      return ggml_relu(ctx, x);
    }
    return x;
}

ggml_tensor * jepa_build_mlp2(ggml_context * ctx, ggml_tensor * x,
                              ggml_tensor * w1, ggml_tensor * b1, ggml_tensor * w2, ggml_tensor * b2, jepa_act_id act) {
    x = jepa_build_linear(ctx, x, w1, b1);
    x = jepa_build_act(ctx, x, act);
    return jepa_build_linear(ctx, x, w2, b2);
}

void jepa_build_qkv(ggml_context * ctx, ggml_tensor * x, const jepa_layer & L, int n_head, int head_dim,
                    ggml_tensor ** q, ggml_tensor ** k, ggml_tensor ** v) {
    const int64_t N = x->ne[1];
    const int64_t B = x->ne[2];                                        // batched items (1 = one sequence)
    const int64_t inner = (int64_t) n_head * head_dim;
    if (L.qkv_w) {
        ggml_tensor * qkv = jepa_build_linear(ctx, x, L.qkv_w, L.qkv_b);   // [3*inner, N, B]
        GGML_ASSERT(qkv->ne[0] == 3 * inner);
        const size_t es = ggml_element_size(qkv);
        // [head_dim, n_head, N, B]; for B == 1 these are byte-for-byte the old ggml_view_3d views
        // (view_3d sets nb[3] = nb[2]*ne[2] = qkv->nb[2], which is what is passed here).
        *q = ggml_view_4d(ctx, qkv, head_dim, n_head, N, B, head_dim * es, qkv->nb[1], qkv->nb[2], 0);
        *k = ggml_view_4d(ctx, qkv, head_dim, n_head, N, B, head_dim * es, qkv->nb[1], qkv->nb[2], inner * es);
        *v = ggml_view_4d(ctx, qkv, head_dim, n_head, N, B, head_dim * es, qkv->nb[1], qkv->nb[2], 2 * inner * es);
    } else {
        GGML_ASSERT(L.q_w && L.k_w && L.v_w);
        *q = ggml_reshape_4d(ctx, jepa_build_linear(ctx, x, L.q_w, L.q_b), head_dim, n_head, N, B);
        *k = ggml_reshape_4d(ctx, jepa_build_linear(ctx, x, L.k_w, L.k_b), head_dim, n_head, N, B);
        *v = ggml_reshape_4d(ctx, jepa_build_linear(ctx, x, L.v_w, L.v_b), head_dim, n_head, N, B);
    }
}

ggml_tensor * jepa_build_attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                   const jepa_attn_opts & opts) {
    const int64_t hd = q->ne[0], n_head = q->ne[1], n_q = q->ne[2], B = q->ne[3];
    const float scale = opts.scale > 0.0f ? opts.scale : 1.0f / sqrtf((float) hd);
    // [hd, n_head, N, B] -> [hd, N, n_head, B]: the item index stays on ne[3], which both
    // ggml_flash_attn_ext and ggml_mul_mat iterate as an outer batch loop — no item ever sees
    // another item's keys (docs/ggml-notes.md §1: q/k/v [D, N, H, ne3], res [D, H, N, ne3]).
    ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
    ggml_tensor * kp = ggml_permute(ctx, k, 0, 2, 1, 3);
    ggml_tensor * vp = ggml_permute(ctx, v, 0, 2, 1, 3);
    if (opts.flash) {
        if (kp->type != opts.kv_type) kp = ggml_cast(ctx, kp, opts.kv_type);
        if (vp->type != opts.kv_type) vp = ggml_cast(ctx, vp, opts.kv_type);
        ggml_tensor * out = ggml_flash_attn_ext(ctx, qp, kp, vp, opts.mask, scale, 0.0f, 0.0f);  // [hd, n_head, n_q, B]
        ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
        return ggml_reshape_3d(ctx, out, hd * n_head, n_q, B);
    }
    // naive: softmax(k^T q * scale) v
    ggml_tensor * kq = ggml_mul_mat(ctx, kp, qp);                       // [n_kv, n_q, n_head, B]
    kq = ggml_soft_max_ext(ctx, kq, opts.mask, scale, 0.0f);
    ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3)); // [n_kv, hd, n_head, B]
    ggml_tensor * kqv = ggml_mul_mat(ctx, vt, kq);                      // [hd, n_q, n_head, B]
    ggml_tensor * out = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3)); // [hd, n_head, n_q, B]
    return ggml_reshape_3d(ctx, out, hd * n_head, n_q, B);
}

ggml_tensor * jepa_build_block(ggml_context * ctx, ggml_tensor * x, const jepa_layer & L, const jepa_block_opts & opts) {
    const int64_t D = x->ne[0];
    const int n_head = opts.n_head;
    const int head_dim = opts.head_dim > 0 ? opts.head_dim : (int) (D / n_head);
    GGML_ASSERT(n_head > 0 && head_dim > 0);

    // attention
    ggml_tensor * h = jepa_build_layer_norm(ctx, x, L.ln1_w, L.ln1_b, opts.ln_eps);
    ggml_tensor * q, * k, * v;
    jepa_build_qkv(ctx, h, L, n_head, head_dim, &q, &k, &v);
    if (opts.qk_hook) {
        q = opts.qk_hook(ctx, q, false);
        k = opts.qk_hook(ctx, k, true);
    }
    if (opts.kv_hook) opts.kv_hook(ctx, &k, &v);
    ggml_tensor * a = jepa_build_attention(ctx, q, k, v, opts.attn);
    a = jepa_build_linear(ctx, a, L.out_w, L.out_b);
    if (L.ls1) a = ggml_mul(ctx, a, L.ls1);
    x = ggml_add(ctx, x, a);

    // ffn
    h = jepa_build_layer_norm(ctx, x, L.ln2_w, L.ln2_b, opts.ln_eps);
    ggml_tensor * f = jepa_build_linear(ctx, h, L.up_w, L.up_b);
    f = jepa_build_act(ctx, f, opts.act);
    f = jepa_build_linear(ctx, f, L.down_w, L.down_b);
    if (L.ls2) f = ggml_mul(ctx, f, L.ls2);
    x = ggml_add(ctx, x, f);
    return x;
}
