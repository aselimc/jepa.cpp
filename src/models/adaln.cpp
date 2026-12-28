#include "models/adaln.h"
#include "graph/attention.h"
#include "graph/builders.h"

#include <cmath>

ggml_tensor * jepa_build_adaln(jepa_context * ctx, const jepa_adaln_spec & s, ggml_tensor * emb,
                               ggml_tensor * c, ggml_tensor * mask) {
    ggml_context * g = ctx->ctx_g.get();
    const int64_t T = emb->ne[1];
    const size_t es = sizeof(float);

    // x = emb + pos_embed[:T]
    ggml_tensor * x = emb;
    if (s.pos) {
        ggml_tensor * pv = T == s.pos->ne[1] ? s.pos : ggml_view_2d(g, s.pos, s.pos->ne[0], T, s.pos->nb[1], 0);
        x = ggml_add(g, x, pv);
    }
    // H-JEPA runs the transformer at its own width: states and conditioning are projected in
    if (s.in_w)   x = jepa_build_linear(g, x, s.in_w, s.in_b);
    if (s.cond_w) c = jepa_build_linear(g, c, s.cond_w, s.cond_b);
    const int64_t D = x->ne[0];

    ggml_tensor * cs = jepa_build_act(g, c, JEPA_ACT_SILU);   // silu(c), shared by every block's adaLN

    jepa_attn_opts attn;
    attn.flash = ctx->params.use_flash_attn;
    // T <= n_frames (3) queries hit ggml's per-row flash kernel, which rounds q and the PV
    // accumulator to F16 when K/V are F16 (docs/ggml-notes.md §1) — keep K/V in F32, it is free here.
    // That is a CPU-only statement: on CUDA every fattn kernel converts an F32 K/V to F16 into a
    // scratch buffer first, so asking for F32 there only buys an extra pass
    // (docs/architecture.md "Attention and precision").
    attn.kv_type = ctx->is_gpu ? GGML_TYPE_F16 : GGML_TYPE_F32;
    attn.mask = mask;

    for (const jepa_layer & L : *s.layers) {
        ggml_tensor * mod = jepa_build_linear(g, cs, L.adaln_w, L.adaln_b);   // [6D, T]
        ggml_tensor * six[6];
        for (int k = 0; k < 6; k++) {
            six[k] = ggml_cont(g, ggml_view_2d(g, mod, D, T, mod->nb[1], (size_t) k * D * es));
        }
        ggml_tensor * sh_a = six[0], * sc_a = six[1], * g_a = six[2];
        ggml_tensor * sh_m = six[3], * sc_m = six[4], * g_m = six[5];

        // attention half
        ggml_tensor * h = ggml_norm(g, x, s.adaln_eps);                       // LN without affine
        h = ggml_mul(g, h, ggml_scale_bias(g, sc_a, 1.0f, 1.0f));             // * (1 + scale)
        h = ggml_add(g, h, sh_a);                                             // + shift
        if (L.ln1_w) h = jepa_build_layer_norm(g, h, L.ln1_w, L.ln1_b, s.ln_eps);
        ggml_tensor * q, * k, * v;
        jepa_build_qkv(g, h, L, s.n_head, s.head_dim, &q, &k, &v);
        ggml_tensor * a = jepa_build_attention(g, q, k, v, attn);             // [n_head*head_dim, T]
        a = jepa_build_linear(g, a, L.out_w, L.out_b);                        // [D, T]
        x = ggml_add(g, x, ggml_mul(g, a, g_a));

        // mlp half
        h = ggml_norm(g, x, s.adaln_eps);
        h = ggml_mul(g, h, ggml_scale_bias(g, sc_m, 1.0f, 1.0f));
        h = ggml_add(g, h, sh_m);
        if (L.ln2_w) h = jepa_build_layer_norm(g, h, L.ln2_w, L.ln2_b, s.ln_eps);
        ggml_tensor * f = jepa_build_mlp2(g, h, L.up_w, L.up_b, L.down_w, L.down_b, s.act);
        x = ggml_add(g, x, ggml_mul(g, f, g_m));
    }

    x = jepa_build_layer_norm(g, x, s.norm_w, s.norm_b, s.ln_eps);
    if (s.out_w)   x = jepa_build_linear(g, x, s.out_w, s.out_b);
    if (s.proj0_w) x = jepa_build_mlp2(g, x, s.proj0_w, s.proj0_b, s.proj2_w, s.proj2_b, s.proj_act);
    ggml_set_name(x, "pred_next");
    ggml_set_output(x);
    return x;
}

void jepa_causal_mask_f16(int64_t T, std::vector<ggml_fp16_t> & out) {
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
    out.resize((size_t) T * T);
    for (int64_t i = 0; i < T; i++) {
        for (int64_t j = 0; j < T; j++) out[(size_t) i * T + j] = j <= i ? zero : ninf;
    }
}
