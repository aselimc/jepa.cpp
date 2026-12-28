#include "models/head.h"
#include "core/api-guard.h"
#include "core/log.h"
#include "core/output.h"
#include "graph/builders.h"
#include "graph/exec.h"
#include "models/encoder.h"

#include <algorithm>
#include <cmath>

// HF VJEPA2AttentivePooler + classifier, in this exact order (VJEPA_NOTES.md S2):
//   x = enc_out; for i in 0..n_pool_layers-1: x = block_i(x)        # plain self-attention, no RoPE
//   q0 = head.query (raw, un-normalised); kv = ln_kv(x)             # the LN is on K/V only
//   o  = softmax(q Wq^T (kv Wk^T)^T / sqrt(hd)) (kv Wv^T)           # NO output projection
//   y  = q0 + o ; y += ffn_down(gelu(ffn_up(ln2(y))))               # residual on the RAW query
//   logits = y Wcls^T + bcls                                        # no final norm
ggml_tensor * jepa_build_head(jepa_context * ctx, ggml_tensor * inp, ggml_tensor ** pooled_out) {
    const jepa_model * m = ctx->model;
    const jepa_enc_hparams & e = m->hp.enc;
    ggml_context * g = ctx->ctx_g.get();
    const int64_t D = e.embed_dim, N = inp->ne[1];
    const int n_head = e.n_head, hd = e.head_dim();

    ggml_tensor * x = inp;
    jepa_block_opts opts = jepa_encoder_block_opts(ctx);   // same ln_eps / act / heads, no RoPE hook
    for (size_t i = 0; i < m->head_layers.size(); i++) {
        x = jepa_build_block(g, x, m->head_layers[i], opts);
    }

    ggml_tensor * q0 = ggml_reshape_2d(g, m->require("head.query"), D, 1);
    ggml_tensor * kv = jepa_build_layer_norm(g, x, m->require("head.xattn.ln_kv.weight"),
                                             m->get("head.xattn.ln_kv.bias"), e.ln_eps);
    ggml_tensor * q = jepa_build_linear(g, q0, m->require("head.xattn.q.weight"), m->get("head.xattn.q.bias"));
    ggml_tensor * k = jepa_build_linear(g, kv, m->require("head.xattn.k.weight"), m->get("head.xattn.k.bias"));
    ggml_tensor * v = jepa_build_linear(g, kv, m->require("head.xattn.v.weight"), m->get("head.xattn.v.bias"));
    jepa_attn_opts ao;
    ao.flash = ctx->params.use_flash_attn;
    // N_q == 1 -> ggml's per-row kernel, which would round q and the PV accumulator to F16 with
    // F16 K/V (docs/ggml-notes.md S1). CPU-only: on CUDA the vec kernel converts an F32 K to F16
    // before it runs and accumulates PV in F16 anyway, so F32 there is a wasted pass
    // (docs/architecture.md "Attention and precision").
    ao.kv_type = ctx->is_gpu ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_tensor * o = jepa_build_attention(g, ggml_reshape_3d(g, q, hd, n_head, 1),
                                              ggml_reshape_3d(g, k, hd, n_head, N),
                                              ggml_reshape_3d(g, v, hd, n_head, N), ao);   // [D, 1]
    ggml_tensor * y = ggml_add(g, o, q0);                       // residual = the raw query token
    ggml_tensor * h = jepa_build_layer_norm(g, y, m->require("head.xattn.ln2.weight"), m->get("head.xattn.ln2.bias"), e.ln_eps);
    h = jepa_build_mlp2(g, h, m->require("head.xattn.ffn_up.weight"), m->get("head.xattn.ffn_up.bias"),
                        m->require("head.xattn.ffn_down.weight"), m->get("head.xattn.ffn_down.bias"), e.act);
    y = ggml_add(g, y, h);
    ggml_set_name(y, "pooled");
    ggml_set_output(y);
    if (pooled_out) *pooled_out = y;
    ggml_tensor * logits = jepa_build_linear(g, y, m->require("head.cls.weight"), m->get("head.cls.bias"));
    ggml_set_name(logits, "logits");
    ggml_set_output(logits);
    return logits;
}

int jepa_head_ex(jepa_context * ctx, const jepa_output * enc, jepa_output * pooled, jepa_output * logits) try {
    if (!ctx || !enc || !enc->data || enc->n_tokens <= 0) return -1;
    const jepa_model * m = ctx->model;
    if (!m->hp.head.present || m->hp.head.kind != "attentive_pool") {
        jepa_log("jepa: jepa_head: model '%s' has no attentive-pool head\n", m->hp.name.c_str());
        return -1;
    }
    if (enc->dim != m->hp.enc.embed_dim) {
        jepa_log("jepa: jepa_head: encoder rows are %lld wide, expected %d\n", (long long) enc->dim, m->hp.enc.embed_dim);
        return -1;
    }
    if ((double) enc->n_tokens * (double) enc->dim * sizeof(float) >= (double) SIZE_MAX) {
        jepa_log("jepa: jepa_head: %lld x %lld tokens do not fit in memory\n",
                 (long long) enc->n_tokens, (long long) enc->dim);
        return -1;
    }
    const int64_t D = enc->dim, N = enc->n_tokens;
    jepa_graph_begin(ctx, (size_t) m->hp.head.n_pool_layers * 64 + 128);
    ggml_tensor * inp = ggml_new_tensor_2d(ctx->ctx_g.get(), GGML_TYPE_F32, D, N);
    ggml_set_name(inp, "tokens");
    ggml_set_input(inp);
    ggml_tensor * pooled_t = nullptr;
    ggml_tensor * logits_t = jepa_build_head(ctx, inp, &pooled_t);
    if (!logits_t) return -1;
    ggml_build_forward_expand(ctx->gf, pooled_t);
    ggml_build_forward_expand(ctx->gf, logits_t);
    if (!jepa_graph_alloc(ctx)) return -1;
    ggml_backend_tensor_set(inp, enc->data, 0, (size_t) D * N * sizeof(float));
    if (jepa_graph_compute(ctx) != 0) return -1;
    // both or neither: a failure hands back no half-filled pair
    jepa_rows pooled_rows, logits_rows;
    if (pooled && !pooled_rows.alloc(1, D)) return -1;
    if (logits && !logits_rows.alloc(1, logits_t->ne[0])) return -1;
    if (pooled) {
        ggml_backend_tensor_get(pooled_t, pooled_rows.data(), 0, pooled_rows.n_bytes());
        pooled_rows.release_to(pooled);
    }
    if (logits) {
        ggml_backend_tensor_get(logits_t, logits_rows.data(), 0, logits_rows.n_bytes());
        logits_rows.release_to(logits);
    }
    return 0;
} JEPA_API_CATCH(-1)

int jepa_head(jepa_context * ctx, const jepa_output * enc, jepa_output * out) {
    return jepa_head_ex(ctx, enc, nullptr, out);
}

// ---------------------------------------------------------------------------------------------
// class scores
// ---------------------------------------------------------------------------------------------
void jepa_softmax(const float * logits, int n, float * probs) {
    if (n <= 0 || !logits || !probs) return;
    float mx = logits[0];
    for (int i = 1; i < n; i++) mx = logits[i] > mx ? logits[i] : mx;
    double sum = 0;
    for (int i = 0; i < n; i++) { probs[i] = expf(logits[i] - mx); sum += probs[i]; }
    const float inv = (float) (1.0 / (sum > 0 ? sum : 1.0));
    for (int i = 0; i < n; i++) probs[i] *= inv;
}

int jepa_top_k(const float * logits, int n, int k, int32_t * idx) try {
    if (n <= 0 || k <= 0 || !logits || !idx) return 0;
    if (k > n) k = n;
    std::vector<int32_t> order(n);
    for (int i = 0; i < n; i++) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int32_t a, int32_t b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; });
    for (int i = 0; i < k; i++) idx[i] = order[i];
    return k;
} JEPA_API_CATCH(0)
