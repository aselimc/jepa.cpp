// LeWM (quentinll/lewm-pusht) world model: AdaLN-zero predictor over projected frame embeddings.
//
// Semantics (docs/gguf-schema.md "lewm" + scripts/jepa_convert/selftest.py::lewm_predictor_forward,
// which is the executable spec; the PyTorch original is stable_worldmodel.wm.lewm.module.Predictor):
//
//   c = pred.action_embed.2( silu( pred.action_embed.0( a_t ) ) )        # [T, 192]
//   x = emb + pred.pos_embed[:T]
//   for each of the 6 blocks:
//       sh_a, sc_a, g_a, sh_m, sc_m, g_m = split6( adaln( silu(c) ) )    # [T, 192] each
//       h = LN(x, no affine, eps 1e-6) * (1 + sc_a) + sh_a
//       h = ln1(h)                                    # affine LN, eps 1e-5
//       x = x + g_a * attn_out( causal_attn( qkv(h) ) )                  # 16 heads x 64, no qkv bias
//       h = LN(x, no affine, eps 1e-6) * (1 + sc_m) + sh_m
//       x = x + g_m * ffn_down( gelu_erf( ffn_up( ln2(h) ) ) )
//   x = pred.norm(x)
//   out_t = pred.proj.2( gelu_erf( pred.proj.0( x_t ) ) )                # predicted *next* projected emb
//
// The attention is causal over frames, so row t of the output only depends on frames 0..t: one call
// with T frames yields the prediction after every prefix, and the last row is the next-frame state.
//
// jepa_build_adaln is that graph over a list of tensors rather than over pred.*, because every
// level of an H-JEPA hierarchy is the same transformer under another name (src/models/hjepa.cpp).
#include "models/adaln.h"
#include "core/api-guard.h"
#include "core/log.h"
#include "core/output.h"
#include "graph/builders.h"
#include "graph/exec.h"

#include <cstring>
#include <vector>

// ---------------------------------------------------------------------------------------------
// graph
// ---------------------------------------------------------------------------------------------
// The LeWM predictor. emb: [D, T] F32, act: [action_dim, T] F32, mask: [T, T] causal additive mask
// (F16 for flash, F32 for the naive path) or nullptr for T == 1. Returns [D, T] F32: row t is the
// predicted *next* projected embedding given frames 0..t (the attention is causal over frames).
static ggml_tensor * jepa_build_lewm(jepa_context * ctx, ggml_tensor * emb, ggml_tensor * act, ggml_tensor * mask) {
    const jepa_model * m = ctx->model;
    const jepa_pred_hparams & p = m->hp.pred;

    // action embedding (SiLU inside the 2-layer MLP)
    ggml_tensor * c = jepa_build_mlp2(ctx->ctx_g.get(), act,
                                      m->require("pred.action_embed.0.weight"), m->get("pred.action_embed.0.bias"),
                                      m->require("pred.action_embed.2.weight"), m->get("pred.action_embed.2.bias"),
                                      p.action_act);
    ggml_set_name(c, "act_emb");

    jepa_adaln_spec s;
    s.pos      = m->get("pred.pos_embed");
    s.layers   = &m->pred_layers;
    s.norm_w   = m->require("pred.norm.weight");   s.norm_b  = m->get("pred.norm.bias");
    s.proj0_w  = m->require("pred.proj.0.weight"); s.proj0_b = m->get("pred.proj.0.bias");
    s.proj2_w  = m->require("pred.proj.2.weight"); s.proj2_b = m->get("pred.proj.2.bias");
    s.n_head   = p.n_head;
    s.head_dim = p.head_dim_eff();
    s.ln_eps   = p.ln_eps;
    s.adaln_eps = p.adaln_eps;
    s.act      = p.act;
    s.proj_act = p.proj_act;
    return jepa_build_adaln(ctx, s, emb, c, mask);
}

// ---------------------------------------------------------------------------------------------
// entry points
// ---------------------------------------------------------------------------------------------
static bool lewm_check(const jepa_context * ctx) {
    const jepa_model * m = ctx->model;
    if (!m->hp.pred.present || m->hp.pred.kind != "lewm") {
        jepa_log("jepa: jepa_lewm_predict: '%s' has no LeWM predictor (jepa.pred.kind = '%s')\n",
                 m->hp.name.c_str(), m->hp.pred.kind.c_str());
        return false;
    }
    return true;
}

extern "C" int jepa_lewm_n_frames(const jepa_model * model) {
    return model && model->hp.pred.present ? model->hp.pred.n_frames : 0;
}
extern "C" int jepa_lewm_action_dim(const jepa_model * model) {
    return model && model->hp.pred.present ? model->hp.pred.action_dim : 0;
}

extern "C" int jepa_lewm_predict(jepa_context * ctx, const float * embs, const float * actions,
                                 int n_frames, jepa_output * out) try {
    if (!ctx || !embs || !actions || !out || n_frames <= 0) return -1;
    if (!lewm_check(ctx)) return -1;
    const jepa_model * m = ctx->model;
    const jepa_pred_hparams & p = m->hp.pred;
    const int64_t D = p.embed_dim, A = p.action_dim, T = n_frames;
    if (p.n_frames > 0 && T > p.n_frames) {
        jepa_log("jepa: jepa_lewm_predict: %d frames requested, the predictor has %d position slots\n",
                 n_frames, p.n_frames);
        return -1;
    }
    // The causal mask is the one T^2 term here; the rest is linear. Same ceiling as everywhere else.
    {
        const size_t budget = ctx->max_graph_bytes ? ctx->max_graph_bytes : JEPA_DEFAULT_MAX_GRAPH_BYTES;
        const double need = 2.0 * 2.0 * (double) T * (double) T + (double) T * (D + A) * sizeof(float);
        if (need >= (double) budget) {
            jepa_log("jepa: jepa_lewm_predict: %d frames need about %.1f MiB of graph memory, over the "
                     "%.1f MiB limit ($JEPA_MAX_GRAPH_MIB)\n", n_frames, need / (1024.0 * 1024.0),
                     (double) budget / (1024.0 * 1024.0));
            return -1;
        }
    }

    jepa_graph_begin(ctx, (size_t) p.n_layer * 64 + 128);
    ggml_context * g = ctx->ctx_g.get();
    ggml_tensor * emb = ggml_new_tensor_2d(g, GGML_TYPE_F32, D, T);
    ggml_tensor * act = ggml_new_tensor_2d(g, GGML_TYPE_F32, A, T);
    ggml_set_name(emb, "emb");
    ggml_set_name(act, "action");
    ggml_set_input(emb);
    ggml_set_input(act);

    // causal mask over frames: query i (row) may attend key j (column) iff j <= i. F16 works for
    // both ggml_flash_attn_ext (which requires F16) and ggml_soft_max_ext (docs/ggml-notes.md §2).
    ggml_tensor * mask = nullptr;
    std::vector<ggml_fp16_t> mdata;
    if (T > 1 && p.frame_causal) {
        mask = ggml_new_tensor_2d(g, GGML_TYPE_F16, T, T);
        ggml_set_input(mask);
        jepa_causal_mask_f16(T, mdata);
    }

    ggml_tensor * y = jepa_build_lewm(ctx, emb, act, mask);
    ggml_build_forward_expand(ctx->gf, y);
    if (!jepa_graph_alloc(ctx)) return -1;
    ggml_backend_tensor_set(emb, embs, 0, (size_t) D * T * sizeof(float));
    ggml_backend_tensor_set(act, actions, 0, (size_t) A * T * sizeof(float));
    if (mask) ggml_backend_tensor_set(mask, mdata.data(), 0, mdata.size() * sizeof(ggml_fp16_t));
    if (jepa_graph_compute(ctx) != 0) return -1;

    jepa_rows res;
    if (!res.alloc(T, y->ne[0])) return -1;
    ggml_backend_tensor_get(y, res.data(), 0, res.n_bytes());
    res.release_to(out);
    return 0;
} JEPA_API_CATCH(-1)

extern "C" int jepa_lewm_rollout(jepa_context * ctx, const float * embs, int n_seed,
                                 const float * actions, int n_steps, float * out) try {
    if (!ctx || !embs || !actions || !out || n_seed <= 0 || n_steps <= 0) return -1;
    if (!lewm_check(ctx)) return -1;
    const jepa_model * m = ctx->model;
    const jepa_pred_hparams & p = m->hp.pred;
    const int64_t D = p.embed_dim, A = p.action_dim;
    const int win = p.n_frames > 0 ? p.n_frames : 1;

    // `n_seed + n_steps` in int overflows before the cast, so the sum is taken in int64 and the
    // buffer it sizes is checked against SIZE_MAX before it is asked for.
    const int64_t n_seq = (int64_t) n_seed + n_steps;
    const size_t budget = ctx->max_graph_bytes ? ctx->max_graph_bytes : JEPA_DEFAULT_MAX_GRAPH_BYTES;
    if ((double) n_seq * (double) D * sizeof(float) >= (double) budget) {
        jepa_log("jepa: jepa_lewm_rollout: %d seed + %d step frames of %lld need %.1f MiB for the "
                 "sequence buffer alone, over the %.1f MiB limit ($JEPA_MAX_GRAPH_MIB)\n",
                 n_seed, n_steps, (long long) D,
                 (double) n_seq * (double) D * sizeof(float) / (1024.0 * 1024.0),
                 (double) budget / (1024.0 * 1024.0));
        return -1;
    }
    // Growing frame sequence: the seeds, then one predicted embedding per step.
    std::vector<float> seq((size_t) n_seq * D);
    memcpy(seq.data(), embs, (size_t) n_seed * D * sizeof(float));

    std::vector<float> win_emb((size_t) win * D), win_act((size_t) win * A);
    double total_ms = 0;
    for (int step = 0; step < n_steps; step++) {
        // int64 throughout: `n_seed + step` is a sum of two caller-supplied ints
        const int64_t have = (int64_t) n_seed + step;   // frames known so far
        const int w = have < win ? (int) have : win;    // window length
        const int64_t first = have - w;                 // global index of the first window frame
        memcpy(win_emb.data(), seq.data() + (size_t) first * D, (size_t) w * D * sizeof(float));
        for (int i = 0; i < w; i++) {
            // Frame j uses the action of the step that produced its successor; the seed frames
            // before the last one have no action of their own and reuse actions[0].
            int64_t ai = first + i - ((int64_t) n_seed - 1);
            if (ai < 0) ai = 0;
            if (ai > (int64_t) n_steps - 1) ai = n_steps - 1;
            memcpy(win_act.data() + (size_t) i * A, actions + (size_t) ai * A, (size_t) A * sizeof(float));
        }
        jepa_owned_output step_out;
        if (jepa_lewm_predict(ctx, win_emb.data(), win_act.data(), w, &step_out) != 0) return -1;
        total_ms += ctx->last_compute_ms;
        const float * last = step_out.data + (size_t) (w - 1) * D;
        memcpy(seq.data() + (size_t) have * D, last, (size_t) D * sizeof(float));
        memcpy(out + (size_t) step * D, last, (size_t) D * sizeof(float));
    }
    ctx->last_compute_ms = total_ms;
    return 0;
} JEPA_API_CATCH(-1)

// ---------------------------------------------------------------------------------------------
// projector
// ---------------------------------------------------------------------------------------------
int jepa_lewm_project_rows(jepa_context * ctx, const float * cls_rows, int n_rows, jepa_output * out) try {
    if (!ctx || !cls_rows || !out || n_rows <= 0) return -1;
    const jepa_model * m = ctx->model;
    if (!m->proj0_w || !m->proj2_w) {
        jepa_log("jepa: model has no enc.proj.* projector\n");
        return -1;
    }
    const int64_t D = m->hp.enc.embed_dim;
    if ((double) D * (double) n_rows * sizeof(float) >= (double) SIZE_MAX) {
        jepa_log("jepa: jepa_lewm_project_rows: %d rows of %lld do not fit in memory\n", n_rows, (long long) D);
        return -1;
    }
    jepa_graph_begin(ctx, 64);
    ggml_tensor * inp = ggml_new_tensor_2d(ctx->ctx_g.get(), GGML_TYPE_F32, D, n_rows);
    ggml_set_input(inp);
    ggml_tensor * y = jepa_build_mlp2(ctx->ctx_g.get(), inp, m->proj0_w, m->proj0_b, m->proj2_w, m->proj2_b, m->hp.enc.proj_act);
    ggml_set_output(y);
    std::vector<float> res;
    if (jepa_graph_run(ctx, inp, cls_rows, (size_t) D * n_rows * sizeof(float), y, res) != 0) return -1;
    return jepa_output_copy(out, res.data(), n_rows, y->ne[0]);
} JEPA_API_CATCH(-1)

int jepa_lewm_project(jepa_context * ctx, const jepa_output * enc, jepa_output * out) {
    if (!ctx || !enc || !enc->data || !out || enc->n_tokens < 1) return -1;
    if (!ctx->model->hp.enc.cls_token) {
        jepa_log("jepa: jepa_lewm_project: model has no CLS token\n");
        return -1;
    }
    return jepa_lewm_project_rows(ctx, enc->data, 1, out);
}
