// Load-time binding and validation of an H-JEPA hierarchy (called by the loader).

#include "loader/loader.h"
#include "core/log.h"
#include "models/hjepa.h"

#include <cinttypes>
#include <string>

namespace {

// Every graph below reads its weights through jepa_model::get and multiplies or adds them without
// further checks, so a file whose tensors do not have the shapes its metadata promises has to be
// refused here: inside the builders it is a GGML_ASSERT, i.e. an abort on an untrusted file.
struct binder {
    const jepa_model & m;
    bool ok = true;

    void fail(const char * fmt, const std::string & name, int64_t a = 0, int64_t b = 0) {
        jepa_log(fmt, name.c_str(), a, b);
        ok = false;
    }
    // f32 vector of exactly n values. Returns whether it is there.
    bool vec(const std::string & name, int64_t n, bool required) {
        ggml_tensor * t = m.get(name);
        if (!t) {
            if (required) fail("jepa: hjepa: required tensor %s is missing\n", name);
            return false;
        }
        if (t->type != GGML_TYPE_F32) fail("jepa: hjepa: tensor %s has to be f32\n", name);
        if (ggml_nelements(t) != n) fail("jepa: hjepa: tensor %s holds %" PRId64 " values, expected %" PRId64 "\n", name, ggml_nelements(t), n);
        return true;
    }
    // Linear `name`.weight [n_in, n_out] (+ optional f32 bias of n_out); 0 = any. Returns the
    // output width, or 0 when the tensor is absent.
    int64_t lin(const std::string & name, int64_t n_in, int64_t n_out, bool required) {
        ggml_tensor * w = m.get(name + ".weight");
        if (!w) {
            if (required) fail("jepa: hjepa: required tensor %s.weight is missing\n", name);
            return 0;
        }
        if (ggml_n_dims(w) > 2 || (n_in > 0 && w->ne[0] != n_in) || (n_out > 0 && w->ne[1] != n_out)) {
            jepa_log("jepa: hjepa: tensor %s.weight has shape [%" PRId64 ", %" PRId64 "], expected [%" PRId64 ", %" PRId64 "]\n",
                     name.c_str(), w->ne[0], w->ne[1], n_in > 0 ? n_in : w->ne[0], n_out > 0 ? n_out : w->ne[1]);
            ok = false;
        }
        vec(name + ".bias", w->ne[1], false);
        return w->ne[1];
    }
    // f32 table [dim, >= min_rows]
    void table(const std::string & name, int64_t dim, int64_t min_rows, bool required) {
        ggml_tensor * t = m.get(name);
        if (!t) {
            if (required) fail("jepa: hjepa: required tensor %s is missing\n", name);
            return;
        }
        if (t->type != GGML_TYPE_F32) fail("jepa: hjepa: tensor %s has to be f32\n", name);
        if (ggml_n_dims(t) > 2 || t->ne[0] != dim || t->ne[1] < min_rows) {
            fail("jepa: hjepa: tensor %s needs width %" PRId64 " and at least %" PRId64 " rows\n", name, dim, min_rows);
        }
    }
    void want(bool cond, const char * what, int level) {
        if (cond) return;
        jepa_log("jepa: hjepa: level %d: %s\n", level, what);
        ok = false;
    }
};

}  // namespace

bool jepa_hjepa_bind(jepa_model & m) {
    const jepa_hjepa_hparams & hj = m.hp.hjepa;
    const int64_t Dv = m.hp.enc.embed_dim;
    binder b{m};
    m.hj_pred_layers.assign(hj.levels.size(), {});
    m.hj_act_enc_layers.assign(hj.levels.size(), {});
    if (!m.hp.enc.cls_token) {
        jepa_log("jepa: hjepa: the level-1 state is read off the CLS token, but jepa.enc.cls_token is false\n");
        return false;
    }

    for (size_t li = 0; li < hj.levels.size() && b.ok; li++) {
        const int k = (int) li + 1;
        const jepa_hjepa_level & lv = hj.levels[li];
        const jepa_hjepa_level * below = li ? &hj.levels[li - 1] : nullptr;
        const std::string p = jepa_hjepa_prefix(k);

        // ---- state encoder
        if (k == 1) {
            b.want(lv.stride == 1, "level 1 must have stride 1", k);
            b.want(lv.act_enc_kind == "none", "level 1 has no action encoder (jepa.hjepa.act_enc_kind must be 'none')", k);
            if (hj.proj_kind == "mlp") {
                const int64_t h = b.lin(p + "enc.proj.0", Dv, 0, true);
                b.lin(p + "enc.proj.2", h, hj.pixel_dim, true);
            } else if (hj.proj_kind == "layernorm") {
                b.vec(p + "enc.proj_ln.weight", Dv, true);
                b.vec(p + "enc.proj_ln.bias", Dv, false);
                b.want(hj.pixel_dim == Dv, "a layernorm projector cannot change the width (jepa.hjepa.pixel_dim)", k);
            } else if (hj.proj_kind == "identity") {
                b.want(hj.pixel_dim == Dv, "an identity projector cannot change the width (jepa.hjepa.pixel_dim)", k);
            } else {
                b.want(false, "jepa.hjepa.proj_kind must be mlp | layernorm | identity", k);
            }
            if (lv.enc_kind == "vit_proprio") {
                b.want(hj.proprio_dim > 0, "enc_kind 'vit_proprio' needs jepa.hjepa.proprio_dim > 0", k);
                const int64_t h = b.lin(p + "enc.proprio.0", hj.proprio_dim, 0, true);
                b.vec(p + "enc.proprio.ln.weight", h, true);
                b.vec(p + "enc.proprio.ln.bias", h, false);
                const int64_t q = b.lin(p + "enc.proprio.2", h, 0, true);
                b.want(hj.pixel_dim + q == lv.embed_dim, "pixel and proprio widths do not add up to jepa.hjepa.embed_dim", k);
            } else if (lv.enc_kind == "vit") {
                b.want(hj.pixel_dim == lv.embed_dim, "jepa.hjepa.pixel_dim differs from the level's embed_dim", k);
            } else {
                b.want(false, "jepa.hjepa.enc_kind must be vit | vit_proprio at level 1", k);
            }
        } else {
            if (lv.enc_kind == "latent_mlp") {
                b.vec(p + "enc.in_norm.weight", below->embed_dim, true);
                b.vec(p + "enc.in_norm.bias", below->embed_dim, false);
                const int64_t h = b.lin(p + "enc.fc1", below->embed_dim, 0, true);
                b.lin(p + "enc.fc2", h, lv.embed_dim, true);
                if (b.vec(p + "enc.out_norm.weight", lv.embed_dim, false)) b.vec(p + "enc.out_norm.bias", lv.embed_dim, false);
            } else if (lv.enc_kind == "identity") {
                b.want(lv.embed_dim == below->embed_dim, "an identity encoder cannot change the width", k);
            } else {
                b.want(false, "jepa.hjepa.enc_kind must be latent_mlp | identity above level 1", k);
            }

            // ---- action encoder: a chunk of `stride` action embeddings of the level below -> one latent action
            const int64_t E = below->act_embed_dim;
            if (lv.act_enc_kind == "seq") {
                const int64_t d = lv.act_enc_dim;
                b.want(d > 0 && lv.act_enc_n_head > 0 && d % lv.act_enc_n_head == 0 && lv.act_enc_n_layer > 0,
                       "a 'seq' action encoder needs act_enc_dim divisible by act_enc_n_head and at least one layer", k);
                b.want(lv.stride <= lv.act_enc_max_chunk, "stride exceeds jepa.hjepa.act_enc_max_chunk", k);
                if (!b.ok) break;
                b.lin(p + "act_enc.step", E, d, true);
                b.table(p + "act_enc.pos", d, (int64_t) lv.act_enc_max_chunk + 1, true);
                for (int i = 0; i < lv.act_enc_n_layer && b.ok; i++) {
                    const std::string q = p + "act_enc.blk." + std::to_string(i) + ".";
                    m.hj_act_enc_layers[li].push_back(jepa_layer_from_model(m, q));
                    b.vec(q + "ln1.weight", d, true);  b.vec(q + "ln1.bias", d, false);
                    b.vec(q + "ln2.weight", d, true);  b.vec(q + "ln2.bias", d, false);
                    b.lin(q + "attn_qkv", d, 3 * d, true);
                    b.lin(q + "attn_out", d, d, true);
                    const int64_t f = b.lin(q + "ffn_up", d, 0, true);
                    b.lin(q + "ffn_down", f, d, true);
                }
                const int64_t h = b.lin(p + "act_enc.head.0", d, 0, true);
                b.vec(p + "act_enc.head.ln.weight", h, true);
                b.vec(p + "act_enc.head.ln.bias", h, false);
                b.lin(p + "act_enc.head.2", h, lv.action_dim, true);
                b.vec(p + "act_enc.out_norm.weight", lv.action_dim, true);
                b.vec(p + "act_enc.out_norm.bias", lv.action_dim, false);
            } else if (lv.act_enc_kind == "mlp") {
                const int64_t h = b.lin(p + "act_enc.fc1", (int64_t) lv.stride * E, 0, true);
                b.lin(p + "act_enc.fc2", h, lv.action_dim, true);
                if (b.vec(p + "act_enc.out_norm.weight", lv.action_dim, false)) b.vec(p + "act_enc.out_norm.bias", lv.action_dim, false);
            } else {
                b.want(false, "jepa.hjepa.act_enc_kind must be seq | mlp above level 1", k);
            }
        }

        // ---- action embedding (absent = identity)
        if (const int64_t h = b.lin(p + "act_embed.0", lv.action_dim, 0, false)) {
            b.lin(p + "act_embed.2", h, lv.act_embed_dim, true);
        } else {
            b.want(lv.act_embed_dim == lv.action_dim, "no act_embed tensors, yet act_embed_dim differs from action_dim", k);
        }
        b.table(p + "act_queue", lv.action_dim, 1, false);

        // ---- predictor
        const bool bare = lv.pred_kind == "adaln_bare";
        b.want(bare || lv.pred_kind == "adaln", "jepa.hjepa.pred_kind must be adaln | adaln_bare", k);
        const int64_t D = lv.pred_dim, inner = (int64_t) lv.pred_n_head * lv.pred_head_dim;
        b.table(p + "pred.pos_embed", lv.embed_dim, lv.pred_n_frames, true);
        int64_t cond = lv.act_embed_dim;
        if (bare) {   // the predictor's own action embedder
            const int64_t h = b.lin(p + "pred.act_embed.0", lv.act_embed_dim, 0, true);
            cond = b.lin(p + "pred.act_embed.2", h, 0, true);
        }
        if (!b.lin(p + "pred.in_proj", lv.embed_dim, D, false)) {
            b.want(lv.embed_dim == D, "pred.in_proj is missing but the predictor width differs from the state width", k);
        }
        if (!b.lin(p + "pred.cond_proj", cond, D, false)) {
            b.want(cond == D, "pred.cond_proj is missing but the predictor width differs from the conditioning width", k);
        }
        for (int i = 0; i < lv.pred_n_layer && b.ok; i++) {
            const std::string q = p + "pred.blk." + std::to_string(i) + ".";
            m.hj_pred_layers[li].push_back(jepa_layer_from_model(m, q));
            b.lin(q + "adaln", D, 6 * D, true);
            b.vec(q + "ln1.weight", D, !bare);  b.vec(q + "ln1.bias", D, false);
            b.vec(q + "ln2.weight", D, !bare);  b.vec(q + "ln2.bias", D, false);
            b.lin(q + "attn_qkv", D, 3 * inner, true);
            b.lin(q + "attn_out", inner, D, true);
            b.lin(q + "ffn_up", D, lv.pred_ffn_dim, true);
            b.lin(q + "ffn_down", lv.pred_ffn_dim, D, true);
        }
        b.vec(p + "pred.norm.weight", D, true);
        b.vec(p + "pred.norm.bias", D, false);
        int64_t out = D;
        if (const int64_t o = b.lin(p + "pred.out_proj", D, 0, false)) out = o;
        if (const int64_t h = b.lin(p + "pred.proj.0", out, 0, false)) out = b.lin(p + "pred.proj.2", h, 0, true);
        b.want(out == lv.embed_dim, "the predictor's output width differs from the level's state width", k);
    }

    // training normaliser (optional): mean / std of the raw action and proprio columns
    for (const char * col : { "action", "proprio" }) {
        const std::string n = std::string("norm.") + col;
        ggml_tensor * mean = m.get(n + ".mean");
        if (!mean) continue;
        b.vec(n + ".mean", ggml_nelements(mean), true);
        b.vec(n + ".std", ggml_nelements(mean), true);
    }
    return b.ok;
}
