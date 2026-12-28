// What a loaded file has to contain before a graph may be built from it.
//
// The graph builders hand tensors to ggml, which asserts on a missing one, on a shape that does not
// multiply or broadcast and on a dtype it cannot mix: right for an internal invariant, wrong for a
// file the caller did not write. So everything the builders rely on is checked here, once, and a
// file that does not have it is refused with the name of what is wrong. Checks keep going after a
// failure where that is safe, so that one attempt names everything.
#include "core/log.h"
#include "jepa.h"
#include "loader/loader.h"
#include "ggml-cpu.h"

#include <cinttypes>
#include <initializer_list>

namespace {

// Refuse a weight whose dtype this backend has no matrix-multiply kernel for. Every tensor in a jepa
// GGUF is a weight, a bias or a table, so every one of them is float or quantized: that excludes the
// integer types, which the fuzzer found. ggml_backend_dev_supports_op is no help here: its MUL_MAT arm
// looks at src1 (the f32 activation) and says nothing about the weight's own dtype.
bool check_tensor_types(const jepa_model & m) {
    const bool on_cpu = m.device < 0;
    bool ok = true;
    for (const auto & kv : m.tensors) {
        const ggml_type ty = kv.second->type;
        if (ty == GGML_TYPE_F32) continue;                       // always fine, and the common case
        const bool numeric = ty == GGML_TYPE_F16 || ty == GGML_TYPE_BF16 || ggml_is_quantized(ty);
        // ...and on the CPU, ask the backend itself: mul_mat dispatches through
        // type_traits_cpu[type].vec_dot, which is a null pointer for a type with no GEMM kernel and
        // is therefore a call through address 0 rather than an error.
        const bool has_kernel = !on_cpu || ggml_get_type_traits_cpu(ty)->vec_dot != nullptr;
        if (!numeric || !has_kernel) {
            jepa_log("jepa: tensor %s has dtype %s, which is not a weight dtype this engine can "
                     "compute with (f32, f16, bf16 or a quantized type)\n", kv.first.c_str(), ggml_type_name(ty));
            ok = false;
        }
    }
    return ok;
}

// Runs the checks on one model and remembers whether any failed. A tensor that is absent passes the
// shape checks: the builders treat a missing bias, norm or table as "none"; need() is for the others.
class tensor_checks {
public:
    explicit tensor_checks(const jepa_model & m) : m_(m) {}

    bool ok() const { return ok_; }
    void fail() { ok_ = false; }

    // Every one of these names is dereferenced unconditionally by the graph of `what`.
    void need(const char * what, std::initializer_list<const char *> names) {
        for (const char * n : names) {
            if (m_.get(n)) continue;
            jepa_log("jepa: %s needs tensor '%s', which is not in %s\n", what, n, m_.path.c_str());
            fail();
        }
    }

    // A matrix of `ne0` columns, and of `ne1` rows unless that is -1. Higher dimensions have to be 1:
    // ggml would read them as a batch and assert that it broadcasts.
    void matrix(const std::string & name, int64_t ne0, int64_t ne1 = -1) {
        const ggml_tensor * t = m_.get(name);
        if (!t || (t->ne[0] == ne0 && (ne1 < 0 || t->ne[1] == ne1) && ggml_is_matrix(t))) return;
        const std::string rows = ne1 < 0 ? "any" : std::to_string(ne1);
        jepa_log("jepa: tensor %s has shape [%" PRId64 ", %" PRId64 ", %" PRId64 ", %" PRId64 "], expected [%" PRId64 ", %s]\n",
                 name.c_str(), t->ne[0], t->ne[1], t->ne[2], t->ne[3], ne0, rows.c_str());
        fail();
    }

    // An operand that is added to, multiplied by or concatenated with the f32 activations rather than
    // multiplied through mul_mat. Quantization never touches these (docs/gguf-schema.md
    // "Quantization rules"), which is what this enforces.
    void f32(const std::string & name) {
        const ggml_tensor * t = m_.get(name);
        if (!t || t->type == GGML_TYPE_F32) return;
        jepa_log("jepa: tensor %s is %s, but it is added to or concatenated with the f32 activations and "
                 "has to be f32 (only the matmul weights may be quantized)\n", name.c_str(), ggml_type_name(t->type));
        fail();
    }

    // A table of f32 rows, `width` wide.
    void table(const std::string & name, int64_t width) {
        matrix(name, width);
        f32(name);
    }

    // Exactly `n` f32 values, whatever rank the file gave them.
    void vec(const std::string & name, int64_t n) {
        f32(name);
        const ggml_tensor * t = m_.get(name);
        if (!t || ggml_nelements(t) == n) return;
        jepa_log("jepa: tensor %s holds %" PRId64 " values, expected %" PRId64 "\n", name.c_str(), ggml_nelements(t), n);
        fail();
    }

    // The weight and bias of a linear layer; `out` = -1 leaves the output width open.
    void linear(const std::string & name, int64_t in, int64_t out) {
        matrix(name + ".weight", in, out);
        if (out >= 0) vec(name + ".bias", out);
    }
    void norm(const std::string & name, int64_t n) {
        vec(name + ".weight", n);
        vec(name + ".bias", n);
    }

    // The transformer blocks `prefix`0.* .. that `layers` was read from, each one jepa_build_block can
    // run. `inner` is n_head * head_dim, which is D for the encoder and the head and is not for the LeWM
    // predictor (16 heads x 64 over a 192-d model).
    void blocks(const char * prefix, const std::vector<jepa_layer> & layers, int64_t D, int64_t inner, int64_t ffn) {
        for (size_t i = 0; i < layers.size() && ok_; i++) {
            const jepa_layer & L = layers[i];
            const std::string p = prefix + std::to_string(i) + ".";
            if (!L.ln1_w || !L.ln2_w || !L.out_w || !L.up_w || !L.down_w || !(L.qkv_w || (L.q_w && L.k_w && L.v_w))) {
                jepa_log("jepa: block %zu is incomplete (%s*): needs ln1/ln2/attn_out/ffn_up/ffn_down and "
                         "attn_qkv or attn_q+attn_k+attn_v\n", i, p.c_str());
                fail();
                return;
            }
            linear(p + "attn_qkv", D, 3 * inner);
            linear(p + "attn_q", D, inner);
            linear(p + "attn_k", D, inner);
            linear(p + "attn_v", D, inner);
            linear(p + "attn_out", inner, D);
            norm(p + "ln1", D);
            norm(p + "ln2", D);
            linear(p + "ffn_up", D, ffn);
            linear(p + "ffn_down", ffn, D);
            vec(p + "ls1", D);
            vec(p + "ls2", D);
        }
    }

private:
    const jepa_model & m_;
    bool ok_ = true;
};

void check_encoder(const jepa_model & m, tensor_checks & c) {
    const jepa_enc_hparams & e = m.hp.enc;
    const int64_t D = e.embed_dim;
    const int64_t patch_in = (int64_t) e.in_chans * e.patch_size * e.patch_size;
    c.need("the encoder", { "enc.patch_embed.weight" });
    c.linear("enc.patch_embed", patch_in * e.tubelet_size, D);
    // The V-JEPA 2.1 image tokenizer: the same rows minus the tubelet, and its output is added to
    // the modality vector, so its width has to be D as well (jepa_video_shape_for checks only ne[0]).
    c.linear("enc.patch_embed_img", patch_in, D);
    c.vec("enc.cls_token", D);
    c.vec("enc.mod_embed_img", D);
    c.vec("enc.mod_embed_video", D);
    c.table("enc.reg_tokens", D);
    c.table("enc.pos_embed", D);
    c.norm("enc.norm", D);
    // The LeWM projector: D -> hidden -> D
    const int64_t hidden = m.proj0_w ? m.proj0_w->ne[1] : -1;
    c.linear("enc.proj.0", D, hidden);
    c.linear("enc.proj.2", hidden, D);
    c.blocks("enc.blk.", m.enc_layers, D, D, e.ffn_dim);   // head_dim is embed_dim / n_head: inner = D
    for (size_t k = 0; k < e.hier_layers.size(); k++) c.norm("enc.hier_norm." + std::to_string(k), D);

    if (e.cls_token && !m.cls_token) {
        jepa_log("jepa: cls_token=true but enc.cls_token missing\n");
        c.fail();
    }
    if (e.n_registers > 0 && (!m.reg_tokens || m.reg_tokens->ne[1] != e.n_registers)) {
        jepa_log("jepa: jepa.enc.n_registers is %d but enc.reg_tokens is %s\n", e.n_registers,
                 m.reg_tokens ? "a different shape" : "missing");
        c.fail();
    }
    if (m.pos_embed && m.pos_embed->ne[1] > JEPA_LIMIT_N_TOKENS) {
        jepa_log("jepa: enc.pos_embed holds %" PRId64 " rows, over the limit of %d\n", m.pos_embed->ne[1], JEPA_LIMIT_N_TOKENS);
        c.fail();
    }
}

void check_masked_predictor(const jepa_model & m, tensor_checks & c) {
    const jepa_pred_hparams & p = m.hp.pred;
    c.need("the masked predictor", { "pred.mask_tokens", "pred.norm.weight", "pred.proj.weight" });
    const ggml_tensor * embed0 = m.get("pred.embed.0.weight");
    if (!m.get("pred.embed.weight") && !(embed0 && m.get("pred.embed.2.weight"))) {
        jepa_log("jepa: the masked predictor needs pred.embed.weight, or pred.embed.0.weight and "
                 "pred.embed.2.weight for the 2-layer form\n");
        c.fail();
    }
    if (p.modality_embed && !m.get("pred.mod_embed_video")) {
        jepa_log("jepa: jepa.pred.modality_embed is set but pred.mod_embed_video is missing\n");
        c.fail();
    }
    // A predictor that reads several levels can only be fed by jepa_encode_hier, so its level count,
    // the encoder's and the first layer's width must agree.
    if (p.hier_in() > 1 && jepa_model_n_hier(&m) != p.hier_in()) {
        jepa_log("jepa: the masked predictor reads %d encoder levels but this file provides %d\n",
                 p.hier_in(), jepa_model_n_hier(&m));
        c.fail();
    }
    if (embed0) {
        c.linear("pred.embed.0", (int64_t) m.hp.enc.embed_dim * p.hier_in(), embed0->ne[1]);
        c.linear("pred.embed.2", embed0->ne[1], p.embed_dim);
    }
}

void check_lewm_predictor(const jepa_model & m, tensor_checks & c) {
    c.need("the LeWM predictor", { "pred.action_embed.0.weight", "pred.action_embed.2.weight",
                                   "pred.norm.weight", "pred.proj.0.weight", "pred.proj.2.weight" });
    for (size_t i = 0; i < m.pred_layers.size(); i++) {
        if (m.pred_layers[i].adaln_w) continue;
        jepa_log("jepa: the LeWM predictor needs tensor 'pred.blk.%zu.adaln.weight', which is not in %s\n", i, m.path.c_str());
        c.fail();
        return;
    }
    // D -> hidden -> D; the predicted embedding is the next step's input
    const ggml_tensor * proj0 = m.get("pred.proj.0.weight");
    const int64_t hidden = proj0 ? proj0->ne[1] : -1;
    c.linear("pred.proj.0", m.hp.pred.embed_dim, hidden);
    c.linear("pred.proj.2", hidden, m.hp.pred.embed_dim);
}

// Rows a table has to hold for the indices the metadata allows.
void check_rows(const jepa_model & m, tensor_checks & c, const char * key, int64_t n, const char * table) {
    const ggml_tensor * t = m.get(table);
    if (!t || n <= t->ne[1]) return;
    jepa_log("jepa: %s is %" PRId64 " but %s holds %" PRId64 " rows\n", key, n, table, t->ne[1]);
    c.fail();
}

void check_predictor(const jepa_model & m, tensor_checks & c) {
    const jepa_pred_hparams & p = m.hp.pred;
    if (!p.present()) return;
    switch (p.kind) {
        case JEPA_PRED_MASKED: check_masked_predictor(m, c); break;
        case JEPA_PRED_AC:
            c.need("the AC predictor", { "pred.embed.weight", "pred.action_embed.weight", "pred.state_embed.weight",
                                         "pred.norm.weight", "pred.proj.weight" });
            break;
        case JEPA_PRED_LEWM:   check_lewm_predictor(m, c); break;
        default: break;
    }
    const int64_t D = p.embed_dim;
    c.blocks("pred.blk.", m.pred_layers, D, (int64_t) p.n_head * p.head_dim_eff(), p.ffn_dim);
    for (size_t i = 0; i < m.pred_layers.size(); i++) c.linear("pred.blk." + std::to_string(i) + ".adaln", D, 6 * D);
    c.norm("pred.norm", D);
    c.vec("pred.mod_embed_img", D);
    c.vec("pred.mod_embed_video", D);
    c.linear("pred.embed", m.hp.enc.embed_dim, D);
    c.linear("pred.proj", D, p.out_dim);
    c.table("pred.mask_tokens", D);
    c.table("pred.pos_embed", D);
    check_rows(m, c, "jepa.pred.n_mask_tokens", p.n_mask_tokens, "pred.mask_tokens");
    check_rows(m, c, "jepa.pred.n_frames", p.n_frames, "pred.pos_embed");
    // The action MLP (lewm) lands on the predictor width: action_dim -> hidden -> embed_dim. The AC
    // predictor has one linear layer per conditioning stream instead.
    if (const ggml_tensor * a0 = m.get("pred.action_embed.0.weight")) {
        c.linear("pred.action_embed.0", p.action_dim > 0 ? p.action_dim : a0->ne[0], a0->ne[1]);
        c.linear("pred.action_embed.2", a0->ne[1], D);
    }
    if (p.action_dim > 0) c.linear("pred.action_embed", p.action_dim, D);
    if (p.state_dim > 0)  c.linear("pred.state_embed", p.state_dim, D);
}

// The cross-attention pooler runs at the encoder width throughout.
void check_head(const jepa_model & m, tensor_checks & c) {
    if (!m.hp.head.present || m.hp.head.kind != "attentive_pool") return;
    const int64_t D = m.hp.enc.embed_dim;
    c.need("the attentive-pool head",
           { "head.query", "head.xattn.ln_kv.weight", "head.xattn.q.weight", "head.xattn.k.weight",
             "head.xattn.v.weight", "head.xattn.ln2.weight", "head.xattn.ffn_up.weight",
             "head.xattn.ffn_down.weight", "head.cls.weight" });
    c.blocks("head.blk.", m.head_layers, D, D, m.hp.enc.ffn_dim);
    c.vec("head.query", D);
    c.norm("head.xattn.ln_kv", D);
    c.norm("head.xattn.ln2", D);
    c.linear("head.xattn.q", D, D);
    c.linear("head.xattn.k", D, D);
    c.linear("head.xattn.v", D, D);
    const ggml_tensor * up = m.get("head.xattn.ffn_up.weight");
    const ggml_tensor * cls = m.get("head.cls.weight");
    if (up) {
        c.linear("head.xattn.ffn_up", D, up->ne[1]);
        c.linear("head.xattn.ffn_down", up->ne[1], D);
    }
    if (cls) c.linear("head.cls", D, cls->ne[1]);
}

}  // namespace

bool jepa_validate_tensors(const jepa_model & m) {
    tensor_checks c(m);
    if (!check_tensor_types(m)) c.fail();
    check_encoder(m, c);
    check_predictor(m, c);
    check_head(m, c);
    return c.ok();
}
