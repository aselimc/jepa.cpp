#include "planning/weights.h"
#include "models/hjepa.h"

#include <cstring>
#include <utility>

namespace jepa_plan {

static std::vector<float> tensor_f32(const jepa_model * m, const std::string & name) {
    std::vector<float> out;
    ggml_tensor * t = m->get(name);
    if (!t) return out;
    const int64_t n = ggml_nelements(t);
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    out.resize((size_t) n);
    if (t->type == GGML_TYPE_F32) {
        memcpy(out.data(), raw.data(), (size_t) n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw.data(), out.data(), n);
    } else {
        const ggml_type_traits * tr = ggml_get_type_traits(t->type);
        GGML_ASSERT(tr && tr->to_float);
        tr->to_float(raw.data(), out.data(), n);
    }
    return out;
}

// Linear `name`: weight [in, out] in ggml order, i.e. row-major [out][in]. `row0`/`rows` take a
// slice of the output rows (the value third of a fused qkv).
static lin load_lin(const jepa_model * m, const std::string & name, int64_t row0 = 0, int64_t rows = -1) {
    lin L;
    ggml_tensor * t = m->get(name + ".weight");
    if (!t) return L;
    std::vector<float> w = tensor_f32(m, name + ".weight");
    std::vector<float> b = tensor_f32(m, name + ".bias");
    const int64_t in = t->ne[0], out_all = t->ne[1];
    if (rows < 0) rows = out_all - row0;
    L.in = (int) in; L.out = (int) rows;
    L.w.assign(w.begin() + row0 * in, w.begin() + (row0 + rows) * in);
    if (!b.empty()) L.b.assign(b.begin() + row0, b.begin() + row0 + rows);
    L.wt.resize(L.w.size());
    for (int64_t o = 0; o < rows; o++) {
        for (int64_t i = 0; i < in; i++) L.wt[(size_t) (i * rows + o)] = L.w[(size_t) (o * in + i)];
    }
    return L;
}

static vecp load_vec(const jepa_model * m, const std::string & name) {
    vecp v;
    v.v = tensor_f32(m, name);
    return v;
}

std::shared_ptr<plan_model> build_plan_model(const jepa_model * m) {
    auto pm = std::make_shared<plan_model>();
    const jepa_hjepa_hparams & hj = m->hp.hjepa;
    pm->ln_eps = hj.ln_eps;
    pm->adaln_eps = hj.adaln_eps;
    for (size_t li = 0; li < hj.levels.size(); li++) {
        const std::string p = jepa_hjepa_prefix((int) li + 1);
        level_w L;
        L.hp = hj.levels[li];
        const int64_t inner = (int64_t) L.hp.pred_n_head * L.hp.pred_head_dim;
        std::vector<float> pos = tensor_f32(m, p + "pred.pos_embed");
        L.pos0.assign(pos.begin(), pos.begin() + L.hp.embed_dim);
        L.act0 = load_lin(m, p + "act_embed.0");
        L.act2 = load_lin(m, p + "act_embed.2");
        L.pact0 = load_lin(m, p + "pred.act_embed.0");
        L.pact2 = load_lin(m, p + "pred.act_embed.2");
        L.in_proj = load_lin(m, p + "pred.in_proj");
        L.cond_proj = load_lin(m, p + "pred.cond_proj");
        L.out_proj = load_lin(m, p + "pred.out_proj");
        L.proj0 = load_lin(m, p + "pred.proj.0");
        L.proj2 = load_lin(m, p + "pred.proj.2");
        L.norm_w = load_vec(m, p + "pred.norm.weight");
        L.norm_b = load_vec(m, p + "pred.norm.bias");
        for (int i = 0; i < L.hp.pred_n_layer; i++) {
            const std::string q = p + "pred.blk." + std::to_string(i) + ".";
            block_w B;
            B.adaln = load_lin(m, q + "adaln");
            // a single query attending a single key: softmax is 1, the output is the value row
            B.v = load_lin(m, q + "attn_qkv", 2 * inner, inner);
            B.out = load_lin(m, q + "attn_out");
            B.up = load_lin(m, q + "ffn_up");
            B.down = load_lin(m, q + "ffn_down");
            B.ln1_w = load_vec(m, q + "ln1.weight"); B.ln1_b = load_vec(m, q + "ln1.bias");
            B.ln2_w = load_vec(m, q + "ln2.weight"); B.ln2_b = load_vec(m, q + "ln2.bias");
            L.blocks.push_back(std::move(B));
        }
        L.enc_in_w = load_vec(m, p + "enc.in_norm.weight");   L.enc_in_b = load_vec(m, p + "enc.in_norm.bias");
        L.enc_out_w = load_vec(m, p + "enc.out_norm.weight"); L.enc_out_b = load_vec(m, p + "enc.out_norm.bias");
        L.enc_fc1 = load_lin(m, p + "enc.fc1");
        L.enc_fc2 = load_lin(m, p + "enc.fc2");
        L.ae_step = load_lin(m, p + "act_enc.step");
        L.ae_head0 = load_lin(m, p + "act_enc.head.0");
        L.ae_head2 = load_lin(m, p + "act_enc.head.2");
        L.ae_fc1 = load_lin(m, p + "act_enc.fc1");
        L.ae_fc2 = load_lin(m, p + "act_enc.fc2");
        L.ae_pos = tensor_f32(m, p + "act_enc.pos");
        L.ae_headln_w = load_vec(m, p + "act_enc.head.ln.weight"); L.ae_headln_b = load_vec(m, p + "act_enc.head.ln.bias");
        L.ae_out_w = load_vec(m, p + "act_enc.out_norm.weight");   L.ae_out_b = load_vec(m, p + "act_enc.out_norm.bias");
        for (int i = 0; i < L.hp.act_enc_n_layer; i++) {
            const std::string q = p + "act_enc.blk." + std::to_string(i) + ".";
            seq_block_w B;
            B.qkv = load_lin(m, q + "attn_qkv");
            B.out = load_lin(m, q + "attn_out");
            B.up = load_lin(m, q + "ffn_up");
            B.down = load_lin(m, q + "ffn_down");
            B.ln1_w = load_vec(m, q + "ln1.weight"); B.ln1_b = load_vec(m, q + "ln1.bias");
            B.ln2_w = load_vec(m, q + "ln2.weight"); B.ln2_b = load_vec(m, q + "ln2.bias");
            L.ae_blocks.push_back(std::move(B));
        }
        L.queue = tensor_f32(m, p + "act_queue");
        pm->levels.push_back(std::move(L));
    }
    return pm;
}

}  // namespace jepa_plan
