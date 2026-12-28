#include "core/model.h"
#include "core/device.h"
#include "core/log.h"
#include "jepa.h"

#include <cstdlib>

ggml_tensor * jepa_model::get(const std::string & name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : it->second;
}

ggml_tensor * jepa_model::require(const std::string & name) const {
    ggml_tensor * t = get(name);
    if (!t) {
        jepa_log("jepa: required tensor '%s' missing from %s\n", name.c_str(), path.c_str());
        abort();
    }
    return t;
}

jepa_layer jepa_layer_from_model(const jepa_model & m, const std::string & p) {
    jepa_layer L;
    L.ln1_w  = m.get(p + "ln1.weight");      L.ln1_b  = m.get(p + "ln1.bias");
    L.qkv_w  = m.get(p + "attn_qkv.weight"); L.qkv_b  = m.get(p + "attn_qkv.bias");
    L.q_w    = m.get(p + "attn_q.weight");   L.q_b    = m.get(p + "attn_q.bias");
    L.k_w    = m.get(p + "attn_k.weight");   L.k_b    = m.get(p + "attn_k.bias");
    L.v_w    = m.get(p + "attn_v.weight");   L.v_b    = m.get(p + "attn_v.bias");
    L.out_w  = m.get(p + "attn_out.weight"); L.out_b  = m.get(p + "attn_out.bias");
    L.ln2_w  = m.get(p + "ln2.weight");      L.ln2_b  = m.get(p + "ln2.bias");
    L.up_w   = m.get(p + "ffn_up.weight");   L.up_b   = m.get(p + "ffn_up.bias");
    L.down_w = m.get(p + "ffn_down.weight"); L.down_b = m.get(p + "ffn_down.bias");
    L.ls1    = m.get(p + "ls1");             L.ls2    = m.get(p + "ls2");
    L.adaln_w = m.get(p + "adaln.weight");   L.adaln_b = m.get(p + "adaln.bias");
    return L;
}

void jepa_model_free(jepa_model * m) { delete m; }

// ---------------------------------------------------------------------------------------------
// public introspection
// ---------------------------------------------------------------------------------------------
// A null model has no properties: 0 / false / nullptr, and -1 where 0 would name something.
const char * jepa_model_family(const jepa_model * m)   { return m ? m->hp.family_str.c_str() : nullptr; }
const char * jepa_model_name(const jepa_model * m)     { return m ? m->hp.name.c_str() : nullptr; }
int  jepa_model_embed_dim(const jepa_model * m)        { return m ? m->hp.enc.embed_dim : 0; }
int  jepa_model_patch_size(const jepa_model * m)       { return m ? m->hp.enc.patch_size : 0; }
int  jepa_model_tubelet_size(const jepa_model * m)     { return m ? m->hp.enc.tubelet_size : 0; }
int  jepa_model_img_size(const jepa_model * m)         { return m ? m->hp.enc.img_size : 0; }
int  jepa_model_n_frames(const jepa_model * m)         { return m ? m->hp.enc.n_frames : 0; }
int  jepa_model_n_layer(const jepa_model * m)          { return m ? m->hp.enc.n_layer : 0; }
int  jepa_model_n_head(const jepa_model * m)           { return m ? m->hp.enc.n_head : 0; }
bool jepa_model_has_cls(const jepa_model * m)          { return m && m->hp.enc.cls_token; }
int  jepa_model_n_registers(const jepa_model * m)      { return m ? m->hp.enc.n_registers : 0; }
int  jepa_model_n_prefix_tokens(const jepa_model * m)  { return m ? (m->hp.enc.cls_token ? 1 : 0) + m->hp.enc.n_registers : 0; }
int  jepa_model_n_hier(const jepa_model * m) {
    if (!m) return 0;
    // 0 unless every declared level has its norm: jepa_encode_hier never falls back to an un-normed level
    for (const auto & n : m->hier_norms) if (!n.first || !n.second) return 0;
    return (int) m->hier_norms.size();
}
int  jepa_model_pred_input_dim(const jepa_model * m) {
    if (!m || !m->hp.pred.present || m->hp.pred.kind != "masked") return 0;
    return m->hp.enc.embed_dim * m->hp.pred.hier_in();
}
bool jepa_model_has_predictor(const jepa_model * m)    { return m && m->hp.pred.present; }
bool jepa_model_has_head(const jepa_model * m)         { return m && m->hp.head.present; }
bool jepa_model_has_projector(const jepa_model * m)    { return m && m->proj0_w && m->proj2_w; }
int  jepa_model_n_classes(const jepa_model * m)        { return m ? m->hp.head.n_classes : 0; }
const char * jepa_model_label(const jepa_model * m, int idx) {
    if (!m || idx < 0 || idx >= (int) m->hp.head.labels.size()) return nullptr;
    return m->hp.head.labels[(size_t) idx].c_str();
}
int  jepa_model_file_type(const jepa_model * m)        { return m ? (int) m->hp.file_type : -1; }
const char * jepa_model_file_type_name(const jepa_model * m) { return m ? jepa_file_type_name(m->hp.file_type) : nullptr; }
size_t jepa_model_n_bytes(const jepa_model * m)        { return m ? m->n_bytes_weights : 0; }
int  jepa_model_device(const jepa_model * m)           { return m ? m->device : -1; }
bool jepa_model_is_gpu(const jepa_model * m)           { return m && m->device >= 0; }
const char * jepa_model_device_name(const jepa_model * m) {
    if (!m) return nullptr;
    if (m->dev) return ggml_backend_dev_name(m->dev);
    ggml_backend_dev_t cpu = jepa_device_get(-1);
    return cpu ? ggml_backend_dev_name(cpu) : "CPU";
}
