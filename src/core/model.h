// A loaded model: its hyperparameters and every tensor of the GGUF, resident on one backend.
#pragma once

#include "core/handles.h"
#include "core/hparams.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <map>
#include <string>
#include <utility>
#include <vector>

// Tensors of one transformer block (enc.blk.{i} / pred.blk.{i} / head.blk.{i}). Missing tensors
// are nullptr (e.g. no qkv bias, no layer-scale, separate q/k/v instead of fused).
struct jepa_layer {
    ggml_tensor * ln1_w = nullptr, * ln1_b = nullptr;
    ggml_tensor * qkv_w = nullptr, * qkv_b = nullptr;                 // fused [3D, D]
    ggml_tensor * q_w = nullptr, * q_b = nullptr;                     // or separate
    ggml_tensor * k_w = nullptr, * k_b = nullptr;
    ggml_tensor * v_w = nullptr, * v_b = nullptr;
    ggml_tensor * out_w = nullptr, * out_b = nullptr;
    ggml_tensor * ln2_w = nullptr, * ln2_b = nullptr;
    ggml_tensor * up_w = nullptr, * up_b = nullptr;
    ggml_tensor * down_w = nullptr, * down_b = nullptr;
    ggml_tensor * ls1 = nullptr, * ls2 = nullptr;                     // layer-scale
    ggml_tensor * adaln_w = nullptr, * adaln_b = nullptr;             // lewm predictor
};

struct jepa_model {
    std::string   path;
    jepa_hparams  hp;

    // released in reverse order: the weights, their metadata, then the backend they were allocated on
    jepa_backend_ptr      backend;             // backend the weights live on (CPU or a GPU)
    ggml_backend_dev_t    dev     = nullptr;   // its device (for supports_op / names); null = CPU
    int                   device  = -1;        // -1 = CPU, else the n-th GPU of the ggml registry
    jepa_ggml_context_ptr   ctx_w;             // holds the tensor metadata (no_alloc)
    jepa_backend_buffer_ptr buf_w;             // the weight bytes
    std::map<std::string, ggml_tensor *> tensors;   // every GGUF tensor by name
    size_t n_bytes_weights = 0;

    // encoder
    ggml_tensor * patch_embed_w = nullptr, * patch_embed_b = nullptr;
    ggml_tensor * patch_embed_img_w = nullptr, * patch_embed_img_b = nullptr;  // 2.1
    ggml_tensor * pos_embed = nullptr;         // [D, n_tokens] (ggml order)
    ggml_tensor * cls_token = nullptr;         // [D]
    ggml_tensor * reg_tokens = nullptr;        // [D, n_registers]
    ggml_tensor * mod_embed_img = nullptr, * mod_embed_video = nullptr;
    ggml_tensor * norm_w = nullptr, * norm_b = nullptr;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> hier_norms;  // 2.1 (w, b)
    ggml_tensor * proj0_w = nullptr, * proj0_b = nullptr;   // lewm enc.proj.0
    ggml_tensor * proj2_w = nullptr, * proj2_b = nullptr;   // lewm enc.proj.2
    std::vector<jepa_layer> enc_layers;
    // predictor (generic bundle; the predictor agents interpret it)
    std::vector<jepa_layer> pred_layers;
    // head
    std::vector<jepa_layer> head_layers;
    // hjepa: per level, the predictor blocks (lvl.{k}.pred.blk.*) and the action-encoder blocks
    // (lvl.{k}.act_enc.blk.*); index 0 is level 1
    std::vector<std::vector<jepa_layer>> hj_pred_layers, hj_act_enc_layers;

    ggml_tensor * get(const std::string & name) const;      // nullptr if absent
    ggml_tensor * require(const std::string & name) const;  // logs + aborts if absent
    bool has(const std::string & name) const { return tensors.count(name) != 0; }
};

// Fill the per-block tensor bundle for `prefix` (e.g. "enc.blk.3.").
jepa_layer jepa_layer_from_model(const jepa_model & m, const std::string & prefix);
