// Hyperparameters of a model, one-to-one with the jepa.* keys of docs/gguf-schema.md.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

enum jepa_family_id {
    JEPA_FAMILY_UNKNOWN = 0,
    JEPA_FAMILY_IJEPA,     // 2-D sincos table, no CLS
    JEPA_FAMILY_VJEPA,     // 3-D sincos table
    JEPA_FAMILY_VJEPA2,    // rope3d (tiled)
    JEPA_FAMILY_VJEPA2_1,  // rope3d (interleaved) + image tokenizer + modality vectors
    JEPA_FAMILY_LEVJEPA,   // rope3d (tiled) + CLS (no position) + block-causal mask, tubelet 1
    JEPA_FAMILY_HFVIT,     // DINOv2-style: CLS + learned pos (LeJEPA)
    JEPA_FAMILY_LEWM,      // hfvit encoder + projector MLP + adaLN predictor
    JEPA_FAMILY_HJEPA,     // hfvit encoder + a stack of LeWM-style levels (H-JEPA)
};

enum jepa_act_id {
    JEPA_ACT_GELU_ERF = 0,
    JEPA_ACT_GELU_TANH,
    JEPA_ACT_SILU,
    JEPA_ACT_RELU,
};

enum jepa_pos_id {
    JEPA_POS_NONE = 0,
    JEPA_POS_SINCOS2D,
    JEPA_POS_SINCOS3D,
    JEPA_POS_LEARNED,
    JEPA_POS_ROPE3D,
};

enum jepa_pred_kind {
    JEPA_PRED_NONE = 0,
    JEPA_PRED_MASKED,      // V-JEPA 2 / 2.1
    JEPA_PRED_AC,          // V-JEPA 2-AC
    JEPA_PRED_LEWM,
    JEPA_PRED_UNSUPPORTED, // a kind this version does not know: the encoder still runs
};

jepa_family_id jepa_family_from_string(const std::string & s);
// Unknown spelling: logs, clears *ok (when given) and returns gelu_erf. Callers in the loader turn
// that into a refused file — never a silent default (docs/architecture.md "Robustness").
jepa_act_id    jepa_act_from_string(const std::string & s, bool * ok = nullptr);
jepa_pos_id    jepa_pos_from_string(const std::string & s);
jepa_pred_kind jepa_pred_kind_from_string(const std::string & s);   // "" and "none" are no predictor
const char *   jepa_act_name(jepa_act_id a);

// Range limits the loader enforces on the jepa.* integer metadata of an untrusted GGUF. Each is two
// to three orders of magnitude above the largest released checkpoint (V-JEPA 2 ViT-g: D 1408,
// 40 layers, 22 heads, ffn 6144, patch 16, 64 frames), so a real file never meets one; a file that
// does is refused by name, because past these values the size arithmetic below stops being
// meaningful and the allocations stop being survivable. docs/architecture.md "Robustness".
#define JEPA_LIMIT_EMBED_DIM   65536
#define JEPA_LIMIT_N_LAYER      1024
#define JEPA_LIMIT_N_HEAD       1024
#define JEPA_LIMIT_FFN_DIM   1048576
#define JEPA_LIMIT_PATCH_SIZE    1024
#define JEPA_LIMIT_IMG_SIZE     65536
#define JEPA_LIMIT_N_FRAMES     65536
#define JEPA_LIMIT_IN_CHANS      1024
#define JEPA_LIMIT_N_TOKENS   4194304   // pos-table rows, registers, class counts, mask tokens
#define JEPA_LIMIT_HJEPA_LEVELS    64   // the released H-JEPA hierarchies have 1 to 4

struct jepa_enc_hparams {
    int   embed_dim    = 0;
    int   n_layer      = 0;
    int   n_head       = 0;
    int   ffn_dim      = 0;
    int   patch_size   = 16;
    int   tubelet_size = 1;
    int   img_size     = 224;
    int   n_frames     = 1;
    int   in_chans     = 3;
    float ln_eps       = 1e-6f;
    jepa_act_id act    = JEPA_ACT_GELU_ERF;
    jepa_pos_id pos_type = JEPA_POS_NONE;
    std::string pos_type_str;
    // rope3d (V-JEPA 2 / 2.1)
    float rope_theta        = 10000.0f;
    bool  rope_interpolate  = false;
    std::string rope_freq_layout;     // "tiled" | "interleaved" | ""
    int   rope_ref_grid     = 0;
    // tokens
    bool  cls_token   = false;
    int   n_registers = 0;
    bool  qkv_fused   = true;
    bool  modality_embed    = false;
    bool  image_patch_embed = false;
    std::vector<int> hier_layers;
    bool  layer_scale = false;
    // jepa.enc.attn_mode: "full" = every token sees every token (all families but levjepa),
    // "block_causal" = the additive mask of jepa_block_causal_mask_f16 (levjepa).
    std::string attn_mode = "full";
    bool block_causal() const { return attn_mode == "block_causal"; }
    // lewm projector
    bool        has_proj = false;
    jepa_act_id proj_act = JEPA_ACT_GELU_ERF;

    int head_dim() const { return n_head > 0 ? embed_dim / n_head : 0; }
    int grid_size() const { return patch_size > 0 ? img_size / patch_size : 0; }
};

struct jepa_pred_hparams {
    jepa_pred_kind kind = JEPA_PRED_NONE;
    std::string kind_str;             // as the file spells it
    int   embed_dim = 0, n_layer = 0, n_head = 0, ffn_dim = 0;
    int   n_mask_tokens = 0;
    int   out_dim = 0;
    std::string rope_freq_layout;
    bool  rope_interpolate = false;
    int   rope_ref_grid = 0;
    int   grid_size = 0;
    int   n_hier_in = 1;
    bool  modality_embed = false;
    bool  context_proj = false;
    int   action_dim = 0, state_dim = 0;
    // ac: conditioning tokens prepended to every frame's patch tokens (2 = action, state)
    int   n_cond_tokens = 0;
    std::string cond_order;           // "action,state"
    // ac: the world-model loop normalises latents with a non-affine LayerNorm between steps
    bool  normalize_reps = false;
    float norm_reps_eps = 1e-5f;
    bool  frame_causal = false;
    int   n_frames = 0;
    int   head_dim = 0;               // 0 -> embed_dim / n_head
    float ln_eps = 1e-6f;
    float adaln_eps = 1e-6f;
    jepa_act_id act = JEPA_ACT_GELU_ERF;
    bool  qkv_bias = true;
    jepa_act_id action_act = JEPA_ACT_SILU;
    jepa_act_id proj_act = JEPA_ACT_GELU_ERF;

    bool present() const { return kind != JEPA_PRED_NONE; }
    int head_dim_eff() const { return head_dim > 0 ? head_dim : (n_head > 0 ? embed_dim / n_head : 0); }
    // masked: encoder levels concatenated into one context row (1 = the final norm's output alone)
    int hier_in() const { return n_hier_in > 1 ? n_hier_in : 1; }
};

struct jepa_head_hparams {
    bool present = false;
    std::string kind;                 // attentive_pool | linear_cls | none
    int n_classes = 0;
    int n_pool_layers = 0;
    std::vector<std::string> labels;
};

// jepa.pre.* — how the reference processor turned pixels into the model input.
struct jepa_pre_hparams {
    float mean[3] = {0.485f, 0.456f, 0.406f};
    float std [3] = {0.229f, 0.224f, 0.225f};
    int   resize_short = 224;
    int   crop = 224;
    std::string resample = "bilinear";       // bilinear | bicubic
    std::string resize_mode = "shortest_edge"; // shortest_edge | squash
    float rescale = 1.0f / 255.0f;
};

// jepa.hjepa.* — one level of an H-JEPA hierarchy (docs/gguf-schema.md "hjepa"). Level k's tensors
// live under "lvl.{k}." (k is 1-based); the ViT that level 1 reads is the ordinary enc.*.
struct jepa_hjepa_level {
    int embed_dim = 0;            // width of the level's state
    int stride = 1, window = 1;   // level k reads every stride-th state of level k-1 (window is 1)
    int target_length = 0;        // training clip length at this level (history + 1); informational
    int action_dim = 0;           // the level's action: stacked raw actions (1) or a latent macro-action (2+)
    int act_embed_dim = 0;        // width of act_embed(action): the predictor's conditioning
    std::string enc_kind;         // vit | vit_proprio (level 1) ; latent_mlp | identity (levels 2+)
    std::string act_enc_kind;     // none (level 1) ; seq | mlp (levels 2+)
    int act_enc_dim = 0, act_enc_n_layer = 0, act_enc_n_head = 0, act_enc_max_chunk = 0;
    std::string pred_kind;        // adaln (inner LayerNorms + projector MLP) | adaln_bare (neither)
    int pred_dim = 0, pred_n_layer = 0, pred_n_head = 0, pred_head_dim = 0, pred_ffn_dim = 0, pred_n_frames = 0;
};

struct jepa_hjepa_hparams {
    bool present = false;
    float ln_eps = 1e-5f, adaln_eps = 1e-6f;
    std::string proj_kind;        // level-1 pixel projector: mlp | layernorm | identity
    int pixel_dim = 0, proprio_dim = 0;
    int raw_action_dim = 0, frameskip = 0;   // level-1 action = frameskip stacked raw actions (0 = not recorded)
    std::vector<jepa_hjepa_level> levels;    // [0] is level 1
};

struct jepa_hparams {
    std::string arch, name, license, source_url, description;
    uint32_t file_type = 0;          // general.file_type (0 f32, 1 f16, 7 q8_0, ...)
    uint32_t schema_version = 0;
    std::string family_str, modality;
    jepa_family_id family = JEPA_FAMILY_UNKNOWN;
    jepa_enc_hparams  enc;
    jepa_pred_hparams pred;
    jepa_head_hparams head;
    jepa_pre_hparams  pre;
    jepa_hjepa_hparams hjepa;
    // every general.* / jepa.* key rendered as text, in file order (jepa-info)
    std::vector<std::pair<std::string, std::string>> raw_kv;
};

// Human-readable dtype name for a file_type value (f32 / f16 / q8_0 / ...).
const char * jepa_file_type_name(uint32_t ftype);
