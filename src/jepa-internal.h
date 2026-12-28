// Internal shared declarations for jepa.cpp. Public API lives in include/jepa.h.
//
// Layout of this header
//   1. hparams structs      : one-to-one with the jepa.* keys of docs/gguf-schema.md
//   2. model struct         : all GGUF tensors on the CPU backend + a name -> tensor map,
//                             per-block tensor bundles for enc.blk.* / pred.blk.* / head.blk.*
//   3. context struct       : backend, graph allocator, thread count
//   4. graph-building helpers: layer norm, linear, activation, attention (flash / naive),
//                             a full pre-LN transformer block, small MLPs — reusable by the
//                             encoder (here), the video encoder and the predictors/heads.
//   5. graph execution     : jepa_graph_begin / jepa_graph_compute
//   6. host-side helpers    : patchify, preprocessing params
//   7. video encoders       : V-JEPA 2 / 2.1 graph (3-D RoPE) + the attentive-pool head
#pragma once
#include "jepa.h"
#include "rope3d.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include "core/handles.h"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

// The build defines this from the CMake project version (CMakeLists.txt); the fallback is for
// a build that does not come through CMake.
#ifndef JEPA_VERSION
#define JEPA_VERSION "0.1.0-dev"
#endif

// Log helper: stderr, plus the calling thread's jepa_error_text() buffer. Safe in a catch handler.
void jepa_log(const char * fmt, ...) noexcept;

// ---------------------------------------------------------------------------------------------
// 0. devices (docs/architecture.md "GPU backend")
// ---------------------------------------------------------------------------------------------
// GPU devices of the ggml backend registry, in registry order (device 0 = the first GPU). Loads
// the registry on first use; the list is empty for a build without a GPU backend.
const std::vector<ggml_backend_dev_t> & jepa_gpu_devices();
// The ggml device for `device` (-1 -> the CPU device). Logs and returns null when out of range.
ggml_backend_dev_t jepa_device_get(int device);
// $JEPA_DEVICE parsed: "cpu" | "cuda:N" | "gpu:N" | "N". -1 when unset or unparseable.
int jepa_device_from_env(void);

// ---------------------------------------------------------------------------------------------
// 1. hparams (docs/gguf-schema.md)
// ---------------------------------------------------------------------------------------------
enum jepa_family_id {
    JEPA_FAMILY_UNKNOWN = 0,
    JEPA_FAMILY_IJEPA,     // 2-D sincos table, no CLS
    JEPA_FAMILY_VJEPA,     // 3-D sincos table
    JEPA_FAMILY_VJEPA2,    // rope3d (tiled)
    JEPA_FAMILY_VJEPA2_1,  // rope3d (interleaved) + image tokenizer + modality vectors
    JEPA_FAMILY_LEVJEPA,   // rope3d (tiled) + CLS (no position) + block-causal mask, tubelet 1
    JEPA_FAMILY_HFVIT,     // DINOv2-style: CLS + learned pos (LeJEPA)
    JEPA_FAMILY_LEWM,      // hfvit encoder + projector MLP + adaLN predictor
    JEPA_FAMILY_HJEPA,     // hfvit encoder + a stack of LeWM-style levels (H-JEPA), src/hjepa.cpp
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

jepa_family_id jepa_family_from_string(const std::string & s);
// Unknown spelling: logs, clears *ok (when given) and returns gelu_erf. Callers in the loader turn
// that into a refused file — never a silent default (docs/architecture.md "Robustness").
jepa_act_id    jepa_act_from_string(const std::string & s, bool * ok = nullptr);
jepa_pos_id    jepa_pos_from_string(const std::string & s);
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
    // jepa.enc.attn_mode: "" / "full" = every token sees every token (all families but levjepa),
    // "block_causal" = the additive mask of jepa_block_causal_mask_f16 (levjepa).
    std::string attn_mode;
    bool block_causal() const { return attn_mode == "block_causal"; }
    // lewm projector
    bool        has_proj = false;
    jepa_act_id proj_act = JEPA_ACT_GELU_ERF;

    int head_dim() const { return n_head > 0 ? embed_dim / n_head : 0; }
    int grid_size() const { return patch_size > 0 ? img_size / patch_size : 0; }
};

struct jepa_pred_hparams {
    bool present = false;
    std::string kind;                 // masked | ac (V-JEPA 2-AC) | lewm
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

// ---------------------------------------------------------------------------------------------
// 2. model
// ---------------------------------------------------------------------------------------------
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

// Parse every general.* / jepa.* key of an opened GGUF into hp. Returns false on a hard error
// (missing mandatory key, unknown family). Implemented in jepa-gguf.cpp.
bool jepa_hparams_from_gguf(const gguf_context * gg, jepa_hparams & hp);
// Fill the per-block tensor bundle for `prefix` (e.g. "enc.blk.3.").
jepa_layer jepa_layer_from_model(const jepa_model & m, const std::string & prefix);
// hjepa: fill hj_pred_layers / hj_act_enc_layers and check every lvl.* tensor the graph builders
// of src/hjepa.cpp touch (presence, shape, dtype). False = refuse the file. Implemented in hjepa.cpp.
bool jepa_hjepa_bind(jepa_model & m);
// Human-readable dtype name for a file_type value (f32 / f16 / q8_0 / ...).
const char * jepa_file_type_name(uint32_t ftype);

// ---------------------------------------------------------------------------------------------
// 3. context
// ---------------------------------------------------------------------------------------------
struct jepa_context {
    jepa_model *        model   = nullptr;
    jepa_context_params params;
    int                 n_threads = 1;
    jepa_backend_ptr    backend;             // compute backend; always the model's device
    ggml_backend_dev_t  dev     = nullptr;   // its device (null = CPU)
    bool                is_gpu  = false;     // shorthand for model->device >= 0
    bool                validate_graph = false;  // check every node against dev supports_op
    bool                prec_f32 = false;    // GGML_PREC_F32 on every mul_mat (GPU default: true)
    jepa_gallocr_ptr    galloc;              // graph allocator, reused across runs
    std::vector<uint8_t> graph_meta;         // memory for the graph ggml_context
    jepa_ggml_context_ptr ctx_g;             // current graph context (rebuilt per run)
    ggml_cgraph *       gf      = nullptr;   // current graph
    size_t              graph_max_nodes = 0;
    double              last_compute_ms = 0; // wall time of the last ggml_backend_graph_compute
    int                 max_batch = 0;       // image items per encoder graph (0 -> JEPA_DEFAULT_MAX_BATCH)
    int                 last_batch = 1;      // items in the graph built last (jepa_context_last_batch)
    size_t              max_graph_bytes = 0; // refuse a batched graph bigger than this (0 -> default)
    std::shared_ptr<void> hjepa_plan;        // src/hjepa-plan.cpp: the f32 weights the planner differentiates through
};

// Image items folded into one encoder graph unless the caller says otherwise. Measured peak-RSS
// growth from B = 1 to B = 32 (docs/performance.md "Batched image encoding"): LeJEPA ViT-S/16
// 52 -> 148 MiB, LeWM ViT-Ti/14 48 -> 107 MiB, I-JEPA ViT-H/14 f16 1230 -> 1597 MiB — i.e.
// ~3-11 MiB of arena per extra item.
#define JEPA_DEFAULT_MAX_BATCH 32
// Hard ceiling on the estimated activation bytes of one encoder graph ($JEPA_MAX_GRAPH_MIB).
#define JEPA_DEFAULT_MAX_GRAPH_BYTES ((size_t) 8 << 30)

// ---------------------------------------------------------------------------------------------
// 4. graph builders (all tensors in ggml order: ne[0] = feature dim)
// ---------------------------------------------------------------------------------------------
// Options shared by the attention / block builders.
struct jepa_attn_opts {
    bool      flash    = true;             // ggml_flash_attn_ext vs mul_mat + soft_max_ext
    ggml_type kv_type  = GGML_TYPE_F16;    // dtype K/V are cast to for flash attention (F16 or F32)
    ggml_tensor * mask = nullptr;          // optional additive mask [n_kv, n_q(_pad)] F16 (flash) / F32 (naive)
    float     scale    = 0.0f;             // 0 -> 1/sqrt(head_dim)
};

// Hook applied to the q and k views ([head_dim, n_head, N], row-contiguous) before attention.
// Used by the video encoder for 3-D RoPE. Must return a tensor of the same shape.
using jepa_qk_hook = std::function<ggml_tensor * (ggml_context * ctx, ggml_tensor * x, bool is_k)>;

struct jepa_block_opts {
    float       ln_eps  = 1e-6f;
    jepa_act_id act     = JEPA_ACT_GELU_ERF;
    int         n_head  = 0;
    int         head_dim = 0;              // 0 -> embed_dim / n_head
    jepa_attn_opts attn;
    jepa_qk_hook   qk_hook;               // optional
};

// Set by jepa_graph_begin from the context it is building for (thread_local: two contexts on two
// devices in two threads keep their own value). When true, jepa_build_linear marks every mul_mat
// GGML_PREC_F32 — a no-op on the CPU backend, and on CUDA the difference between cuBLAS
// accumulating an f16 weight's GEMM in F16 (max rel err 4.6e-03 vs the CPU) and in F32 (2.6e-05,
// 177x better) — docs/architecture.md "Attention and precision".
extern thread_local bool jepa_mul_mat_prec_f32;

// The per-family GPU default for the flag above, applied by jepa_context_new before
// $JEPA_GPU_PREC and jepa_context_set_mul_mat_prec_f32() get their say. Every family's verdict is
// a parity measurement and a timing measurement; the table is in jepa.cpp next to the definition.
bool jepa_gpu_prec_f32_default(jepa_family_id fam);

// y = norm(x, eps) * w + b   (w / b may be nullptr)
ggml_tensor * jepa_build_layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps);
// y = w x + b   with w [in, out] (PyTorch [out, in]); b may be nullptr
ggml_tensor * jepa_build_linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b);
ggml_tensor * jepa_build_act(ggml_context * ctx, ggml_tensor * x, jepa_act_id act);
// 2-layer MLP: w2(act(w1 x + b1)) + b2
ggml_tensor * jepa_build_mlp2(ggml_context * ctx, ggml_tensor * x,
                              ggml_tensor * w1, ggml_tensor * b1, ggml_tensor * w2, ggml_tensor * b2, jepa_act_id act);
// Multi-head attention. q: [head_dim, n_head, N_q, B], k/v: [head_dim, n_head, N_kv, B]
// (row-contiguous views are fine; B = ne[3] is the independent-item batch, 1 for a single sequence).
// Returns [n_head*head_dim, N_q, B] contiguous F32 (== [n_head*head_dim, N_q] when B == 1).
ggml_tensor * jepa_build_attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                   const jepa_attn_opts & opts);
// q/k/v projection of a block: returns the three [head_dim, n_head, N, B] views (fused or separate),
// with B = x->ne[2] the batch of independent items.
void jepa_build_qkv(ggml_context * ctx, ggml_tensor * x, const jepa_layer & L, int n_head, int head_dim,
                    ggml_tensor ** q, ggml_tensor ** k, ggml_tensor ** v);
// Pre-LN transformer block: x += ls1*attn(ln1(x)); x += ls2*ffn(ln2(x)). x: [D, N] or [D, N, B] F32
// (B independent items; every op broadcasts the weights over it and attention keeps the items apart).
ggml_tensor * jepa_build_block(ggml_context * ctx, ggml_tensor * x, const jepa_layer & L, const jepa_block_opts & opts);

// ---------------------------------------------------------------------------------------------
// 5. graph execution
// ---------------------------------------------------------------------------------------------
// Start a new graph: (re)creates ctx->ctx_g (no_alloc) and ctx->gf sized for max_nodes nodes.
void jepa_graph_begin(jepa_context * ctx, size_t max_nodes);
// Walk the built graph and check every node against the compute device's supports_op. Returns
// true when the whole graph runs on the backend; otherwise logs each offending node and returns
// false. NOT optional on a GPU: ggml_backend_cuda_graph_compute dispatches every node without
// consulting supports_op, so an unsupported node produces a wrong answer with no error at all
// (docs/architecture.md "GPU backend" — the pre-refactor RoPE chain scored cosine 0.99996,
// which would have
// passed the f16 parity gate). Runs whenever the backend is not the CPU; $JEPA_VALIDATE_GRAPH=1
// forces it on the CPU too and =0 turns it off.
bool jepa_graph_validate(jepa_context * ctx);
// Allocate the graph's tensors with the context's allocator (call after ggml_build_forward_expand;
// input tensors can be filled with ggml_backend_tensor_set afterwards). Validates first.
bool jepa_graph_alloc(jepa_context * ctx);
// Run the current graph on the CPU backend with ctx->n_threads. Returns 0 on success.
int  jepa_graph_compute(jepa_context * ctx);
// K/V dtype flash attention should use for this context (resolves JEPA_KV_AUTO by file_type).
ggml_type jepa_context_kv_type(const jepa_context * ctx);
// False when this backend has no flash-attention kernel at `head_dim` and the caller must take the
// naive mul_mat + soft_max_ext path instead. Only head_dim 32 (the V-JEPA 2 / 2.1 masked
// predictors) is affected, and only on CUDA: ggml_cuda_get_best_fattn_kernel switches over
// {40,64,72,80,96,112,128,192,256,320,512,576} and returns NONE for anything else, which the graph
// check of jepa_graph_validate would then reject (docs/architecture.md "GPU backend"). Logs once.
bool jepa_gpu_flash_ok(const jepa_context * ctx, int head_dim);
// Refuse a naive-attention graph whose [N, N, n_head] F32 score matrix does not fit on the device.
// Returns true when it fits (always so on the CPU, which pages); logs the sizes when it does not.
bool jepa_gpu_naive_attn_fits(const jepa_context * ctx, int64_t n_rows, int n_head, const char * what);
// Convenience: alloc + set one input + compute + fetch one output.
// Returns 0 on success; out is resized to ggml_nelements(out_t) floats.
int  jepa_graph_run(jepa_context * ctx, ggml_tensor * inp, const float * inp_data, size_t inp_bytes,
                    ggml_tensor * out_t, std::vector<float> & out);

// ---------------------------------------------------------------------------------------------
// 6. host-side helpers
// ---------------------------------------------------------------------------------------------
// Rearrange one normalized CTHW image/clip (C-major) into patch rows [N, C*T_p*P*P]
// (token order t-major, then h, then w; inner order c, t, py, px). Returns N = gt*gh*gw and the grid.
// H and W must be multiples of P and T of tubelet (extra rows/cols are dropped like a conv would).
int64_t jepa_patchify(const float * cthw, int C, int T, int H, int W, int patch, int tubelet,
                      std::vector<float> & rows, int * gt, int * gh, int * gw);

// Build the encoder graph for B images of `n_patches` patch rows already uploaded to `inp`
// ([C*P*P, n_patches, B] F32, B = inp->ne[2]). Returns the [D, n_tokens, B] output tensor (after
// enc.norm) — contiguous, so its rows are the B items' token blocks back to back.
// Only the ijepa / hfvit / lewm image families are handled here; video builders live elsewhere.
ggml_tensor * jepa_build_encoder_image(jepa_context * ctx, ggml_tensor * inp, int gh, int gw);

// ---------------------------------------------------------------------------------------------
// 7. video encoders (V-JEPA 2 / V-JEPA 2.1) and the attentive-pool head
// ---------------------------------------------------------------------------------------------
// How one input shape maps onto the encoder: which patch embedding runs, the tubelet depth and the
// resulting token grid (T-major, then h, then w). Filled by jepa_video_shape_for().
struct jepa_video_shape {
    int  tubelet = 1;
    int  gt = 0, gh = 0, gw = 0;
    bool image_path = false;      // V-JEPA 2.1 patch_embed_img + img modality vector (n_frames == 1)
    int  n_prefix = 0;            // CLS rows prepended to the patch tokens (levjepa: 1)
    int64_t n_tokens = 0;         // PATCH tokens only, i.e. gt*gh*gw -- the RoPE grid
    int64_t patch_dim = 0;        // C * tubelet * patch * patch (row width fed to the patch embed)

    int64_t n_rows() const { return n_tokens + n_prefix; }   // rows of the encoder output
};

// Resolve the shape for `n_frames` x `height` x `width`; returns false if it is not encodable, and
// explains why on stderr when `log` is set (probes such as jepa_token_grid pass false).
bool jepa_video_shape_for(const jepa_model * m, int n_frames, int height, int width, jepa_video_shape & vs, bool log);

// 3-D RoPE parameters of the encoder at this token grid (variant / interpolation from the hparams).
jepa_rope3d_params jepa_encoder_rope_params(const jepa_model * m, int gt, int gh, int gw);

// Build the video encoder graph for one clip: `inp` [patch_dim, n_tokens] F32 patch rows, `cos_t` /
// `sin_t` the RoPE tables as graph inputs [head_dim, 1, n_tokens] F32 (jepa_rope3d_tables).
// Returns the [D, n_tokens] output tensor (after enc.norm == norms_block[-1] for 2.1), or with
// `hier` the [n_hier * D, n_tokens] concatenation of every jepa.enc.hier_layers level, each through
// its own enc.hier_norm.{k}.
ggml_tensor * jepa_build_encoder_video(jepa_context * ctx, ggml_tensor * inp,
                                       ggml_tensor * cos_t, ggml_tensor * sin_t, bool image_path,
                                       ggml_tensor * mask, bool hier = false);

// Host side of jepa.enc.attn_mode == "block_causal" (levjepa): the additive [N, N] F16 attention
// mask for `n_prefix` prefix rows followed by gt*gh*gw patch tokens in T-major order, 0 where the
// key is visible and -INFINITY where it is not. A patch query sees a patch key iff their frame ids
// satisfy frame(q) >= frame(k); the prefix rows see everything and the prefix columns are closed to
// every patch query (the CLS is a read-only sink). Rows are the queries, i.e. element [i*N + j] is
// "query i attends key j" -- the layout ggml_flash_attn_ext and ggml_soft_max_ext both read.
void jepa_block_causal_mask_f16(int gt, int gh, int gw, int n_prefix, std::vector<ggml_fp16_t> & out);

// Attentive pooler + classifier (see scripts/jepa_convert/VJEPA_NOTES.md S2): `inp` [D, N] encoder
// tokens. Returns the logits [n_classes, 1]; *pooled_out receives the pooler output [D, 1]
// (= the classifier input) when non-null.
ggml_tensor * jepa_build_head(jepa_context * ctx, ggml_tensor * inp, ggml_tensor ** pooled_out);
