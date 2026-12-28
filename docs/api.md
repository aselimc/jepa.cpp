# C API reference

*Generated from [`include/jepa.h`](https://github.com/aselimc/jepa.cpp/blob/main/include/jepa.h) by `scripts/docs/gen_api_md.py` — do not edit by hand.*

The whole public surface is this one header: C linkage, opaque handles (`jepa_model`, `jepa_context`), plain structs, `malloc`-returned buffers freed with `jepa_free`. Typical flow: `jepa_model_load` → `jepa_context_new` → `jepa_preprocess_*` → `jepa_encode` → `jepa_pool_*` / `jepa_head` / `jepa_predict*` / `jepa_lewm_*`.

**Functions (117):** `jepa_ac_action_dim` · `jepa_ac_cem_default_params` · `jepa_ac_context_capacity` · `jepa_ac_context_free` · `jepa_ac_context_n_frames` · `jepa_ac_context_new` · `jepa_ac_context_trim` · `jepa_ac_context_update` · `jepa_ac_energy` · `jepa_ac_max_frames` · `jepa_ac_next_state` · `jepa_ac_normalize` · `jepa_ac_normalize_reps` · `jepa_ac_plan` · `jepa_ac_predict` · `jepa_ac_predict_all` · `jepa_ac_rollout` · `jepa_ac_rollout_cached` · `jepa_ac_rollout_ex` · `jepa_ac_state_dim` · `jepa_ac_tokens_per_frame` · `jepa_context_default_params` · `jepa_context_free` · `jepa_context_last_batch` · `jepa_context_last_compute_ms` · `jepa_context_max_batch` · `jepa_context_mul_mat_prec_f32` · `jepa_context_n_threads` · `jepa_context_new` · `jepa_context_set_max_batch` · `jepa_context_set_mul_mat_prec_f32` · `jepa_device_count` · `jepa_device_description` · `jepa_device_memory` · `jepa_device_name` · `jepa_encode` · `jepa_encode_hier` · `jepa_error_reset` · `jepa_error_text` · `jepa_free` · `jepa_head` · `jepa_head_ex` · `jepa_hjepa_action_dim` · `jepa_hjepa_action_embed` · `jepa_hjepa_action_embed_dim` · `jepa_hjepa_action_encode` · `jepa_hjepa_action_prior` · `jepa_hjepa_embed` · `jepa_hjepa_embed_dim` · `jepa_hjepa_frameskip` · `jepa_hjepa_horizons` · `jepa_hjepa_level_plan_default` · `jepa_hjepa_lift` · `jepa_hjepa_n_frames` · `jepa_hjepa_n_levels` · `jepa_hjepa_norm_stats` · `jepa_hjepa_plan` · `jepa_hjepa_plan_cost` · `jepa_hjepa_predict` · `jepa_hjepa_proprio_dim` · `jepa_hjepa_raw_action_dim` · `jepa_hjepa_rollout` · `jepa_hjepa_solve` · `jepa_hjepa_stride` · `jepa_lewm_action_dim` · `jepa_lewm_n_frames` · `jepa_lewm_predict` · `jepa_lewm_project` · `jepa_lewm_project_rows` · `jepa_lewm_rollout` · `jepa_load_image_rgb` · `jepa_model_default_params` · `jepa_model_device` · `jepa_model_device_name` · `jepa_model_embed_dim` · `jepa_model_family` · `jepa_model_file_type` · `jepa_model_file_type_name` · `jepa_model_free` · `jepa_model_has_cls` · `jepa_model_has_head` · `jepa_model_has_predictor` · `jepa_model_has_projector` · `jepa_model_img_size` · `jepa_model_is_gpu` · `jepa_model_label` · `jepa_model_load` · `jepa_model_load_ex` · `jepa_model_n_bytes` · `jepa_model_n_classes` · `jepa_model_n_frames` · `jepa_model_n_head` · `jepa_model_n_hier` · `jepa_model_n_layer` · `jepa_model_n_prefix_tokens` · `jepa_model_n_registers` · `jepa_model_name` · `jepa_model_patch_size` · `jepa_model_pred_input_dim` · `jepa_model_tubelet_size` · `jepa_pool_cls` · `jepa_pool_mean` · `jepa_predict` · `jepa_predict_ex` · `jepa_predict_mod` · `jepa_preprocess_default_params` · `jepa_preprocess_frames_rgb` · `jepa_preprocess_frames_rgb_ex` · `jepa_preprocess_image_file` · `jepa_preprocess_image_rgb` · `jepa_preprocess_image_rgb_ex` · `jepa_print_system_info` · `jepa_resize_antialias_u8` · `jepa_softmax` · `jepa_token_grid` · `jepa_top_k` · `jepa_version`

## Conventions and types

```c
// jepa.cpp: the C API.
//
//   jepa_model_load -> jepa_context_new -> jepa_preprocess_* -> jepa_encode -> jepa_pool_* / jepa_head /
//   jepa_predict* / jepa_lewm_* / jepa_hjepa_* / jepa_ac_*
//
// Conventions, for every function below unless it says otherwise:
//   - An `int` result is 0 on success and -1 on failure; a pointer result is NULL on failure. The reason
//     goes to stderr and to jepa_error_text(). Running out of memory is a failure like any other: no C++
//     exception leaves the library.
//   - Passing NULL for a handle or a buffer is defined: it is an error, or a no-op in a `void` function. A
//     NULL model has no properties: 0, false or NULL, and -1 for its device and file type.
//   - A jepa_output is filled by the callee and its `data` belongs to the caller: release it with
//     jepa_free(). Buffers written as [rows, columns] are row-major float32.
//   - A model may be shared between threads, a context may not ("Thread safety", at the end).
//
// The interface only grows within a major version (docs/releases.md). docs/architecture.md describes the
// engine behind it, docs/gguf-schema.md the jepa.* metadata named below.

typedef struct jepa_model   jepa_model;    // weights + hparams (immutable after load)
typedef struct jepa_context jepa_context;  // per-thread compute state (graph allocator, scratch)

// Preprocessed input: NCTHW float32, already normalized. For images T == 1.
typedef struct {
    const float * data;   // size = n_batch * n_chans * n_frames * height * width
    int n_batch, n_chans, n_frames, height, width;
} jepa_input;

typedef struct {
    float * data;         // row-major [n_tokens, dim] (encoder) or [n_classes] (head)
    int64_t n_tokens;
    int64_t dim;
} jepa_output;
```

## Library

```c
const char * jepa_version(void);
void         jepa_print_system_info(void);
void         jepa_free(void * p);   // releases anything this library returned as a buffer

// Every diagnostic of the library goes to stderr, and also into a buffer of the calling thread that holds
// the last few kilobytes. To turn a failed call into an error value: jepa_error_reset(), make the call,
// read jepa_error_text(). A verbose model load logs there as well, so reset right before the call.
void         jepa_error_reset(void);
const char * jepa_error_text(void);   // never NULL; "" when nothing was logged since the reset
```

## Devices

```c
// The GPU devices of the ggml backend registry, in registry order: 0 is the first GPU, -1 means the CPU.
// Without a GPU build (-DJEPA_CUDA=ON, docs/architecture.md "GPU backend") the count is 0 and any other
// device is refused with a message.
int          jepa_device_count(void);
const char * jepa_device_name(int device);         // ggml device name, e.g. "CUDA0"
const char * jepa_device_description(int device);  // e.g. "NVIDIA RTX 4500 Ada Generation"
void         jepa_device_memory(int device, size_t * free_bytes, size_t * total_bytes);  // either may be NULL
```

## Model

```c
typedef struct {
    bool verbose;
    int  device;   // -1 = CPU (the default), >= 0 = the n-th GPU device
} jepa_model_params;

// verbose = false; device from $JEPA_DEVICE ("cpu" | "cuda:N" | "gpu:N" | "N"; anything unparseable is
// reported and ignored), -1 when it is not set.
jepa_model_params jepa_model_default_params(void);
// The weights are allocated on `params->device`, and every context of the model computes there.
jepa_model * jepa_model_load_ex(const char * gguf_path, const jepa_model_params * params);
// jepa_model_load_ex on the device $JEPA_DEVICE names.
jepa_model * jepa_model_load(const char * gguf_path, bool verbose);
// After every context of the model has been freed.
void         jepa_model_free(jepa_model * model);

const char * jepa_model_family(const jepa_model * model);   // "ijepa", "vjepa2", ...
const char * jepa_model_name(const jepa_model * model);     // general.name
int          jepa_model_embed_dim(const jepa_model * model);
int          jepa_model_patch_size(const jepa_model * model);
int          jepa_model_tubelet_size(const jepa_model * model);
int          jepa_model_img_size(const jepa_model * model);
int          jepa_model_n_frames(const jepa_model * model);
int          jepa_model_n_layer(const jepa_model * model);
int          jepa_model_n_head(const jepa_model * model);
bool         jepa_model_has_cls(const jepa_model * model);
int          jepa_model_n_registers(const jepa_model * model);
int          jepa_model_n_prefix_tokens(const jepa_model * model);  // CLS + registers
bool         jepa_model_has_predictor(const jepa_model * model);
bool         jepa_model_has_head(const jepa_model * model);
bool         jepa_model_has_projector(const jepa_model * model);    // lewm enc.proj.*
int          jepa_model_n_classes(const jepa_model * model);
const char * jepa_model_label(const jepa_model * model, int idx);
int          jepa_model_file_type(const jepa_model * model);        // general.file_type
const char * jepa_model_file_type_name(const jepa_model * model);   // "f32", "f16", "q8_0", ...
size_t       jepa_model_n_bytes(const jepa_model * model);          // weight bytes resident in memory
int          jepa_model_n_hier(const jepa_model * model);           // levels jepa_encode_hier returns; 0 = not available
int          jepa_model_pred_input_dim(const jepa_model * model);   // row width jepa_predict* expects; 0 = no masked predictor
int          jepa_model_device(const jepa_model * model);           // -1 = CPU
const char * jepa_model_device_name(const jepa_model * model);      // "CPU" | "CUDA0" | ...
bool         jepa_model_is_gpu(const jepa_model * model);
```

## Context

```c
enum { JEPA_KV_AUTO = 0, JEPA_KV_F16 = 1, JEPA_KV_F32 = 2 };

typedef struct {
    int   n_threads;      // threads inside one graph; 0 = hardware concurrency
    bool  use_flash_attn; // default true: ggml_flash_attn_ext; false: mul_mat + soft_max (debug)
    bool  verbose;
    int   flash_kv;       // K/V dtype inside flash attention, JEPA_KV_*: AUTO is F32 for f32 models
                          // and F16 for f16/quantized ones (docs/architecture.md "Attention and precision")
} jepa_context_params;

jepa_context_params jepa_context_default_params(void);
jepa_context * jepa_context_new(jepa_model * model, jepa_context_params params);
void           jepa_context_free(jepa_context * ctx);
int            jepa_context_n_threads(const jepa_context * ctx);
// Wall time (ms) the graphs of the last call on this context took to compute.
double         jepa_context_last_compute_ms(const jepa_context * ctx);

// How many images share one graph. They stay independent and the output does not depend on it (bit for
// bit on a CPU in f32, ~1e-7 cosine on CUDA). A larger input takes several graphs: this caps memory, not
// the batch size. Video families always run one clip per graph.
//   n <= 0 : the default (32, or $JEPA_MAX_BATCH when the context was created)
//   n == 1 : one graph per image
void jepa_context_set_max_batch(jepa_context * ctx, int n);
int  jepa_context_max_batch(const jepa_context * ctx);
// What the last jepa_encode call used: less than the maximum when $JEPA_MAX_GRAPH_MIB shrank it.
int  jepa_context_last_batch(const jepa_context * ctx);

// Accumulate every matrix product in 32 bits on a GPU (GGML_PREC_F32), from the next graph on. The default
// is chosen per family from measurements, and $JEPA_GPU_PREC=f16 / =f32 overrides it for the process
// (docs/performance.md "Accumulation precision on a GPU"). No effect on a CPU or on quantized weights.
void jepa_context_set_mul_mat_prec_f32(jepa_context * ctx, bool on);
bool jepa_context_mul_mat_prec_f32(const jepa_context * ctx);
```

## Preprocessing

```c
// On the host, matching the reference processors. The float results are malloc'd: free them with jepa_free.
enum { JEPA_RESAMPLE_BILINEAR = 0, JEPA_RESAMPLE_BICUBIC = 1 };
enum { JEPA_RESIZE_SHORTEST_EDGE = 0, JEPA_RESIZE_SQUASH = 1 };

// The jepa.pre.* pipeline, editable (jepa_preprocess_default_params reads it from the model).
typedef struct {
    float mean[3];
    float std[3];
    int   resize_short;   // shortest_edge: target short side; squash: the square output size
    int   crop;           // center crop after the resize (shortest_edge mode)
    int   resample;       // JEPA_RESAMPLE_*
    int   resize_mode;    // JEPA_RESIZE_*
    float rescale;        // pixel scale (1/255)
    bool  fused_norm;     // true (HF torchvision processors): (px - mean/rescale) / (std/rescale);
                          // false: (px*rescale - mean) / std   — differs by ~1 float32 ulp only
} jepa_preprocess_params;

jepa_preprocess_params jepa_preprocess_default_params(const jepa_model * model);

// Decodes an image file, resizes/crops/normalizes per the model's jepa.pre.* metadata.
// Returns malloc'd NCTHW floats (N=1, T=1); caller frees with jepa_free. out_h/out_w receive the crop size.
float * jepa_preprocess_image_file(const jepa_model * model, const char * path, int * out_h, int * out_w);
// Same for a raw RGB8 buffer (HWC).
float * jepa_preprocess_image_rgb(const jepa_model * model, const uint8_t * rgb,
                                  int h, int w, int * out_h, int * out_w);
// Frames: array of n_frames RGB8 HWC buffers of identical size → NCTHW (N=1).
float * jepa_preprocess_frames_rgb(const jepa_model * model, const uint8_t * const * frames, int n_frames,
                                   int h, int w, int * out_h, int * out_w);
// Explicit-parameter variants of the above.
float * jepa_preprocess_image_rgb_ex(const jepa_preprocess_params * p, const uint8_t * rgb,
                                     int h, int w, int * out_h, int * out_w);
float * jepa_preprocess_frames_rgb_ex(const jepa_preprocess_params * p, const uint8_t * const * frames, int n_frames,
                                      int h, int w, int * out_h, int * out_w);
// Decode an image file to RGB8 HWC (malloc'd, free with jepa_free). Returns NULL on failure.
uint8_t * jepa_load_image_rgb(const char * path, int * h, int * w);
// torchvision/PIL-style antialiased uint8 resize (separable, int16 fixed-point weights): HWC in → HWC out.
// out must hold out_h*out_w*c bytes.
void jepa_resize_antialias_u8(const uint8_t * src, int h, int w, int c,
                              uint8_t * dst, int out_h, int out_w, int resample);
```

## Encoder

```c
// The token grid of one T x H x W item, t-major, in gt/gh/gw (any may be NULL). Returns the rows
// jepa_encode gives per item, prefix tokens included, or 0 if the shape is not encodable.
int64_t jepa_token_grid(const jepa_model * model, int n_frames, int height, int width, int * gt, int * gh, int * gw);

// Patch features after the final norm: [rows, embed_dim].
//   image families : every (batch, frame) slice is encoded on its own, rows in that order
//   video families : one item is one clip of n_frames frames, a multiple of the tubelet size; tokens are
//                    ordered t, h, w. V-JEPA 2.1 also takes n_frames = 1, which selects its image tokenizer.
//                    A clip is encoded as given. In particular LeVJEPA's model card feeds a still image
//                    as the frame repeated jepa_model_n_frames() times: jepa-embed does that, this does not.
int jepa_encode(jepa_context * ctx, const jepa_input * in, jepa_output * out);

// V-JEPA 2.1 reads features at several depths, each through its own LayerNorm. jepa_encode() returns the
// last level; this returns all of them side by side: [rows, n_hier * embed_dim], columns
// [k*embed_dim, (k+1)*embed_dim) being level k. The masked predictor of ViT-g and ViT-G reads this
// concatenation (jepa_model_pred_input_dim), that of ViT-B and ViT-L the last level alone.
int jepa_encode_hier(jepa_context * ctx, const jepa_input * in, jepa_output * out);

// Pooling, over an `enc` that holds exactly one item: the mean over patch tokens (CLS and registers left
// out), or the CLS row (requires jepa_model_has_cls). [embed_dim]
int jepa_pool_mean(const jepa_model * model, const jepa_output * enc, jepa_output * out);
int jepa_pool_cls(const jepa_model * model, const jepa_output * enc, jepa_output * out);
```

## Attentive-pool head

```c
// Class logits of exactly one item. Requires jepa_model_has_head.
//   pooled : [1, embed_dim] the pooler output, i.e. the classifier's input, or NULL
//   logits : [1, n_classes], or NULL
int jepa_head_ex(jepa_context * ctx, const jepa_output * enc, jepa_output * pooled, jepa_output * logits);
// jepa_head_ex without `pooled`.
int jepa_head(jepa_context * ctx, const jepa_output * enc, jepa_output * out);
// probs[i] = softmax(logits)[i] over n classes; probs may not alias logits.
void jepa_softmax(const float * logits, int n, float * probs);
// Indices of the k largest logits, descending (ties by smaller index). Returns the number written.
int  jepa_top_k(const float * logits, int n, int k, int32_t * idx);
```

## Masked predictor

```c
// V-JEPA 2 / 2.1 (jepa.pred.kind == "masked"): the encoder features at some tokens of a clip, predicted
// from those at others. Token ids index the rows of `enc` and the position grid.

// Which modality vector a V-JEPA 2.1 predictor adds to its tokens; V-JEPA 2 has none and ignores it.
//   VIDEO : pred.mod_embed_video
//   IMAGE : pred.mod_embed_img, for a clip encoded with n_frames = 1
//   AUTO  : IMAGE when the ids span a single temporal slice and the file has that vector, else VIDEO. A
//           2-frame clip also spans one slice, so pass VIDEO for it: the wrong vector is not an error,
//           it costs about 0.14 of cosine similarity (docs/parity.md).
enum { JEPA_MODALITY_AUTO = 0, JEPA_MODALITY_VIDEO = 1, JEPA_MODALITY_IMAGE = 2 };

//   enc          : the encoder output of the whole clip, [n_tokens, jepa_model_pred_input_dim]
//   context_idx  : token ids of the context; NULL means 0..n_context-1
//   target_idx   : token ids to predict (positions only, no encoder rows); NULL means 0..n_target-1
//   mask_index   : which mask token stands for the targets. 1 is the reference's default; in the released
//                  checkpoints only token 0 is non-zero
//   out          : [n_target, jepa.pred.out_dim] (embed_dim for V-JEPA 2)
int jepa_predict_mod(jepa_context * ctx, const jepa_output * enc,
                     const int32_t * context_idx, int n_context,
                     const int32_t * target_idx,  int n_target,
                     int mask_index, int modality, jepa_output * out);
// jepa_predict_mod with JEPA_MODALITY_VIDEO.
int jepa_predict_ex(jepa_context * ctx, const jepa_output * enc,
                    const int32_t * context_idx, int n_context,
                    const int32_t * target_idx,  int n_target,
                    int mask_index, jepa_output * out);
// jepa_predict_ex with mask_index = 1.
int jepa_predict(jepa_context * ctx, const jepa_output * enc,
                 const int32_t * context_idx, int n_context,
                 const int32_t * target_idx,  int n_target, jepa_output * out);
```

## LeWM world model

```c
// jepa.pred.kind == "lewm". The state is the projected CLS row: enc.proj.2(act(enc.proj.0(CLS))).
int jepa_lewm_project(jepa_context * ctx, const jepa_output * enc, jepa_output * out);   // [embed_dim]
// The same for n CLS rows: [n_rows, embed_dim] -> [n_rows, embed_dim].
int jepa_lewm_project_rows(jepa_context * ctx, const float * cls_rows, int n_rows, jepa_output * out);

int jepa_lewm_n_frames(const jepa_model * model);    // predictor context window (3)
int jepa_lewm_action_dim(const jepa_model * model);  // 10

// One predictor call over `n_frames` (<= jepa_lewm_n_frames) consecutive frames.
//   embs    : [n_frames, embed_dim] projected embeddings (jepa_lewm_project)
//   actions : [n_frames, action_dim] — one action per frame (for n_frames == 1 simply the action)
//   out     : [n_frames, embed_dim]; the attention is causal over frames, so row t is the predicted
//             next embedding given frames 0..t and the LAST row is the next-frame prediction.
int jepa_lewm_predict(jepa_context * ctx, const float * embs, const float * actions,
                      int n_frames, jepa_output * out);

// Autoregressive rollout: predictions are fed back as frames, the window is clipped to n_frames.
//   embs    : [n_seed, embed_dim] seed embeddings (n_seed >= 1)
//   actions : [n_steps, action_dim]; action k drives step k. Frame j of the growing sequence uses
//             actions[j - (n_seed-1)] (clamped), so with n_seed == 1 frame j uses actions[j].
//   out     : [n_steps, embed_dim], caller-allocated.
int jepa_lewm_rollout(jepa_context * ctx, const float * embs, int n_seed,
                      const float * actions, int n_steps, float * out);
```

## H-JEPA hierarchical world model

```c
// jepa.family == "hjepa", arXiv 2610.06805: a stack of LeWM-style world models. Level 1 predicts one environment step
// ahead in the space of the image encoder; level k >= 2 re-encodes every stride-th state of level
// k-1 and predicts one of ITS steps ahead, conditioned on a latent macro-action that summarises the
// `stride` actions of the level below. Levels are 1-based; a 1-level file is the flat LeWM baseline.
//
//   jepa_encode -> CLS rows -> jepa_hjepa_embed -> level-1 states -> jepa_hjepa_lift -> level-2 states -> ...
//   level-1 actions -> jepa_hjepa_action_embed -> jepa_hjepa_action_encode(level 2) -> level-2 actions -> ...
//
// Every model input is in the units the model was trained on: frames preprocessed as jepa.pre.*
// says, actions and proprioception z-scored with the training statistics (jepa_hjepa_norm_stats).
// A level-1 action is jepa_hjepa_frameskip() consecutive raw actions stacked into one vector.
int jepa_hjepa_n_levels(const jepa_model * model);                  // 0 for any other family
int jepa_hjepa_embed_dim(const jepa_model * model, int level);      // width of the level's state
int jepa_hjepa_action_dim(const jepa_model * model, int level);     // width of the level's action
int jepa_hjepa_action_embed_dim(const jepa_model * model, int level);  // width of jepa_hjepa_action_embed's rows
int jepa_hjepa_stride(const jepa_model * model, int level);         // steps of level-1 below per step here (1 at level 1)
int jepa_hjepa_n_frames(const jepa_model * model, int level);       // the predictor's context window
int jepa_hjepa_proprio_dim(const jepa_model * model);               // 0: the state is pixels only
int jepa_hjepa_raw_action_dim(const jepa_model * model);            // one environment action (0: not recorded)
int jepa_hjepa_frameskip(const jepa_model * model);                 // raw actions per level-1 action (0: not recorded)
// Training mean / std of `column` ("action": per raw action dim, "proprio"). Returns the number of
// values, 0 when the file has none; nothing is written when capacity is smaller than that.
int jepa_hjepa_norm_stats(const jepa_model * model, const char * column, float * mean, float * std, int capacity);
// Latent actions of `level` recorded during training, [n, action_dim]: the distribution the
// reference planner initialises its candidates from. Returns n (0: none); writes only if capacity >= n rows.
int jepa_hjepa_action_prior(const jepa_model * model, int level, float * out, int capacity);

// Level-1 states from encoder CLS rows.
//   cls_rows : [n_rows, enc embed_dim] — row 0 of each frame's jepa_encode output
//   proprio  : [n_rows, proprio_dim] z-scored, or NULL when jepa_hjepa_proprio_dim() == 0
//   out      : [n_rows, embed_dim(1)]
int jepa_hjepa_embed(jepa_context * ctx, const float * cls_rows, const float * proprio, int n_rows, jepa_output * out);
// States of `level` (>= 2) from consecutive states of level - 1: rows 0, stride, 2*stride, ... re-encoded.
//   below : [n_rows, embed_dim(level-1)]      out : [(n_rows-1)/stride + 1, embed_dim(level)]
int jepa_hjepa_lift(jepa_context * ctx, int level, const float * below, int n_rows, jepa_output * out);
// The level's action embedding (what its predictor is conditioned on, and what level + 1 pools).
//   actions : [n_rows, action_dim(level)]     out : [n_rows, action_embed_dim(level)]
int jepa_hjepa_action_embed(jepa_context * ctx, int level, const float * actions, int n_rows, jepa_output * out);
// Actions of `level` (>= 2) from consecutive action embeddings of level - 1, `stride` at a time:
// action T summarises rows T*stride .. T*stride + stride - 1. A short last chunk is encoded as is.
//   below_act_emb : [n_rows, action_embed_dim(level-1)]     out : [ceil(n_rows / stride), action_dim(level)]
int jepa_hjepa_action_encode(jepa_context * ctx, int level, const float * below_act_emb, int n_rows, jepa_output * out);
// One predictor call over `n_frames` (<= jepa_hjepa_n_frames) consecutive steps of `level`.
//   states  : [n_frames, embed_dim(level)]    actions : [n_frames, action_dim(level)], one per step
//   out     : [n_frames, embed_dim(level)]; causal over steps, so row t is the predicted state t+1
//             given steps 0..t and the LAST row is the next-step prediction.
int jepa_hjepa_predict(jepa_context * ctx, int level, const float * states, const float * actions,
                       int n_frames, jepa_output * out);
// Autoregressive rollout in the level's latent space (the reference's JEPA.rollout).
//   states  : [n_seed, embed_dim(level)] known states
//   actions : [n_seed + n_steps - 1, action_dim(level)]; row j conditions step j of the growing sequence
//   history : context window, 1..jepa_hjepa_n_frames (the reference planner uses 1)
//   out     : [n_steps, embed_dim(level)], caller-allocated: the predicted states
int jepa_hjepa_rollout(jepa_context * ctx, int level, const float * states, int n_seed,
                       const float * actions, int n_steps, int history, float * out);
```

## H-JEPA planner

```c
// The paper's top-down gradient planner.
// Each level optimises a sequence of its own actions by gradient descent through its own world
// model (AdamW on `n_samples` candidates in parallel, the reference's GradientSolver), and the levels
// run top-down: the first state(s) a level predicts become the goal of the level below
// (HierarchicalSolver). Level 1's actions are what the caller executes.
//
// The rollout inside the planner uses a context window of one state, as the reference does. The
// gradient is computed on the host with the context's threads, whatever device the model is on;
// the result does not depend on the thread count.
#define JEPA_HJEPA_MAX_PLAN_LEVELS 8

// One level's solver and cost settings (the levelN blocks of the reference's eval configs).
typedef struct jepa_hjepa_level_plan {
    int   horizon;                 // planning horizon of THIS call, in the level's own steps. A level
                                   // above 1 whose horizon is 1 is skipped. jepa_hjepa_horizons()
                                   // turns a configured horizon into the per-call value.
    int   pre_decay_horizon;       // jepa_hjepa_horizons only: horizon held until the level above is
                                   // down to 1 (0 = the stride of the level above)
    int   n_samples;               // candidates optimised in parallel
    int   n_steps;                 // gradient iterations at most
    float lr, weight_decay;        // AdamW (betas 0.9 / 0.999, eps 1e-8)
    float var_scale;               // std of the initial perturbation, in units of the action prior's std
    float action_noise;            // std of the noise added to every candidate after each step (0 = none)
    float action_clip_sigma;       // > 0: clip to prior mean +- sigma * std after each step;
                                   // 0: clip to the 2 % .. 98 % range of the latent actions recorded in
                                   //    training, when the level has them (jepa_hjepa_action_prior)
    int   min_its;                 // iterations before early stopping may trigger
    int   early_stop_patience;     // consecutive iterations without improvement that stop the solve (0 = never)
    float early_stop_rel_delta;    // relative improvement of the best cost that counts as one
    int   cost_last_n;             // how many of the last predicted states are scored
    float intermediate_cost_weight;// weight of all scored states but the last (1 = equal)
    float action_cost_weight;      // weight of the cost between this level's actions, pooled by the level
                                   // above, and the macro-actions the level above chose (0 = off)
    int   num_subgoals;            // of this level's predicted states, how many the level below must reach
    int   horizon_one_goal_upper;  // when this level is skipped at horizon 1: 1 = the level below is scored
                                   // against the real goal in THIS level's space, 0 = in its own space
} jepa_hjepa_level_plan;
// The reference's defaults: 100 samples, 90 steps, lr 0.1, weight decay 0.01, early stopping after
// 30 iterations with patience 5 at 1 %, cost on the last state, one subgoal.
jepa_hjepa_level_plan jepa_hjepa_level_plan_default(void);

// Standard-normal draws. The planner calls it for the initial perturbation of the candidates
// (n_samples - 1 of them, sample-major) and, with action_noise > 0, once per iteration.
typedef void (*jepa_randn_fn)(void * user, float * out, size_t n);

// What one level is asked to reach.
typedef struct jepa_hjepa_goal {
    const float * states;          // [n_states, embed_dim(level)]: 1, or one per scored prediction
    int           n_states;
    int           level;           // level the states live at: the planned level, or one above it
                                   // (0 = the planned level). Predictions are encoded up to it first.
    int           dense;           // 0: each level above reads every stride-th state, as in training;
                                   // 1: stride 1 all the way up, so every predicted step is scored
    const float * actions;         // [n_states, action_dim(level)] macro-actions to imitate, or NULL
} jepa_hjepa_goal;

// Cost of `n_samples` candidate action sequences at `level`, and its gradient.
//   state   : [embed_dim(level)] the current state
//   plan    : only cost_last_n, intermediate_cost_weight and action_cost_weight are read (NULL = defaults)
//   actions : [n_samples, horizon, action_dim(level)]
//   costs   : [n_samples];  grad : same shape as actions, or NULL
int jepa_hjepa_plan_cost(jepa_context * ctx, int level, const float * state, const jepa_hjepa_goal * goal,
                         const jepa_hjepa_level_plan * plan, const float * actions, int n_samples,
                         int horizon, float * costs, float * grad);

// One level's solve: plan->horizon actions that take `state` to `goal`.
//   randn   : NULL = an internal generator with a fixed seed (the solve is deterministic)
//   actions : [horizon, action_dim(level)] the lowest-cost candidate
//   states  : [horizon + 1, embed_dim(level)] or NULL: `state`, then the states it predicts
//   cost / iters : its cost and the iterations run, or NULL
int jepa_hjepa_solve(jepa_context * ctx, int level, const float * state, const jepa_hjepa_goal * goal,
                     const jepa_hjepa_level_plan * plan, jepa_randn_fn randn, void * randn_user,
                     float * actions, float * states, float * cost, int * iters);

// The per-call horizons of a receding-horizon episode. `levels[k].horizon` holds the CONFIGURED
// horizon; `horizons[k]` receives the one to plan with after `steps_taken` environment steps: the
// top level counts down to 1 over the episode, each level below holds its pre-decay horizon until
// the level above reaches 1 and then counts down itself.
//   replanning_interval : environment steps between two planner calls (receding horizon x action block)
//   eval_budget         : environment steps in the episode
int jepa_hjepa_horizons(const jepa_model * model, const jepa_hjepa_level_plan * levels, int n_levels,
                        int replanning_interval, int eval_budget, int steps_taken, int * horizons);

typedef struct jepa_hjepa_plan_info {
    int   planned[JEPA_HJEPA_MAX_PLAN_LEVELS];     // 1 if the level ran a solve, 0 if it was skipped
    int   goal_level[JEPA_HJEPA_MAX_PLAN_LEVELS];  // level whose latent space its cost was measured in
    int   iters[JEPA_HJEPA_MAX_PLAN_LEVELS];
    float cost[JEPA_HJEPA_MAX_PLAN_LEVELS];
} jepa_hjepa_plan_info;

// The whole hierarchy, top-down, for one planner call.
//   states / goals : per level, [embed_dim(level)]: the current observation and the goal, encoded at
//                    every level (jepa_hjepa_embed, then jepa_hjepa_lift on that one row)
//   levels         : one plan per level, `horizon` already resolved for this call
//   actions        : [levels[0].horizon, action_dim(1)] the level-1 plan, in the model's (z-scored,
//                    frameskip-stacked) action units
//   info           : per-level outcome, or NULL
int jepa_hjepa_plan(jepa_context * ctx, const float * const * states, const float * const * goals,
                    const jepa_hjepa_level_plan * levels, int n_levels, jepa_randn_fn randn,
                    void * randn_user, float * actions, jepa_hjepa_plan_info * info);
```

## V-JEPA 2-AC world model

```c
// jepa.pred.kind == "ac", action-conditioned. The predictor of facebookresearch/vjepa2's
// `vjepa2_ac_vit_giant`: it takes the encoder latents of T context frames plus a 7-d end-effector
// action and a 7-d state (pose) per frame, and predicts the encoder latents of the NEXT frame.
// Attention is block-causal over frames, so one call with T frames also yields the prediction after
// every shorter prefix.
//
// Layout, everywhere below: latents are row-major [n_frames * tokens_per_frame, enc_dim] per item
// with the frames in order and, inside a frame, the encoder's token order (h-major then w);
// actions and states are [n_frames, action_dim] / [n_frames, state_dim]. `n_batch` items are
// concatenated in that order. Row block t of a context carries the action that drives the step
// from frame t to frame t+1 and the state (pose) AT frame t.
int  jepa_ac_tokens_per_frame(const jepa_model * model);  // grid_size^2 (256 for the released ViT-g)
int  jepa_ac_action_dim(const jepa_model * model);        // 7
int  jepa_ac_state_dim(const jepa_model * model);         // 7
int  jepa_ac_max_frames(const jepa_model * model);        // jepa.pred.n_frames: the frame-slot cap
// True when the released world-model loop normalises latents between steps (jepa.pred.normalize_reps).
bool jepa_ac_normalize_reps(const jepa_model * model);

// Non-affine LayerNorm over each row, in place -- Meta's `F.layer_norm(h, (D,))`
// (notebooks/utils/world_model_wrapper.py). Apply it to the encoder latents BEFORE the first
// jepa_ac_predict and to any predicted frame you feed back by hand; jepa_ac_rollout does it for you
// when jepa_ac_normalize_reps() is true. eps comes from jepa.pred.norm_reps_eps (1e-5).
void jepa_ac_normalize(const jepa_model * model, float * rows, int64_t n_rows, int64_t dim);

// One predictor call over `n_frames` context frames for `n_batch` independent items (the K action
// candidates of a planning step live on the graph's batch axis; on the CPU at f32 a batched call is
// bit-identical to n_batch sequential ones -- tests/test-predictor.cpp gates that).
//   context : [n_batch * n_frames * tokens_per_frame, enc_dim]
//   actions : [n_batch * n_frames, action_dim]
//   states  : [n_batch * n_frames, state_dim]
//   out     : [n_batch * tokens_per_frame, enc_dim] -- the next frame of each item.
//             Caller frees out->data.
int jepa_ac_predict(jepa_context * ctx, const float * context, int n_frames, int n_batch,
                    const float * actions, const float * states, jepa_output * out);
// Same call, returning every frame's prediction: [n_batch * n_frames * tokens_per_frame, enc_dim].
// Row block t is the prediction of frame t+1 given frames 0..t -- this is what Meta's
// `predictor(x, actions, states)` returns, and what the parity fixtures hold.
int jepa_ac_predict_all(jepa_context * ctx, const float * context, int n_frames, int n_batch,
                        const float * actions, const float * states, jepa_output * out);

// Meta's pose update (notebooks/utils/mpc_utils.py::compute_new_pose): translation added, rotation
// composed as extrinsic-xyz Euler angles, gripper added and clipped to [0, 1]. `state`, `action`
// and `out` are state_dim/action_dim long; `out` may not alias `state`.
void jepa_ac_next_state(const jepa_model * model, const float * state, const float * action, float * out);

// The planning energy the reference scores candidates with (notebooks/utils/mpc_utils.py::l1 and
// the energy-landscape notebook's loss_fn): mean |pred - goal| over ALL rows and dims of one item.
//   pred : [n_batch * n_rows, dim] (e.g. the last frame of each candidate's rollout)
//   goal : [n_rows, dim] -- the goal latents, shared by every item
//   out  : [n_batch] energies; lower is closer to the goal
void jepa_ac_energy(const float * pred, const float * goal, int n_batch, int64_t n_rows, int64_t dim,
                    float * out);

// Autoregressive rollout of `n_cand` candidate action sequences over `horizon` steps, all batched
// on the batch axis of ONE graph per step. The encoded context is shared by every candidate.
//   context     : [n_seed * tokens_per_frame, enc_dim] -- already normalised if
//                 jepa_ac_normalize_reps(); one encode, reused by every candidate; jepa_ac_context
//                 keeps it on the device
//   seed_states : [n_seed, state_dim]
//   actions     : [n_cand * horizon, action_dim] -- candidate c, step h at row c*horizon + h
//   states      : [n_cand * horizon, state_dim] poses of the frames the steps produce, or NULL to
//                 have jepa_ac_next_state() generate them from `actions` (what the reference does)
//   out         : [n_cand * horizon * tokens_per_frame, enc_dim], caller-allocated: candidate c's
//                 step h at row (c*horizon + h) * tokens_per_frame
int jepa_ac_rollout(jepa_context * ctx, const float * context, int n_seed, const float * seed_states,
                    const float * actions, const float * states, int n_cand, int horizon, float * out);

// The same rollout with the observed frames' own history. With n_seed > 1 the frames before the last
// are past observations, and the actions BETWEEN them are known — `seed_actions` is [n_seed-1,
// action_dim], the action that took the arm from observed frame j to frame j+1. The LAST observed
// frame is where planning starts, so it always carries the candidate's actions[c][0].
// jepa_ac_rollout() is this with seed_actions = NULL, which makes every earlier observed frame reuse
// actions[c][0] — a placeholder that is only right for n_seed == 1, where there are no earlier
// frames. Prefer this entry point whenever n_seed > 1 (tests/test-predictor.cpp gates it against a
// two-observed-frame reference produced by Meta's own predictor).
int jepa_ac_rollout_ex(jepa_context * ctx, const float * context, int n_seed,
                       const float * seed_actions, const float * seed_states,
                       const float * actions, const float * states,
                       int n_cand, int horizon, float * out);
```

## V-JEPA 2-AC cached planning context

```c
// A planner encodes once and scores thousands of candidates against that encode, over many CEM
// iterations and many receding-horizon steps. This handle keeps the observed frames' latents ON THE
// DEVICE: the graph references them directly, so they are neither replicated across the K candidates
// on the host nor re-uploaded per step, and `pred.embed` runs on them once per graph instead of K
// times. Results are identical to the explicit-context path (tests/test-predictor.cpp gates
// bit-exactness on the CPU); the difference is only where the bytes come from.
typedef struct jepa_ac_context jepa_ac_context;

// latents : [n_frames * tokens_per_frame, enc_dim], already normalised if jepa_ac_normalize_reps()
// actions : [n_frames - 1, action_dim] history between the frames (NULL = zeros)
// states  : [n_frames, state_dim] the pose AT each frame
// Capacity is jepa.pred.n_frames (the predictor's frame slots); the device allocation is made once.
jepa_ac_context * jepa_ac_context_new(jepa_context * ctx, const float * latents, int n_frames,
                                      const float * actions, const float * states);
void jepa_ac_context_free(jepa_ac_context * handle);
int  jepa_ac_context_n_frames(const jepa_ac_context * handle);
int  jepa_ac_context_capacity(const jepa_ac_context * handle);
// Append one newly observed frame — the receding-horizon step. `action` is the action that took the
// arm from the current last frame to this one; `state` is the pose at the new frame.
int  jepa_ac_context_update(jepa_ac_context * handle, const float * latents, const float * action,
                            const float * state);
// Keep only the last `n_keep` frames (a planner's sliding window).
int  jepa_ac_context_trim(jepa_ac_context * handle, int n_keep);
// jepa_ac_rollout_ex over the handle's frames; `actions` / `states` / `out` as above.
int  jepa_ac_rollout_cached(jepa_context * ctx, jepa_ac_context * handle,
                            const float * actions, const float * states,
                            int n_cand, int horizon, float * out);
```

## V-JEPA 2-AC planner (CEM)

```c
// The loop V-JEPA 2-AC plans with (notebooks/utils/mpc_utils.py::cem): sample `samples` action
// trajectories from a diagonal Gaussian, roll them all out in one batched graph per horizon step,
// score the final frame against the goal with jepa_ac_energy, keep the `topk` elites and move the
// mean and standard deviation towards them with momentum.
//
// Only FOUR of the seven action dimensions are sampled — translation (0..2) and the gripper (6);
// the three rotation dimensions are hard zeros. That is the reference's action space, not a
// simplification, and the clamps and momenta below all live in it.
typedef struct {
    int   samples;                 // candidates per iteration (K, on the graph's batch axis)
    int   topk;                    // elites kept per iteration
    int   cem_steps;               // iterations
    int   horizon;                 // H, the planned action-sequence length
    float maxnorm;                 // |dx|,|dy|,|dz| clamp and the initial translation std (0.05)
    float gripper_clamp;           // |dgripper| clamp (0.75)
    float momentum_mean, momentum_std;                  // translation
    float momentum_mean_gripper, momentum_std_gripper;  // gripper
    float round_gripper;           // zero a final |gripper| below this (0.25)
    uint32_t seed;                 // RNG seed, used only when `noise` is NULL
} jepa_ac_cem_params;

// Every field this struct HAS, at the reference's default (mpc_utils.py's own signature defaults).
// Two of cem()'s parameters have no field here because the released planner never varies them:
// `axis={}` (pin a sampled dimension to a constant) and `close_gripper=None` (force the gripper shut
// from step h onwards). Both are reference defaults, not omissions from the algorithm; a caller that
// needs them can pin the corresponding lanes in `noise` or post-process the plan.
jepa_ac_cem_params jepa_ac_cem_default_params(void);

// Plan against `goal` ([tokens_per_frame, enc_dim], normalised like the handle's latents).
//   noise       : [cem_steps, horizon, samples, 4] standard-normal draws consumed in the reference's
//                 order (iteration, horizon step, then the rows of one randn(samples, 4)), or NULL
//                 to generate them from `seed`. Pass the draws to reproduce a PyTorch run: the
//                 built-in generator is xorshift+Box-Muller, not torch's.
//   out_actions : [horizon, action_dim] — the plan, rotation zeroed and small gripper commands
//                 rounded away, exactly what cem() returns.
//   out_energy  : [cem_steps] best energy per iteration, or NULL.
int jepa_ac_plan(jepa_context * ctx, jepa_ac_context * handle, const float * goal,
                 const jepa_ac_cem_params * params, const float * noise,
                 float * out_actions, float * out_energy);
```

## Thread safety

```c
//   jepa_model    : immutable once loaded. Any number of threads may share one, and call jepa_model_*,
//                   jepa_preprocess_* and jepa_pool_* on it at the same time. Only jepa_model_free must not
//                   overlap with a use of the model or of a context built from it.
//   jepa_context  : one per thread. Every call that takes one rewrites its graph memory and its last-call
//                   statistics. Contexts of one model are independent, and concurrent encodes are
//                   bit-identical to sequential ones at the same n_threads on a CPU.
//   jepa_error_*  : per thread. A capture only holds the lines the calling thread produced.
//   the rest      : keeps no state (images, resize, softmax, top_k), or initialises it once, safely
//                   (devices, messages printed a single time).
//
// n_threads parallelises one call, a context per thread parallelises calls; doing both oversubscribes the
// machine. A freed handle must not be used again, as with free(). tests/test-threads.cpp checks all this.
```
