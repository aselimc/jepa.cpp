// V-JEPA 2-AC, the action-conditioned predictor (jepa.pred.kind = "ac"): what its predictor,
// rollout and planner files share.
#pragma once

#include "core/context.h"
#include "graph/rope3d.h"
#include "jepa.h"
#include "models/ac-kv-cache.h"

// Log and refuse a model without an AC predictor, in the name of the entry point `fn`.
bool jepa_ac_check(const jepa_context * ctx, const char * fn);

// RoPE parameters of the AC predictor over `n_frames` frames: the (n_frames, grid, grid) grid the
// token ids below are decoded on, head_dim = jepa.pred.embed_dim / n_head (64), tiled layout.
jepa_rope3d_params jepa_ac_rope_params(const jepa_model & m, int n_frames);

// Build the AC predictor graph on ctx->ctx_g. The context is split in two because a planning
// rollout's observed frames are the same bytes for every candidate:
//   shared  : [enc_dim, n_shared*tokens_per_frame, 1] F32, broadcast over the batch (may be a
//             device-resident tensor a cached context handle owns), or nullptr
//   tail    : [enc_dim, n_tail*tokens_per_frame, B] F32, the per-candidate frames, or nullptr
//   act_in  : [action_dim, n_frames, B] F32, st_in: [state_dim, n_frames, B] F32 (always per-item)
//   mask    : [N_kv, N] F16 block-causal mask over frames (nullptr for one frame), N = n_frames*(K+HW),
//             N_kv = N plus the rows of the cached frames
//   cos/sin : [head_dim, 1, N] F32 (jepa_rope3d_tables_ids on the interleaved id list)
//   n_out   : trailing frames to project (n_frames for every prefix, 1 for the next frame only)
//   kv      : keys and values of the frames before these, or nullptr
//   returns : [jepa.pred.out_dim, n_out*tokens_per_frame, B] F32
ggml_tensor * jepa_build_ac(jepa_context * ctx, ggml_tensor * shared, ggml_tensor * tail,
                            ggml_tensor * act_in, ggml_tensor * st_in, ggml_tensor * mask,
                            ggml_tensor * cos_t, ggml_tensor * sin_t, int n_out,
                            const jepa_ac_kv_cache * kv);

// One predictor call.
//   shared_rows / n_shared : context frames common to every batch item (device-resident when
//                            `shared_dev` is given, otherwise uploaded from `shared_rows`)
//   tail_rows / n_tail     : per-candidate frames, [n_batch, n_tail*HW, enc_dim]
//   n_out                  : trailing frames of the prediction to return
//   kv                     : a rollout's cache, or nullptr. The frames above are then the ones after
//                            kv->n_frames, which the call advances past those it stored
int jepa_ac_predict_split(jepa_context * ctx, ggml_tensor * shared_dev, const float * shared_rows,
                          int n_shared, const float * tail_rows, int n_tail, int n_batch,
                          const float * actions, const float * states, int n_out, jepa_ac_kv_cache * kv,
                          jepa_output * out);
