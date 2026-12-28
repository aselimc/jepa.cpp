// The keys and values of the frames a V-JEPA 2-AC rollout has already been through.
//
// Attention is causal over frames, and the latents, actions, poses and RoPE positions of a frame do
// not change once the rollout has passed it. So neither do its keys and values: with them kept, a
// step runs the blocks over its newest frame only, instead of over the whole context again.
#pragma once

#include "core/context.h"

#include <cstdint>
#include <memory>
#include <vector>

struct jepa_ac_kv_cache {
    jepa_ggml_context_ptr      ctx;          // tensor metadata (no_alloc)
    jepa_backend_buffer_ptr    buf;          // on the compute device
    std::vector<ggml_tensor *> k, v;         // per layer [head_dim, n_head, capacity * rows, n_batch], k after RoPE
    int64_t                    rows     = 0; // per frame: conditioning + patches
    int                        capacity = 0; // frames
    int                        n_frames = 0; // frames held; the caller advances it after a step
};

// Room for `capacity` frames of `n_batch` candidates, or nullptr when the rollout has to recompute
// instead: $JEPA_AC_KV_CACHE=0, a predictor that is not causal, a cache over $JEPA_MAX_GRAPH_MIB,
// or not enough memory on the device.
std::unique_ptr<jepa_ac_kv_cache> jepa_ac_kv_cache_new(jepa_context * ctx, int capacity, int n_batch);

// Inside the graph of a step: put the held frames in front of the k and v of layer `il`, and store
// the step's own frames if the cache has room for them (it has none for a rollout's last step).
void jepa_ac_kv_cache_extend(jepa_context * ctx, const jepa_ac_kv_cache & kv, int il, ggml_tensor ** k, ggml_tensor ** v);
