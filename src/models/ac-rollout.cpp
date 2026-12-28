// V-JEPA 2-AC rollouts, from host latents or from a context cached on the device.

#include "models/ac.h"
#include "core/api-guard.h"
#include "core/log.h"
#include "core/output.h"

#include <cstring>
#include <memory>
#include <vector>

// The engine behind every rollout entry point.
//   seed_dev    : device-resident [enc_dim, n_seed*HW] latents of the observed frames (a cached
//                 context handle), or nullptr to upload `seed_rows` once per step instead
//   seed_rows   : [n_seed*HW, enc_dim] host copy, used when seed_dev is null
//   seed_actions: [n_seed-1, action_dim] the actions BETWEEN the observed frames, or nullptr to
//                 reuse each candidate's first planned action for them
//   seed_states : [n_seed, state_dim] the poses AT the observed frames
//   actions     : [n_cand * horizon, action_dim];  states: [n_cand * horizon, state_dim] or nullptr
//   out         : [n_cand * horizon * HW, enc_dim]
static int ac_rollout(jepa_context * ctx, ggml_tensor * seed_dev, const float * seed_rows, int n_seed,
                      const float * seed_actions, const float * seed_states,
                      const float * actions, const float * states,
                      int n_cand, int horizon, float * out, const char * fn) {
    const jepa_model * m = ctx->model;
    const jepa_pred_hparams & p = m->hp.pred;
    const int64_t enc_dim = m->hp.enc.embed_dim;
    const int64_t HW = (int64_t) p.grid_size * p.grid_size;
    const int64_t A = p.action_dim, S = p.state_dim;
    if (n_seed <= 0 || n_cand <= 0 || horizon <= 0) {
        jepa_log("jepa: %s: need n_seed > 0, n_cand > 0 and horizon > 0 (got %d / %d / %d)\n",
                 fn, n_seed, n_cand, horizon);
        return -1;
    }
    const int64_t n_seq = (int64_t) n_seed + horizon - 1;   // frames the last step conditions on
    if (p.n_frames > 0 && n_seq > p.n_frames) {
        jepa_log("jepa: %s: %d seed frames + %d steps reaches a %lld-frame context, over the "
                 "predictor's %d frame slots (jepa.pred.n_frames)\n", fn, n_seed, horizon,
                 (long long) n_seq, p.n_frames);
        return -1;
    }
    // Only the per-candidate tail is replicated, so this is the buffer that scales with n_cand.
    const size_t budget = ctx->max_graph_bytes ? ctx->max_graph_bytes : JEPA_DEFAULT_MAX_GRAPH_BYTES;
    const double tail_bytes = (double) n_cand * (horizon - 1) * HW * enc_dim * sizeof(float);
    if (tail_bytes >= (double) budget) {
        jepa_log("jepa: %s: %d candidates x %d predicted frames x %lld tokens need %.1f MiB "
                 "for the rollout buffer alone, over the %.1f MiB limit ($JEPA_MAX_GRAPH_MIB)\n",
                 fn, n_cand, horizon - 1, (long long) HW, tail_bytes / (1024.0 * 1024.0),
                 (double) budget / (1024.0 * 1024.0));
        return -1;
    }

    const int64_t per_frame = HW * enc_dim;
    const int64_t n_tail_max = horizon - 1;          // predicted frames the last step conditions on
    // Per-candidate tail (the predicted frames only); the observed prefix is shared and never copied.
    // At horizon 1 there is no tail at all -- nothing is ever fed back -- and allocating one anyway
    // costs n_cand * tokens_per_frame * enc_dim floats for nothing (144 MiB at the CEM defaults).
    std::vector<float> tail;
    if (n_tail_max > 0) tail.resize((size_t) n_cand * n_tail_max * per_frame);
    std::vector<float> st((size_t) n_cand * n_seq * S);
    std::vector<float> act((size_t) n_cand * n_seq * A);
    for (int c = 0; c < n_cand; c++) {
        memcpy(st.data() + (size_t) c * n_seq * S, seed_states, (size_t) n_seed * S * sizeof(float));
    }

    double total_ms = 0;
    std::vector<float> act_buf, st_buf;
    for (int step = 0; step < horizon; step++) {
        const int64_t T = (int64_t) n_seed + step;       // context frames for this step
        const int64_t n_tail = T - n_seed;               // of which predicted
        // Frame j carries the action that drives the step it starts and the pose AT frame j.
        // Observed frames before the last take `seed_actions` (real history) when the caller has it;
        // the last observed frame is where planning starts, so it takes the candidate's action 0.
        for (int c = 0; c < n_cand; c++) {
            float * ac = act.data() + (size_t) c * n_seq * A;
            float * sc = st.data() + (size_t) c * n_seq * S;
            for (int64_t j = 0; j < T; j++) {
                if (j < (int64_t) n_seed - 1) {
                    if (seed_actions) memcpy(ac + j * A, seed_actions + j * A, (size_t) A * sizeof(float));
                    else              memcpy(ac + j * A, actions + (size_t) c * horizon * A, (size_t) A * sizeof(float));
                    continue;
                }
                int64_t k = j - ((int64_t) n_seed - 1);
                if (k > (int64_t) step) k = step;
                memcpy(ac + j * A, actions + ((size_t) c * horizon + k) * A, (size_t) A * sizeof(float));
                if (j >= n_seed) {
                    // Pose of the frame this step produced: the caller's, or Meta's own update
                    // (compute_new_pose of the previous pose and the action that drove that step).
                    if (states) {
                        memcpy(sc + j * S, states + ((size_t) c * horizon + (j - n_seed)) * S,
                               (size_t) S * sizeof(float));
                    } else {
                        jepa_ac_next_state(m, sc + (j - 1) * S, ac + (j - 1) * A, sc + j * S);
                    }
                }
            }
        }
        act_buf.resize((size_t) n_cand * T * A);
        st_buf.resize((size_t) n_cand * T * S);
        for (int c = 0; c < n_cand; c++) {
            memcpy(act_buf.data() + (size_t) c * T * A, act.data() + (size_t) c * n_seq * A,
                   (size_t) T * A * sizeof(float));
            memcpy(st_buf.data() + (size_t) c * T * S, st.data() + (size_t) c * n_seq * S,
                   (size_t) T * S * sizeof(float));
        }
        // The tail rows have to be contiguous per candidate for this step's length, which they are:
        // candidate c owns slots [c*n_tail_max, c*n_tail_max + n_tail).
        std::vector<float> tail_buf;
        const float * tail_ptr = nullptr;
        if (n_tail > 0) {
            if (n_tail == n_tail_max) {
                tail_ptr = tail.data();
            } else {
                tail_buf.resize((size_t) n_cand * n_tail * per_frame);
                for (int c = 0; c < n_cand; c++) {
                    memcpy(tail_buf.data() + (size_t) c * n_tail * per_frame,
                           tail.data() + (size_t) c * n_tail_max * per_frame,
                           (size_t) n_tail * per_frame * sizeof(float));
                }
                tail_ptr = tail_buf.data();
            }
        }
        jepa_owned_output step_out;
        if (jepa_ac_predict_split(ctx, seed_dev, seed_rows, n_seed, tail_ptr, (int) n_tail, n_cand,
                             act_buf.data(), st_buf.data(), 1, &step_out) != 0) {
            return -1;
        }
        total_ms += ctx->last_compute_ms;
        // step_out is [n_cand * HW, enc_dim]: the next frame of every candidate.
        if (p.normalize_reps) jepa_ac_normalize(m, step_out.data, (int64_t) n_cand * HW, enc_dim);
        for (int c = 0; c < n_cand; c++) {
            const float * pred = step_out.data + (size_t) c * per_frame;
            memcpy(out + ((size_t) c * horizon + step) * per_frame, pred, (size_t) per_frame * sizeof(float));
            if (n_tail < n_tail_max) {
                memcpy(tail.data() + ((size_t) c * n_tail_max + n_tail) * per_frame, pred,
                       (size_t) per_frame * sizeof(float));
            }
        }
    }
    ctx->last_compute_ms = total_ms;
    return 0;
}

extern "C" int jepa_ac_rollout_ex(jepa_context * ctx, const float * context, int n_seed,
                                  const float * seed_actions, const float * seed_states,
                                  const float * actions, const float * states,
                                  int n_cand, int horizon, float * out) try {
    if (!ctx || !context || !seed_states || !actions || !out) return -1;
    if (!jepa_ac_check(ctx, "jepa_ac_rollout_ex")) return -1;
    return ac_rollout(ctx, nullptr, context, n_seed, seed_actions, seed_states, actions, states,
                      n_cand, horizon, out, "jepa_ac_rollout_ex");
} JEPA_API_CATCH(-1)

extern "C" int jepa_ac_rollout(jepa_context * ctx, const float * context, int n_seed,
                               const float * seed_states, const float * actions, const float * states,
                               int n_cand, int horizon, float * out) {
    return jepa_ac_rollout_ex(ctx, context, n_seed, nullptr, seed_states, actions, states,
                              n_cand, horizon, out);
}

// ---------------------------------------------------------------------------------------------
// cached context
// ---------------------------------------------------------------------------------------------
// A planner encodes once and then scores thousands of candidate action sequences against that one
// encode, over many CEM iterations and many receding-horizon steps. The observed frames are the same
// bytes every time, so the handle keeps them ON THE DEVICE and the graph references that tensor
// directly: no host replication across the K candidates, no re-upload per step, and `pred.embed` runs
// on them once per graph instead of K times.
struct jepa_ac_context {
    jepa_context *        owner   = nullptr;
    jepa_ggml_context_ptr   ctx;               // tensor metadata (no_alloc)
    jepa_backend_buffer_ptr buf;               // the latent bytes, on the compute device
    ggml_tensor *         slab    = nullptr;   // [enc_dim, cap*HW] F32
    ggml_tensor *         view    = nullptr;   // [enc_dim, n_frames*HW, 1] over the used part
    int                   n_frames = 0;
    int                   cap      = 0;
    std::vector<float>    actions;             // [cap, action_dim] history between the frames
    std::vector<float>    states;              // [cap, state_dim]  pose at each frame
};

// Point `view` at the slab's first n_frames frames: [enc_dim, n*HW, 1].
//
// This is called once per _new / _update / _trim, and it must NOT allocate: a ggml_context is a bump
// allocator that never frees, so creating a fresh ggml_view_3d each time would walk off the end of
// the pool and abort inside ggml_new_object() — which is exactly what a receding-horizon planner
// does, one _update per observation. The view object is therefore created once, immediately after
// the backend buffer exists (so its data pointer is valid), and afterwards only its extents move.
// ne[0] and the data pointer never change; ne[1] is the row count and nb[2]/nb[3] follow from it.
static void ac_ctx_review(jepa_ac_context * h) {
    const jepa_pred_hparams & p = h->owner->model->hp.pred;
    const int64_t HW = (int64_t) p.grid_size * p.grid_size;
    const int64_t D = h->owner->model->hp.enc.embed_dim;
    const int64_t rows = (int64_t) h->n_frames * HW;
    if (!h->view) {
        h->view = ggml_view_3d(h->ctx.get(), h->slab, D, rows, 1,
                               h->slab->nb[1], h->slab->nb[1] * rows, 0);
        return;
    }
    h->view->ne[1] = rows;
    h->view->nb[2] = h->slab->nb[1] * rows;
    h->view->nb[3] = h->view->nb[2];
}

extern "C" jepa_ac_context * jepa_ac_context_new(jepa_context * ctx, const float * latents, int n_frames,
                                                 const float * actions, const float * states) try {
    if (!ctx || !latents || !states || n_frames <= 0) return nullptr;
    if (!jepa_ac_check(ctx, "jepa_ac_context_new")) return nullptr;
    const jepa_model * m = ctx->model;
    const jepa_pred_hparams & p = m->hp.pred;
    const int64_t HW = (int64_t) p.grid_size * p.grid_size;
    const int64_t D = m->hp.enc.embed_dim;
    const int cap = p.n_frames > 0 ? p.n_frames : n_frames;
    if (n_frames > cap) {
        jepa_log("jepa: jepa_ac_context_new: %d frames, but the predictor has %d frame slots "
                 "(jepa.pred.n_frames)\n", n_frames, cap);
        return nullptr;
    }
    const double bytes = (double) cap * HW * D * sizeof(float);
    const size_t budget = ctx->max_graph_bytes ? ctx->max_graph_bytes : JEPA_DEFAULT_MAX_GRAPH_BYTES;
    if (bytes >= (double) budget) {
        jepa_log("jepa: jepa_ac_context_new: %d frame slots of %lld tokens need %.1f MiB on the device, "
                 "over the %.1f MiB limit ($JEPA_MAX_GRAPH_MIB)\n", cap, (long long) HW,
                 bytes / (1024.0 * 1024.0), (double) budget / (1024.0 * 1024.0));
        return nullptr;
    }

    auto h = std::make_unique<jepa_ac_context>();
    h->owner = ctx;
    h->cap = cap;
    h->n_frames = n_frames;
    // Two tensors ever live here: the slab and the one view ac_ctx_review keeps re-pointing. The
    // headroom is for the ggml_context's own bookkeeping, not for growth — nothing below allocates
    // per frame, which is the point (see ac_ctx_review).
    ggml_init_params ip = { ggml_tensor_overhead() * 8, nullptr, true };
    h->ctx.reset(ggml_init(ip));
    if (!h->ctx) return nullptr;
    h->slab = ggml_new_tensor_2d(h->ctx.get(), GGML_TYPE_F32, D, (int64_t) cap * HW);
    ggml_set_name(h->slab, "ac_cached_context");
    h->buf.reset(ggml_backend_alloc_ctx_tensors(h->ctx.get(), ctx->backend.get()));
    if (!h->buf) {
        jepa_log("jepa: jepa_ac_context_new: cannot allocate %.1f MiB on %s\n",
                 bytes / (1024.0 * 1024.0), jepa_model_device_name(m));
        return nullptr;
    }
    ggml_backend_tensor_set(h->slab, latents, 0, (size_t) n_frames * HW * D * sizeof(float));
    ac_ctx_review(h.get());
    h->actions.assign((size_t) cap * p.action_dim, 0.0f);
    h->states.assign((size_t) cap * p.state_dim, 0.0f);
    memcpy(h->states.data(), states, (size_t) n_frames * p.state_dim * sizeof(float));
    if (actions && n_frames > 1) {
        memcpy(h->actions.data(), actions, (size_t) (n_frames - 1) * p.action_dim * sizeof(float));
    }
    return h.release();
} JEPA_API_CATCH(nullptr)

extern "C" void jepa_ac_context_free(jepa_ac_context * h) { delete h; }

extern "C" int jepa_ac_context_n_frames(const jepa_ac_context * h) { return h ? h->n_frames : 0; }
extern "C" int jepa_ac_context_capacity(const jepa_ac_context * h) { return h ? h->cap : 0; }

extern "C" int jepa_ac_context_update(jepa_ac_context * h, const float * latents, const float * action,
                                      const float * state) {
    if (!h || !latents || !action || !state) return -1;
    const jepa_model * m = h->owner->model;
    const jepa_pred_hparams & p = m->hp.pred;
    const int64_t HW = (int64_t) p.grid_size * p.grid_size;
    const int64_t D = m->hp.enc.embed_dim;
    if (h->n_frames >= h->cap) {
        jepa_log("jepa: jepa_ac_context_update: the handle holds %d frames, its capacity (and the "
                 "predictor's frame slots) is %d — call jepa_ac_context_trim first\n", h->n_frames, h->cap);
        return -1;
    }
    ggml_backend_tensor_set(h->slab, latents, (size_t) h->n_frames * HW * D * sizeof(float),
                            (size_t) HW * D * sizeof(float));
    memcpy(h->actions.data() + (size_t) (h->n_frames - 1) * p.action_dim, action,
           (size_t) p.action_dim * sizeof(float));
    memcpy(h->states.data() + (size_t) h->n_frames * p.state_dim, state,
           (size_t) p.state_dim * sizeof(float));
    h->n_frames++;
    ac_ctx_review(h);
    return 0;
}

extern "C" int jepa_ac_context_trim(jepa_ac_context * h, int n_keep) try {
    if (!h || n_keep <= 0) return -1;
    if (n_keep >= h->n_frames) return 0;
    const jepa_model * m = h->owner->model;
    const jepa_pred_hparams & p = m->hp.pred;
    const int64_t HW = (int64_t) p.grid_size * p.grid_size;
    const int64_t D = m->hp.enc.embed_dim;
    const int drop = h->n_frames - n_keep;
    // Shift the kept frames to the front. A device round-trip, but a planner does this once per
    // observation, not once per candidate.
    std::vector<float> keep((size_t) n_keep * HW * D);
    ggml_backend_tensor_get(h->slab, keep.data(), (size_t) drop * HW * D * sizeof(float),
                            keep.size() * sizeof(float));
    ggml_backend_tensor_set(h->slab, keep.data(), 0, keep.size() * sizeof(float));
    memmove(h->actions.data(), h->actions.data() + (size_t) drop * p.action_dim,
            (size_t) (n_keep - 1) * p.action_dim * sizeof(float));
    memmove(h->states.data(), h->states.data() + (size_t) drop * p.state_dim,
            (size_t) n_keep * p.state_dim * sizeof(float));
    h->n_frames = n_keep;
    ac_ctx_review(h);
    return 0;
} JEPA_API_CATCH(-1)

extern "C" int jepa_ac_rollout_cached(jepa_context * ctx, jepa_ac_context * h,
                                      const float * actions, const float * states,
                                      int n_cand, int horizon, float * out) try {
    if (!ctx || !h || !actions || !out) return -1;
    if (!jepa_ac_check(ctx, "jepa_ac_rollout_cached")) return -1;
    if (h->owner != ctx) {
        jepa_log("jepa: jepa_ac_rollout_cached: the handle was built for a different jepa_context; its "
                 "latents live on that context's device\n");
        return -1;
    }
    return ac_rollout(ctx, h->view, nullptr, h->n_frames,
                      h->n_frames > 1 ? h->actions.data() : nullptr, h->states.data(),
                      actions, states, n_cand, horizon, out, "jepa_ac_rollout_cached");
} JEPA_API_CATCH(-1)
