#include "planning/cost.h"
#include "planning/tape.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>

namespace jepa_plan {

static int build_act_embed(tape & t, const level_w & L, int a) {
    if (!L.act0) return a;
    return op_linear(t, op_act(t, op_linear(t, a, L.act0), JEPA_ACT_SILU), L.act2);
}

// One predictor step with a context of one state: s [n][D], e = act_embed(a) [n][E] -> next state.
static int build_step(tape & t, const plan_model & pm, const level_w & L, int s, int e) {
    int c = e;
    if (L.pact0) c = op_linear(t, op_act(t, op_linear(t, c, L.pact0), JEPA_ACT_SILU), L.pact2);
    int x = op_add_row(t, s, L.pos0.data());
    if (L.in_proj) x = op_linear(t, x, L.in_proj);
    if (L.cond_proj) c = op_linear(t, c, L.cond_proj);
    const int cs = op_act(t, c, JEPA_ACT_SILU);
    const int D = t.d(x);
    for (const block_w & B : L.blocks) {
        const int mod = op_linear(t, cs, B.adaln);   // [shift_a | scale_a | gate_a | shift_m | scale_m | gate_m]
        int h = op_film(t, op_layer_norm(t, x, nullptr, nullptr, pm.adaln_eps), mod, D, 0);
        if (B.ln1_w) h = op_layer_norm(t, h, &B.ln1_w, &B.ln1_b, pm.ln_eps);
        x = op_gated_add(t, x, op_linear(t, op_linear(t, h, B.v), B.out), mod, 2 * D);
        h = op_film(t, op_layer_norm(t, x, nullptr, nullptr, pm.adaln_eps), mod, 4 * D, 3 * D);
        if (B.ln2_w) h = op_layer_norm(t, h, &B.ln2_w, &B.ln2_b, pm.ln_eps);
        x = op_gated_add(t, x, op_linear(t, op_act(t, op_linear(t, h, B.up), JEPA_ACT_GELU_ERF), B.down), mod, 5 * D);
    }
    x = op_layer_norm(t, x, &L.norm_w, &L.norm_b, pm.ln_eps);
    if (L.out_proj) x = op_linear(t, x, L.out_proj);
    if (L.proj0) x = op_linear(t, op_act(t, op_linear(t, x, L.proj0), JEPA_ACT_GELU_ERF), L.proj2);
    return x;
}

// The state encoder of `up` applied to one state of the level below.
static int build_encode_up(tape & t, const plan_model & pm, const level_w & up, int s) {
    if (up.hp.enc_kind == "identity") return s;
    int x = op_layer_norm(t, s, &up.enc_in_w, &up.enc_in_b, pm.ln_eps);
    x = op_linear(t, op_act(t, op_linear(t, x, up.enc_fc1), JEPA_ACT_GELU_ERF), up.enc_fc2);
    if (up.enc_out_w) x = op_layer_norm(t, x, &up.enc_out_w, &up.enc_out_b, pm.ln_eps);
    return x;
}

// The action encoder of `up` over one full chunk of the level below's action embeddings.
static int build_action_pool(tape & t, const plan_model & pm, const level_w & up, const std::vector<int> & chunk) {
    if (up.hp.act_enc_kind == "mlp") {
        int y = op_linear(t, op_act(t, op_linear(t, op_concat_cols(t, chunk), up.ae_fc1), JEPA_ACT_RELU), up.ae_fc2);
        if (up.ae_out_w) y = op_layer_norm(t, y, &up.ae_out_w, &up.ae_out_b, pm.ln_eps);
        return y;
    }
    std::vector<int> steps;
    for (int e : chunk) steps.push_back(op_linear(t, e, up.ae_step));
    const int G = (int) chunk.size() + 1;
    int x = op_tokens(t, steps, up.ae_pos.data());
    for (const seq_block_w & B : up.ae_blocks) {
        int h = op_layer_norm(t, x, &B.ln1_w, &B.ln1_b, pm.ln_eps);
        x = op_add(t, x, op_linear(t, op_mha(t, op_linear(t, h, B.qkv), G, up.hp.act_enc_n_head), B.out));
        h = op_layer_norm(t, x, &B.ln2_w, &B.ln2_b, pm.ln_eps);
        x = op_add(t, x, op_linear(t, op_act(t, op_linear(t, h, B.up), JEPA_ACT_RELU), B.down));
    }
    int y = op_first_of_group(t, x, G);
    y = op_act(t, op_linear(t, y, up.ae_head0), JEPA_ACT_GELU_ERF);
    y = op_layer_norm(t, y, &up.ae_headln_w, &up.ae_headln_b, pm.ln_eps);
    y = op_linear(t, y, up.ae_head2);
    return op_layer_norm(t, y, &up.ae_out_w, &up.ae_out_b, 1e-6f);
}

// Indices 0, stride, 2*stride, ... of a list
static std::vector<int> every(const std::vector<int> & xs, int stride) {
    std::vector<int> out;
    for (size_t i = 0; i < xs.size(); i += (size_t) stride) out.push_back(xs[i]);
    return out;
}

int scored_states(const plan_model & pm, const cost_spec & cs) {
    int len = cs.horizon + 1;
    for (int lv = cs.level + 1; lv <= cs.goal_level; lv++) {
        const int stride = cs.dense ? 1 : pm.levels[(size_t) lv - 1].hp.stride;
        len = (len - 1) / stride + 1;
    }
    return len - 1;
}

void chunk_cost(const plan_model & pm, const cost_spec & cs, const float * actions, int n,
                       float * costs, float * grad, float * states) {
    const level_w & L = pm.levels[(size_t) cs.level - 1];
    const int D = L.hp.embed_dim, A = L.hp.action_dim, T = cs.horizon;
    tape t;
    t.want_grad = grad != nullptr;

    std::vector<float> buf((size_t) n * std::max(D, A));
    for (int r = 0; r < n; r++) memcpy(buf.data() + (size_t) r * D, cs.s0, (size_t) D * sizeof(float));
    std::vector<int> pred = { op_input(t, n, D, buf.data()) }, act_in, act_emb;
    for (int step = 0; step < T; step++) {
        for (int r = 0; r < n; r++) memcpy(buf.data() + (size_t) r * A, actions + ((size_t) r * T + step) * A, (size_t) A * sizeof(float));
        act_in.push_back(op_input(t, n, A, buf.data()));
        act_emb.push_back(build_act_embed(t, L, act_in.back()));
        pred.push_back(build_step(t, pm, L, pred.back(), act_emb.back()));
    }
    if (states) {
        for (int step = 0; step <= T; step++) memcpy(states + (size_t) step * D, t.v(pred[(size_t) step]), (size_t) D * sizeof(float));
    }

    // encode the predicted stream up to the goal's level
    std::vector<int> scored = pred;
    for (int lv = cs.level + 1; lv <= cs.goal_level; lv++) {
        const level_w & up = pm.levels[(size_t) lv - 1];
        scored = every(scored, cs.dense ? 1 : up.hp.stride);
        for (int & s : scored) s = build_encode_up(t, pm, up, s);
    }
    scored.erase(scored.begin());   // the context state is not a prediction
    const int Dg = pm.levels[(size_t) cs.goal_level - 1].hp.embed_dim;
    const int W = std::min(std::max(1, cs.cost_last_n), (int) scored.size());
    for (int r = 0; r < n; r++) costs[r] = 0.0f;
    for (int j = 0; j < W; j++) {
        const int id = scored[scored.size() - (size_t) W + (size_t) j];
        const float * g = cs.goal + (size_t) (cs.n_goal == 1 ? 0 : j) * Dg;
        const float w = (cs.intermediate_cost_weight != 1.0f && W > 1 && j < W - 1) ? cs.intermediate_cost_weight : 1.0f;
        const float * pv = t.v(id);
        float * pg = grad ? t.g(id) : nullptr;
        for (int r = 0; r < n; r++) {
            double acc = 0;
            for (int i = 0; i < Dg; i++) {
                const float diff = pv[(size_t) r * Dg + i] - g[i];
                acc += (double) diff * diff;
                if (pg) pg[(size_t) r * Dg + i] += 2.0f * w * diff;
            }
            costs[r] += w * (float) acc;
        }
    }

    // action cost: the candidates pooled into the upper level's macro-actions, against the ones
    // the upper level chose. Only whole chunks are compared (the reference drops the last one).
    if (cs.action_cost_weight != 0.0f && cs.goal_action && cs.goal_level == cs.level + 1 && !cs.dense) {
        const level_w & up = pm.levels[(size_t) cs.level];
        const int stride = up.hp.stride, Au = up.hp.action_dim;
        const int n_pooled = T / stride;   // chunks starting at 0, stride, ... <= T, minus the last
        const int Wa = std::min({ std::max(1, cs.cost_last_n), n_pooled, cs.n_goal });
        for (int j = 0; j < Wa; j++) {
            const int chunk = n_pooled - Wa + j;
            std::vector<int> ids(act_emb.begin() + (size_t) chunk * stride, act_emb.begin() + (size_t) (chunk + 1) * stride);
            const int id = build_action_pool(t, pm, up, ids);
            const float * g = cs.goal_action + (size_t) (cs.n_goal - Wa + j) * Au;
            const float * pv = t.v(id);
            float * pg = grad ? t.g(id) : nullptr;
            for (int r = 0; r < n; r++) {
                double acc = 0;
                for (int i = 0; i < Au; i++) {
                    const float diff = pv[(size_t) r * Au + i] - g[i];
                    acc += (double) diff * diff;
                    if (pg) pg[(size_t) r * Au + i] += 2.0f * cs.action_cost_weight * diff;
                }
                costs[r] += cs.action_cost_weight * (float) acc;
            }
        }
    }

    if (grad) {
        t.backward();
        for (int step = 0; step < T; step++) {
            const int id = act_in[(size_t) step];
            if (!t.has_g(id)) {
                for (int r = 0; r < n; r++) memset(grad + ((size_t) r * T + step) * A, 0, (size_t) A * sizeof(float));
                continue;
            }
            const float * g = t.g(id);
            for (int r = 0; r < n; r++) memcpy(grad + ((size_t) r * T + step) * A, g + (size_t) r * A, (size_t) A * sizeof(float));
        }
    }
}

// Candidates per tape at most: enough rows to keep a weight row hot across the batch, few enough
// that a tape (every activation of every step, kept for the backward pass) stays a few MiB.
const int PLAN_CHUNK = 8;

// Run fn(0) .. fn(n - 1) on up to `n_threads` threads, the calling one included. The first exception
// any of them throws is rethrown here once all have stopped: one leaving a std::thread would end the
// process. A thread the system refuses to start is not an error, the others take its share.
template <typename Fn>
static void parallel_for(int n, int n_threads, const Fn & fn) {
    std::atomic<int> next{0};
    std::exception_ptr error;
    std::mutex error_mutex;
    auto work = [&]() noexcept {
        try {
            for (int i = next.fetch_add(1); i < n; i = next.fetch_add(1)) fn(i);
        } catch (...) {
            next.store(n);   // the result is lost either way: hand out no more work
            const std::lock_guard<std::mutex> lock(error_mutex);
            if (!error) error = std::current_exception();
        }
    };
    const int n_workers = std::max(0, std::min(n_threads, n) - 1);
    std::vector<std::thread> pool;
    pool.reserve((size_t) n_workers);
    try {
        for (int i = 0; i < n_workers; i++) pool.emplace_back(work);
    } catch (const std::exception &) {
        // carry on with the threads that did start
    }
    work();
    for (std::thread & th : pool) th.join();
    if (error) std::rethrow_exception(error);
}

void batch_cost(const plan_model & pm, const cost_spec & cs, const float * actions, int n_samples,
                       float * costs, float * grad, int n_threads) {
    const level_w & L = pm.levels[(size_t) cs.level - 1];
    const size_t row = (size_t) cs.horizon * L.hp.action_dim;
    // smaller chunks when there are more threads than full chunks: a sample's arithmetic does not
    // depend on its chunk, so this changes the speed and nothing else
    const int chunk = std::max(1, std::min(PLAN_CHUNK, (n_samples + std::max(1, n_threads) - 1) / std::max(1, n_threads)));
    const int n_chunks = (n_samples + chunk - 1) / chunk;
    parallel_for(n_chunks, n_threads, [&](int c) {
        const int r0 = c * chunk, n = std::min(chunk, n_samples - r0);
        chunk_cost(pm, cs, actions + (size_t) r0 * row, n, costs + r0, grad ? grad + (size_t) r0 * row : nullptr, nullptr);
    });
}

}  // namespace jepa_plan
