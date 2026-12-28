#include "planning/solver.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace jepa_plan {

struct prior_stats { std::vector<float> mean, std, lo, hi; bool has_queue = false; };

static prior_stats prior_of(const level_w & L, float clip_sigma) {
    prior_stats p;
    const int A = L.hp.action_dim;
    const int64_t n = (int64_t) L.queue.size() / A;
    p.mean.assign((size_t) A, 0.0f);
    p.std.assign((size_t) A, 1.0f);
    p.has_queue = n > 0;
    if (p.has_queue) {
        for (int a = 0; a < A; a++) {
            double m = 0, v = 0;
            for (int64_t i = 0; i < n; i++) m += L.queue[(size_t) (i * A + a)];
            m /= (double) n;
            for (int64_t i = 0; i < n; i++) { const double c = L.queue[(size_t) (i * A + a)] - m; v += c * c; }
            p.mean[(size_t) a] = (float) m;
            p.std[(size_t) a] = std::max((float) std::sqrt(v / (double) n), 1e-4f);   // population std, floored
        }
    }
    if (clip_sigma > 0.0f) {
        for (int a = 0; a < A; a++) {
            p.lo.push_back(p.mean[(size_t) a] - clip_sigma * p.std[(size_t) a]);
            p.hi.push_back(p.mean[(size_t) a] + clip_sigma * p.std[(size_t) a]);
        }
    } else if (p.has_queue) {
        // the 2 % and 98 % quantiles of the recorded latent actions, linearly interpolated
        std::vector<float> col((size_t) n);
        for (int a = 0; a < A; a++) {
            for (int64_t i = 0; i < n; i++) col[(size_t) i] = L.queue[(size_t) (i * A + a)];
            std::sort(col.begin(), col.end());
            auto quantile = [&](double q) {
                const double pos = q * (double) (n - 1);
                const int64_t i0 = (int64_t) std::floor(pos), i1 = std::min(i0 + 1, n - 1);
                const double f = pos - (double) i0;
                return (float) ((double) col[(size_t) i0] + ((double) col[(size_t) i1] - (double) col[(size_t) i0]) * f);
            };
            p.lo.push_back(quantile(0.02));
            p.hi.push_back(quantile(0.98));
        }
    }
    return p;
}

solve_out solve_level(const plan_model & pm, const cost_spec & cs, const jepa_hjepa_level_plan & lp,
                             noise_source & noise, int n_threads) {
    const level_w & L = pm.levels[(size_t) cs.level - 1];
    const int A = L.hp.action_dim, T = cs.horizon, S = std::max(1, lp.n_samples);
    const size_t row = (size_t) T * A, N = (size_t) S * row;
    const prior_stats prior = prior_of(L, lp.action_clip_sigma);

    // every candidate starts at the prior mean; all but the first are perturbed
    std::vector<float> x(N), z(N);
    for (size_t i = 0; i < N; i++) x[i] = prior.mean[i % (size_t) A];
    if (S > 1) {
        noise.fill(z.data(), N - row);
        for (size_t i = 0; i < N - row; i++) x[row + i] += z[i] * prior.std[i % (size_t) A] * lp.var_scale;
    }

    // AdamW, PyTorch defaults
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    std::vector<float> m(N, 0.0f), v(N, 0.0f), grad(N), costs((size_t) S);
    solve_out out;
    float best = INFINITY;
    int stalled = 0;
    for (int step = 0; step < lp.n_steps; step++) {
        batch_cost(pm, cs, x.data(), S, costs.data(), grad.data(), n_threads);
        const float c1 = 1.0f - std::pow(b1, (float) (step + 1)), c2 = 1.0f - std::pow(b2, (float) (step + 1));
        const float step_size = lp.lr / c1, c2s = std::sqrt(c2);
        for (size_t i = 0; i < N; i++) {
            x[i] *= 1.0f - lp.lr * lp.weight_decay;
            m[i] = b1 * m[i] + (1.0f - b1) * grad[i];
            v[i] = b2 * v[i] + (1.0f - b2) * grad[i] * grad[i];
            x[i] -= step_size * m[i] / (std::sqrt(v[i]) / c2s + eps);
        }
        if (lp.action_noise > 0.0f) {
            noise.fill(z.data(), N);
            for (size_t i = 0; i < N; i++) x[i] += z[i] * lp.action_noise;
        }
        if (!prior.lo.empty()) {
            for (size_t i = 0; i < N; i++) x[i] = std::min(std::max(x[i], prior.lo[i % (size_t) A]), prior.hi[i % (size_t) A]);
        }
        out.iters = step + 1;
        if (lp.early_stop_patience > 0) {
            // on the costs of the candidates as they were BEFORE this update, as the reference does
            const float score = *std::min_element(costs.begin(), costs.end());
            const bool improved = !std::isfinite(best) || best - score > lp.early_stop_rel_delta * std::max(std::fabs(best), 1e-12f);
            if (improved) { best = score; stalled = 0; }
            else if (++stalled >= lp.early_stop_patience && step + 1 >= lp.min_its) break;
        }
    }
    batch_cost(pm, cs, x.data(), S, costs.data(), nullptr, n_threads);
    const size_t top = (size_t) (std::min_element(costs.begin(), costs.end()) - costs.begin());
    out.cost = costs[top];
    out.actions.assign(x.begin() + (std::ptrdiff_t) (top * row), x.begin() + (std::ptrdiff_t) ((top + 1) * row));
    out.states.resize((size_t) (T + 1) * L.hp.embed_dim);
    float c;
    chunk_cost(pm, cs, out.actions.data(), 1, &c, nullptr, out.states.data());
    return out;
}

}  // namespace jepa_plan
