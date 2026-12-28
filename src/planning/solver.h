// One level's gradient solver (stable_worldmodel.solver.GradientSolver).
#pragma once

#include "jepa.h"
#include "planning/cost.h"

#include <cstddef>
#include <random>
#include <vector>

namespace jepa_plan {

struct noise_source {
    jepa_randn_fn fn = nullptr;
    void * user = nullptr;
    std::mt19937_64 rng;
    std::normal_distribution<float> dist{0.0f, 1.0f};
    void fill(float * out, size_t n) {
        if (fn) { fn(user, out, n); return; }
        for (size_t i = 0; i < n; i++) out[i] = dist(rng);
    }
};

struct solve_out {
    std::vector<float> actions;   // [T][A] the lowest-cost candidate
    std::vector<float> states;    // [T + 1][D] the states it predicts, the current state first
    float cost = 0;
    int iters = 0;
};

solve_out solve_level(const plan_model & pm, const cost_spec & cs, const jepa_hjepa_level_plan & lp,
                             noise_source & noise, int n_threads);

}  // namespace jepa_plan
