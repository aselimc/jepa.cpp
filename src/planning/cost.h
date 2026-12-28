// The planning objective of one H-JEPA level: a batch of candidate action sequences, and the
// gradient of their costs with respect to the actions.
#pragma once

#include "planning/weights.h"

namespace jepa_plan {

struct cost_spec {
    int level = 1;                       // 1-based level being planned
    int horizon = 1;                     // T
    const float * s0 = nullptr;          // [D_level] the current state
    const float * goal = nullptr;        // [n_goal][D_goal_level]
    int n_goal = 1;
    int goal_level = 1;                  // level the goal states live at (>= level)
    bool dense = false;                  // goal_level > level reached at stride 1 (every predicted step is scored)
    const float * goal_action = nullptr; // [n_goal][A_{level+1}] or null
    int cost_last_n = 1;
    float intermediate_cost_weight = 1.0f;
    float action_cost_weight = 0.0f;
};

// Number of predicted states the cost reads once the predictions have been encoded up to the
// goal's level and the context state dropped. 0 = the horizon is too short to reach one.
int scored_states(const plan_model & pm, const cost_spec & cs);

// Cost (and gradient with respect to the actions) of `n` candidates on one tape.
//   actions [n][T][A] row-major; costs [n]; grad [n][T][A] or null; states [T + 1][D] of
//   candidate 0 or null.
void chunk_cost(const plan_model & pm, const cost_spec & cs, const float * actions, int n,
                       float * costs, float * grad, float * states);

// The same over `n_samples` candidates, spread over up to `n_threads` threads.
void batch_cost(const plan_model & pm, const cost_spec & cs, const float * actions, int n_samples,
                       float * costs, float * grad, int n_threads);

}  // namespace jepa_plan
