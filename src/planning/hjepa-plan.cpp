// H-JEPA planning: the paper's top-down gradient planner (arXiv 2610.06805, section "Planning";
// h_jepa/hierarchical_solver.py and stable_worldmodel/solver/gd.py in github.com/kevinghst/H-JEPA).
//
// Every level optimises a sequence of ITS actions by gradient descent through its own world model:
//
//   candidates  a[S, T, A]   S samples, T = the level's planning horizon
//   rollout     s_0 = the current state, s_{t+1} = pred_k(s_t, a_t)          (context window 1)
//   cost        the last `cost_last_n` predicted states against the goal, as a sum of squared
//               errors -- in the level's own latent space, or after encoding the predictions with
//               the level(s) above when the goal is one of THEIR states;
//               optionally plus the same for the actions, pooled by the upper action encoder
//   update      AdamW on a, clip to the range of latent actions seen in training, early stop
//   result      the lowest-cost sample and the states it predicts
//
// and jepa_hjepa_plan runs the levels top-down, each level's first predicted state(s) becoming the
// goal of the level below.
//
// The gradient is hand-written and lives on the host. ggml's autodiff covers neither LayerNorm nor
// GELU, and the planner's rollout uses a context window of one state, where causal attention over
// a single token is the identity on its value projection -- so one predictor step is a chain of
// dense layers, LayerNorms and element-wise functions, and its reverse mode is short enough to
// write down and check against PyTorch's autograd (tests/test-predictor.cpp --hjepa, "plan").
// The weights it needs are read back from the model once per context, dequantised to f32.
//
// Samples are independent (the objective is the sum of their costs), so they are processed in
// small chunks, one tape each, across the context's threads. A sample's arithmetic does not depend
// on which chunk or thread it lands in: the result is deterministic for any thread count.
#include "core/api-guard.h"
#include "core/context.h"
#include "core/log.h"
#include "jepa.h"
#include "planning/cost.h"
#include "planning/solver.h"
#include "planning/weights.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

using namespace jepa_plan;

// ---------------------------------------------------------------------------------------------
// argument checking shared by the entry points
// ---------------------------------------------------------------------------------------------
static std::shared_ptr<plan_model> plan_model_of(jepa_context * ctx, const char * fn) {
    if (!ctx->model->hp.hjepa.present) {
        jepa_log("jepa: %s: '%s' is not an H-JEPA model (jepa.family = '%s')\n", fn, ctx->model->hp.name.c_str(),
                 ctx->model->hp.family_str.c_str());
        return nullptr;
    }
    if (!ctx->hjepa_plan) ctx->hjepa_plan = build_plan_model(ctx->model);
    return std::static_pointer_cast<plan_model>(ctx->hjepa_plan);
}

static bool check_spec(const plan_model & pm, const cost_spec & cs, const char * fn) {
    const int n_levels = (int) pm.levels.size();
    if (cs.level < 1 || cs.level > n_levels) {
        jepa_log("jepa: %s: level %d is out of range, the model has levels 1..%d\n", fn, cs.level, n_levels);
        return false;
    }
    if (cs.goal_level < cs.level || cs.goal_level > n_levels) {
        jepa_log("jepa: %s: the goal's level %d has to be in %d..%d (the planned level up to the top)\n",
                 fn, cs.goal_level, cs.level, n_levels);
        return false;
    }
    if (cs.horizon < 1 || cs.horizon > JEPA_LIMIT_N_FRAMES) {
        jepa_log("jepa: %s: horizon %d is out of range [1, %d]\n", fn, cs.horizon, JEPA_LIMIT_N_FRAMES);
        return false;
    }
    if (!cs.s0 || !cs.goal || cs.n_goal < 1) {
        jepa_log("jepa: %s: the current state and at least one goal state are required\n", fn);
        return false;
    }
    if (cs.dense && cs.goal_level == cs.level) {
        jepa_log("jepa: %s: a dense goal projection needs a goal above the planned level\n", fn);
        return false;
    }
    const int scored = scored_states(pm, cs);
    if (scored < 1) {
        jepa_log("jepa: %s: horizon %d at level %d does not reach one state of level %d (strides multiply)\n",
                 fn, cs.horizon, cs.level, cs.goal_level);
        return false;
    }
    const int W = std::min(std::max(1, cs.cost_last_n), scored);
    if (cs.n_goal != 1 && cs.n_goal != W) {
        jepa_log("jepa: %s: %d goal states for %d scored predictions (horizon %d, cost_last_n %d): give one goal, "
                 "or exactly one per scored prediction\n", fn, cs.n_goal, W, cs.horizon, cs.cost_last_n);
        return false;
    }
    return true;
}

static cost_spec spec_from(int level, int horizon, const float * state, const jepa_hjepa_goal * goal,
                           const jepa_hjepa_level_plan * lp) {
    cost_spec cs;
    cs.level = level;
    cs.horizon = horizon;
    cs.s0 = state;
    if (goal) {
        cs.goal = goal->states;
        cs.n_goal = goal->n_states;
        cs.goal_level = goal->level > 0 ? goal->level : level;
        cs.dense = goal->dense != 0;
        cs.goal_action = goal->actions;
    }
    if (lp) {
        cs.cost_last_n = lp->cost_last_n;
        cs.intermediate_cost_weight = lp->intermediate_cost_weight;
        cs.action_cost_weight = lp->action_cost_weight;
    }
    return cs;
}

static noise_source make_noise(jepa_randn_fn randn, void * user, uint64_t seed) {
    noise_source ns;
    ns.fn = randn;
    ns.user = user;
    ns.rng.seed(seed);
    return ns;
}

// stable_worldmodel.solver.decreasing_horizon_schedule
static std::vector<int> decreasing_schedule(int num_calls, int horizon) {
    if (horizon == 1) return std::vector<int>((size_t) num_calls, 1);
    if (num_calls == 1) return { horizon };
    std::vector<int> s;
    if (num_calls < horizon) {
        for (int idx = 0; idx < num_calls; idx++) {
            const double v = 1.0 + (double) (horizon - 1) * (double) (num_calls - 1 - idx) / (double) (num_calls - 1);
            s.push_back(std::max(1, (int) std::ceil(v)));
        }
        return s;
    }
    const int per = num_calls / horizon, extra = num_calls % horizon;
    for (int i = 0; i < horizon; i++) {            // horizon values horizon, horizon - 1, ..., 1
        const int count = per + (i >= horizon - extra ? 1 : 0);
        s.insert(s.end(), (size_t) count, horizon - i);
    }
    return s;
}

// ---------------------------------------------------------------------------------------------
// entry points
// ---------------------------------------------------------------------------------------------
extern "C" jepa_hjepa_level_plan jepa_hjepa_level_plan_default(void) {
    jepa_hjepa_level_plan p;
    p.horizon = 1;
    p.pre_decay_horizon = 0;
    p.n_samples = 100;
    p.n_steps = 90;
    p.lr = 0.1f;
    p.weight_decay = 0.01f;
    p.var_scale = 1.0f;
    p.action_noise = 0.0f;
    p.action_clip_sigma = 0.0f;
    p.min_its = 30;
    p.early_stop_patience = 5;
    p.early_stop_rel_delta = 1e-2f;
    p.cost_last_n = 1;
    p.intermediate_cost_weight = 1.0f;
    p.action_cost_weight = 0.0f;
    p.num_subgoals = 1;
    p.horizon_one_goal_upper = 0;
    return p;
}

extern "C" int jepa_hjepa_plan_cost(jepa_context * ctx, int level, const float * state, const jepa_hjepa_goal * goal,
                                    const jepa_hjepa_level_plan * plan, const float * actions, int n_samples,
                                    int horizon, float * costs, float * grad) try {
    if (!ctx || !state || !goal || !actions || !costs || n_samples < 1) return -1;
    std::shared_ptr<plan_model> pm = plan_model_of(ctx, "jepa_hjepa_plan_cost");
    if (!pm) return -1;
    const cost_spec cs = spec_from(level, horizon, state, goal, plan);
    if (!check_spec(*pm, cs, "jepa_hjepa_plan_cost")) return -1;
    batch_cost(*pm, cs, actions, n_samples, costs, grad, ctx->n_threads);
    return 0;
} JEPA_API_CATCH(-1)

extern "C" int jepa_hjepa_solve(jepa_context * ctx, int level, const float * state, const jepa_hjepa_goal * goal,
                                const jepa_hjepa_level_plan * plan, jepa_randn_fn randn, void * randn_user,
                                float * actions, float * states, float * cost, int * iters) try {
    if (!ctx || !state || !goal || !plan || !actions) return -1;
    std::shared_ptr<plan_model> pm = plan_model_of(ctx, "jepa_hjepa_solve");
    if (!pm) return -1;
    const cost_spec cs = spec_from(level, plan->horizon, state, goal, plan);
    if (!check_spec(*pm, cs, "jepa_hjepa_solve")) return -1;
    if (plan->n_samples < 1 || plan->n_steps < 0) {
        jepa_log("jepa: jepa_hjepa_solve: n_samples %d and n_steps %d have to be >= 1 and >= 0\n", plan->n_samples, plan->n_steps);
        return -1;
    }
    noise_source ns = make_noise(randn, randn_user, 0x4a455041ull + (uint64_t) level);
    const solve_out r = solve_level(*pm, cs, *plan, ns, ctx->n_threads);
    memcpy(actions, r.actions.data(), r.actions.size() * sizeof(float));
    if (states) memcpy(states, r.states.data(), r.states.size() * sizeof(float));
    if (cost) *cost = r.cost;
    if (iters) *iters = r.iters;
    return 0;
} JEPA_API_CATCH(-1)

extern "C" int jepa_hjepa_horizons(const jepa_model * model, const jepa_hjepa_level_plan * levels, int n_levels,
                                   int replanning_interval, int eval_budget, int steps_taken, int * horizons) try {
    if (!model || !levels || !horizons || !model->hp.hjepa.present) return -1;
    if (n_levels != (int) model->hp.hjepa.levels.size() || replanning_interval < 1 || eval_budget < 1 || steps_taken < 0) {
        jepa_log("jepa: jepa_hjepa_horizons: need one plan per level (%zu), a positive replanning interval and budget, "
                 "and steps_taken >= 0\n", model->hp.hjepa.levels.size());
        return -1;
    }
    const int calls = (eval_budget + replanning_interval - 1) / replanning_interval;
    const int call = steps_taken / replanning_interval;
    if (call >= calls) {
        jepa_log("jepa: jepa_hjepa_horizons: step %d is past the evaluation budget of %d\n", steps_taken, eval_budget);
        return -1;
    }
    std::vector<int> above;
    for (int lv = n_levels; lv >= 1; lv--) {
        const jepa_hjepa_level_plan & lp = levels[lv - 1];
        if (lp.horizon < 1) {
            jepa_log("jepa: jepa_hjepa_horizons: level %d has horizon %d\n", lv, lp.horizon);
            return -1;
        }
        std::vector<int> s;
        if (lv == n_levels) {
            s = decreasing_schedule(calls, lp.horizon);
        } else {
            // hold the pre-decay horizon until the level above is down to one step, then decay
            const int pre = lp.pre_decay_horizon > 0 ? lp.pre_decay_horizon : model->hp.hjepa.levels[(size_t) lv].stride;
            const auto one = std::find(above.begin(), above.end(), 1);
            if (one == above.end()) {
                s.assign((size_t) calls, pre);
            } else {
                const int tail_start = (int) (one - above.begin());
                s.assign((size_t) tail_start, pre);
                const std::vector<int> tail = decreasing_schedule(calls - tail_start, lp.horizon);
                s.insert(s.end(), tail.begin(), tail.end());
            }
        }
        horizons[lv - 1] = s[(size_t) call];
        above = std::move(s);
    }
    return 0;
} JEPA_API_CATCH(-1)

// HierarchicalSolver.solve: top-down, each planned level's first prediction(s) the goal of the next.
extern "C" int jepa_hjepa_plan(jepa_context * ctx, const float * const * states, const float * const * goals,
                               const jepa_hjepa_level_plan * levels, int n_levels, jepa_randn_fn randn,
                               void * randn_user, float * actions, jepa_hjepa_plan_info * info) try {
    if (!ctx || !states || !goals || !levels || !actions) return -1;
    std::shared_ptr<plan_model> pm = plan_model_of(ctx, "jepa_hjepa_plan");
    if (!pm) return -1;
    if (n_levels != (int) pm->levels.size()) {
        jepa_log("jepa: jepa_hjepa_plan: %d level plans for a model with %zu levels\n", n_levels, pm->levels.size());
        return -1;
    }
    for (int lv = 1; lv <= n_levels; lv++) {
        if (!states[lv - 1] || !goals[lv - 1]) {
            jepa_log("jepa: jepa_hjepa_plan: the current and goal state of level %d are missing\n", lv);
            return -1;
        }
        if (levels[lv - 1].n_samples < 1 || levels[lv - 1].n_steps < 0 || levels[lv - 1].num_subgoals < 1) {
            jepa_log("jepa: jepa_hjepa_plan: level %d: n_samples, n_steps and num_subgoals have to be >= 1, >= 0, >= 1\n", lv);
            return -1;
        }
    }
    if (info) *info = jepa_hjepa_plan_info{};

    solve_out upper;                 // the plan of the level above, when it planned
    bool have_upper = false;
    int skipped_goal_level = 0;      // highest skipped level whose space the next planned level is scored in
    bool upper_anchored = true;      // the level above aimed at the true goal with its last step
    std::vector<float> goal_buf, goal_act;
    for (int lv = n_levels; lv >= 1; lv--) {
        const jepa_hjepa_level_plan & lp = levels[lv - 1];
        if (lv > 1 && lp.horizon == 1) {
            // a one-step plan up here gives the level below no waypoint: skip it and pass the real goal down
            skipped_goal_level = lp.horizon_one_goal_upper ? (skipped_goal_level ? skipped_goal_level : lv) : 0;
            have_upper = false;
            continue;
        }
        cost_spec cs;
        cs.level = lv;
        cs.horizon = lp.horizon;
        cs.s0 = states[lv - 1];
        cs.cost_last_n = lp.cost_last_n;
        cs.intermediate_cost_weight = lp.intermediate_cost_weight;
        cs.action_cost_weight = lp.action_cost_weight;
        bool anchored;
        if (!have_upper) {
            cs.goal_level = skipped_goal_level ? skipped_goal_level : lv;
            cs.goal = goals[cs.goal_level - 1];
            cs.n_goal = 1;
            cs.dense = cs.goal_level > lv;
            anchored = true;
        } else {
            const level_w & up = pm->levels[(size_t) lv];
            const int Du = up.hp.embed_dim, Au = up.hp.action_dim;
            const int n_up = (int) upper.states.size() / Du;     // the upper level's states, its current one first
            const int n_sub = std::min(levels[lv].num_subgoals, n_up - 1);
            goal_buf.assign(upper.states.begin() + Du, upper.states.begin() + (std::ptrdiff_t) (1 + n_sub) * Du);
            goal_act.assign(upper.actions.begin(), upper.actions.begin() + (std::ptrdiff_t) n_sub * Au);
            anchored = false;
            if (1 + levels[lv].num_subgoals >= n_up && upper_anchored) {
                // the upper plan's last state should have reached its goal: aim at the goal itself
                memcpy(goal_buf.data() + (size_t) (n_sub - 1) * Du, goals[lv], (size_t) Du * sizeof(float));
                anchored = true;
            }
            cs.goal_level = lv + 1;
            cs.goal = goal_buf.data();
            cs.n_goal = n_sub;
            cs.goal_action = goal_act.data();
            if (n_sub > 1) {
                const int expected = (lp.horizon + up.hp.stride) / up.hp.stride - 1;
                if (n_sub != expected) {
                    jepa_log("jepa: jepa_hjepa_plan: level %d: %d subgoals from above, but horizon %d at stride %d "
                             "reaches %d states of level %d\n", lv, n_sub, lp.horizon, up.hp.stride, expected, lv + 1);
                    return -1;
                }
            }
        }
        if (!check_spec(*pm, cs, "jepa_hjepa_plan")) return -1;
        noise_source ns = make_noise(randn, randn_user, 0x4a455041ull + (uint64_t) lv);
        upper = solve_level(*pm, cs, lp, ns, ctx->n_threads);
        if (info && lv <= JEPA_HJEPA_MAX_PLAN_LEVELS) {
            info->planned[lv - 1] = 1;
            info->cost[lv - 1] = upper.cost;
            info->iters[lv - 1] = upper.iters;
            info->goal_level[lv - 1] = cs.goal_level;
        }
        upper_anchored = anchored;
        skipped_goal_level = 0;
        have_upper = true;
    }
    // level 1 always plans, so `upper` now holds its result
    memcpy(actions, upper.actions.data(), upper.actions.size() * sizeof(float));
    return 0;
} JEPA_API_CATCH(-1)
