// The H-JEPA planner as a service. It returns proposed actions to the caller; it has no publisher
// for them, on purpose (see jepa_msgs/srv/Plan.srv for what the values are and are not).
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

#include "engine.hpp"
#include "image.hpp"
#include "jepa_msgs/srv/plan.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "worker.hpp"

namespace jepa_ros {

using jepa_msgs::srv::Plan;
using Levels = std::vector<std::vector<float>>;

class PlannerNode : public rclcpp::Node {
public:
    explicit PlannerNode(const rclcpp::NodeOptions & options) : Node("jepa_planner", options), engine_(*this) {
        const int n = jepa_hjepa_n_levels(engine_.model());
        if (n < 1) throw std::invalid_argument(std::string("not an H-JEPA model (family ") + jepa_model_family(engine_.model()) + ")");
        levels_.assign((size_t) n, jepa_hjepa_level_plan_default());
        const jepa_hjepa_level_plan def = levels_[0];
        per_level("horizons", 0, 0, 1000, "planning horizon in the level's own steps, 0 = the default of jepa-plan",
                  [](auto & p, double v) { p.horizon = (int) v; });
        per_level("pre_decay_horizons", 0, 0, 1000, "with a step budget: horizon until the level above is down to 1, 0 = its stride",
                  [](auto & p, double v) { p.pre_decay_horizon = (int) v; });
        per_level("samples", def.n_samples, 1, 100000, "candidate plans", [](auto & p, double v) { p.n_samples = (int) v; });
        per_level("iterations", def.n_steps, 0, 100000, "gradient iterations at most", [](auto & p, double v) { p.n_steps = (int) v; });
        per_level("cost_last_n", def.cost_last_n, 1, 1000, "how many of the last predicted states are scored",
                  [](auto & p, double v) { p.cost_last_n = (int) v; });
        per_level("learning_rate", def.lr, 0, 1e3, "step size of the optimiser", [](auto & p, double v) { p.lr = (float) v; });
        per_level("action_noise", def.action_noise, 0, 1e3, "noise added to the candidates after each iteration",
                  [](auto & p, double v) { p.action_noise = (float) v; });
        per_level("action_cost_weight", def.action_cost_weight, 0, 1e6, "weight of agreeing with the actions of the level above",
                  [](auto & p, double v) { p.action_cost_weight = (float) v; });
        const bool upper = param<bool>(*this, "goal_in_skipped_level", true,
                                       "below a skipped level, compare with the goal in that level's space (else in the planned level's own)");
        for (int k = 1; k < n; k++) levels_[(size_t) k].horizon_one_goal_upper = upper;
        // The answer is sent from the worker thread, so a plan of several seconds does not block the executor.
        srv_ = create_service<Plan>("~/plan", [this](std::shared_ptr<rmw_request_id_t> id, std::shared_ptr<Plan::Request> req) {
            if (!worker_.offer([this, id, req] { answer(id, *req); })) {
                Plan::Response busy;
                busy.message = "busy with another plan";
                send(*id, busy);
            }
        });
    }

private:
    // A parameter with one value per level, level 1 first; the last one counts for the levels above it.
    template <typename T, typename Set>
    void per_level(const char * name, T def, double lo, double hi, const char * description, Set set) {
        using Value = std::conditional_t<std::is_integral_v<T>, int64_t, double>;
        const auto v = param<std::vector<Value>>(*this, name, {(Value) def}, (std::string(description) + ", per level").c_str());
        if (v.empty() || v.size() > levels_.size()) throw std::invalid_argument("'" + std::string(name) + "' needs 1 to " + std::to_string(levels_.size()) + " values");
        for (size_t k = 0; k < levels_.size(); k++) {
            const double x = (double) v[std::min(k, v.size() - 1)];
            if (!(x >= lo && x <= hi)) throw std::invalid_argument("'" + std::string(name) + "' is out of range");
            set(levels_[k], x);
        }
    }

    void send(rmw_request_id_t & id, Plan::Response & res) {
        std::lock_guard<std::mutex> lock(send_mutex_);
        srv_->send_response(id, res);
    }

    // On the worker thread, the only user of engine_.ctx().
    void answer(const std::shared_ptr<rmw_request_id_t> & id, const Plan::Request & req) {
        Plan::Response res;
        try {
            jepa_error_reset();
            plan(req, res);
            res.success = true;
        } catch (const std::exception & e) {
            res = Plan::Response();
            res.message = e.what();
        }
        try {
            send(*id, res);
        } catch (const std::exception & e) {
            RCLCPP_ERROR(get_logger(), "cannot answer: %s", e.what());
        }
    }

    // The model's normalised proprioception; empty when it reads none.
    std::vector<float> proprio(const std::vector<float> & raw, const char * name, std::string & note) const {
        const int n = jepa_hjepa_proprio_dim(engine_.model());
        std::vector<float> z((size_t) n, 0.0f), mean(z), sd(z);
        if (raw.empty()) {
            if (n > 0) note += std::string(note.empty() ? "" : "; ") + name + " not given, training mean assumed";
            return z;
        }
        if ((int) raw.size() != n) {
            throw std::invalid_argument(std::string(name) + " has " + std::to_string(raw.size()) + " values, the model reads " + std::to_string(n));
        }
        if (jepa_hjepa_norm_stats(engine_.model(), "proprio", mean.data(), sd.data(), n) != n) {
            throw std::invalid_argument(std::string("the model carries no statistics to normalise ") + name);
        }
        for (size_t i = 0; i < z.size(); i++) {
            if (!std::isfinite(raw[i])) throw std::invalid_argument(std::string(name) + " is not finite");
            z[i] = (raw[i] - mean[i]) / sd[i];
        }
        return z;
    }

    // The state of one image at every level.
    Levels embed(const sensor_msgs::msg::Image & msg, const std::vector<float> & z_proprio, const char * name) const {
        const std::string problem = image_problem(msg);
        if (!problem.empty()) throw std::invalid_argument(std::string(name) + ": " + problem);
        Output tokens, state;
        engine_.encode({to_rgb(msg)}, (int) msg.height, (int) msg.width, tokens);
        check(jepa_hjepa_embed(engine_.ctx(), tokens.data, z_proprio.empty() ? nullptr : z_proprio.data(), 1, &state) == 0, "embedding failed");
        Levels out{state.row()};
        for (int level = 2; level <= jepa_hjepa_n_levels(engine_.model()); level++) {
            Output up;
            check(jepa_hjepa_lift(engine_.ctx(), level, out.back().data(), 1, &up) == 0, "lifting failed");
            out.push_back(up.row());
        }
        return out;
    }

    void plan(const Plan::Request & req, Plan::Response & res) const {
        const jepa_model * m = engine_.model();
        const int n = jepa_hjepa_n_levels(m);
        if (!req.horizons.empty() && (int) req.horizons.size() != n) {
            throw std::invalid_argument("horizons needs one value for each of the " + std::to_string(n) + " levels");
        }
        std::vector<jepa_hjepa_level_plan> levels = levels_;
        for (int k = 0; k < n; k++) {   // the defaults of tools/jepa-plan.cpp
            jepa_hjepa_level_plan & p = levels[(size_t) k];
            if (!req.horizons.empty()) p.horizon = req.horizons[(size_t) k];
            else if (p.horizon == 0) p.horizon = n == 1 ? 4 : k == n - 1 ? 3 : 2 * jepa_hjepa_stride(m, k + 2);
            if (p.horizon < 1 || p.horizon > 1000) throw std::invalid_argument("a horizon has to be 1 .. 1000");
        }
        res.planned_horizons.clear();
        for (const auto & p : levels) res.planned_horizons.push_back(p.horizon);
        if (req.step_budget > 0) {
            if (req.step_budget > 1000000 || req.replan_interval < 1 || req.replan_interval > req.step_budget || req.steps_taken >= req.step_budget) {
                throw std::invalid_argument("a step budget needs replan_interval >= 1 and steps_taken below the budget (1000000 at most)");
            }
            check(jepa_hjepa_horizons(m, levels.data(), n, (int) req.replan_interval, (int) req.step_budget, (int) req.steps_taken,
                                      res.planned_horizons.data()) == 0, "no horizon schedule");
            for (int k = 0; k < n; k++) levels[(size_t) k].horizon = res.planned_horizons[(size_t) k];
        }

        const Levels now = embed(req.observation, proprio(req.proprio, "proprio", res.message), "observation");
        const Levels goal = embed(req.goal, proprio(req.goal_proprio, "goal_proprio", res.message), "goal");
        std::vector<const float *> now_p, goal_p;
        for (const auto & s : now) now_p.push_back(s.data());
        for (const auto & s : goal) goal_p.push_back(s.data());

        const size_t steps = (size_t) levels[0].horizon, dim = (size_t) jepa_hjepa_action_dim(m, 1);
        std::vector<float> actions(steps * dim);
        jepa_hjepa_plan_info info{};
        check(jepa_hjepa_plan(engine_.ctx(), now_p.data(), goal_p.data(), levels.data(), n, nullptr, nullptr,
                              actions.data(), &info) == 0, "planning failed");
        for (const float a : actions) check(std::isfinite(a), "the plan is not finite");

        res.model = jepa_model_name(m);
        res.steps = (uint32_t) steps;
        res.action_dim = (uint32_t) dim;
        res.normalized_actions = actions;
        for (int k = 0; k < n && k < JEPA_HJEPA_MAX_PLAN_LEVELS; k++) {
            res.costs.push_back(info.planned[k] ? info.cost[k] : std::numeric_limits<float>::quiet_NaN());
        }

        const int raw = jepa_hjepa_raw_action_dim(m), skip = jepa_hjepa_frameskip(m);
        if (raw < 1 || skip < 1 || (size_t) raw * skip != dim) return;
        std::vector<float> mean((size_t) raw), sd(mean);
        if (jepa_hjepa_norm_stats(m, "action", mean.data(), sd.data(), raw) != raw) return;
        for (size_t i = 0; i < actions.size(); i++) actions[i] = actions[i] * sd[i % raw] + mean[i % raw];
        res.environment_steps = (uint32_t) (steps * skip);
        res.environment_action_dim = (uint32_t) raw;
        res.environment_actions = std::move(actions);
    }

    Engine engine_;
    std::vector<jepa_hjepa_level_plan> levels_;   // the parameters; a request may override the horizons
    std::mutex send_mutex_;
    rclcpp::Service<Plan>::SharedPtr srv_;
    Worker worker_;   // last: joined before anything its job uses goes away
};

}  // namespace jepa_ros

RCLCPP_COMPONENTS_REGISTER_NODE(jepa_ros::PlannerNode)
