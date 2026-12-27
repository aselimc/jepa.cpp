// The H-JEPA planner as a service. It returns proposed actions to the caller; it has no publisher
// for them, on purpose (see jepa_msgs/srv/Plan.srv for what the values are and are not).
#include <cmath>
#include <limits>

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
        const auto samples = param<int64_t>(*this, "samples", 100, "candidate plans per level");
        const auto iterations = param<int64_t>(*this, "iterations", 90, "gradient iterations per level at most");
        if (samples < 1 || samples > 100000) throw std::invalid_argument("'samples' has to be 1 .. 100000");
        if (iterations < 0 || iterations > 100000) throw std::invalid_argument("'iterations' has to be 0 .. 100000");
        samples_ = (int) samples;
        iterations_ = (int) iterations;
        if (jepa_hjepa_n_levels(engine_.model()) < 1) {
            throw std::invalid_argument(std::string("not an H-JEPA model (family ") + jepa_model_family(engine_.model()) + ")");
        }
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
        std::vector<jepa_hjepa_level_plan> levels((size_t) n, jepa_hjepa_level_plan_default());
        for (int k = 0; k < n; k++) {   // the defaults of tools/jepa-plan.cpp
            jepa_hjepa_level_plan & p = levels[(size_t) k];
            p.horizon = !req.horizons.empty() ? req.horizons[(size_t) k]
                      : n == 1 ? 4 : k == n - 1 ? 3 : 2 * jepa_hjepa_stride(m, k + 2);
            if (p.horizon < 1 || p.horizon > 1000) throw std::invalid_argument("a horizon has to be 1 .. 1000");
            p.n_samples = samples_;
            p.n_steps = iterations_;
            p.horizon_one_goal_upper = k > 0;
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
    int samples_ = 0, iterations_ = 0;
    std::mutex send_mutex_;
    rclcpp::Service<Plan>::SharedPtr srv_;
    Worker worker_;   // last: joined before anything its job uses goes away
};

}  // namespace jepa_ros

RCLCPP_COMPONENTS_REGISTER_NODE(jepa_ros::PlannerNode)
