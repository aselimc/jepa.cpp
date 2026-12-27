// sensor_msgs/Image in, jepa_msgs/Feature out.
#include <algorithm>
#include <chrono>
#include <deque>

#include "engine.hpp"
#include "image.hpp"
#include "jepa_msgs/msg/feature.hpp"
#include "rclcpp_components/register_node_macro.hpp"
#include "worker.hpp"

namespace jepa_ros {

using jepa_msgs::msg::Feature;
using sensor_msgs::msg::Image;

class EmbedNode : public rclcpp::Node {
public:
    explicit EmbedNode(const rclcpp::NodeOptions & options) : Node("jepa_embed", options), engine_(*this) {
        const jepa_model * m = engine_.model();
        pooling_ = param<std::string>(*this, "pooling", "", "mean | cls | lewm; empty = cls if the model has one, else mean");
        const auto frames = param<int64_t>(*this, "frames", 1, "video models: encode the last N accepted images as a clip");
        const auto max_rate = param<double>(*this, "max_rate", 10.0, "images accepted per second at most, 0 = no limit");

        if (pooling_.empty()) pooling_ = jepa_model_has_cls(m) ? "cls" : "mean";
        if (pooling_ != "mean" && pooling_ != "cls" && pooling_ != "lewm") throw std::invalid_argument("unknown pooling '" + pooling_ + "'");
        if (pooling_ == "cls" && !jepa_model_has_cls(m)) throw std::invalid_argument("the model has no CLS token; use pooling 'mean'");
        if (pooling_ == "lewm" && !jepa_model_has_projector(m)) throw std::invalid_argument("the model has no projector for pooling 'lewm'");

        // An image model would encode the frames of a clip one by one, and LeVJEPA is trained on one clip length.
        const std::string family = jepa_model_family(m);
        const bool video = family == "vjepa2" || family == "vjepa2_1" || family == "levjepa";
        const int size = jepa_model_img_size(m);
        if (frames < 1 || frames > 1024 || (!video && frames != 1) ||
            (family == "levjepa" && frames != jepa_model_n_frames(m)) ||
            jepa_token_grid(m, (int) frames, size, size, nullptr, nullptr, nullptr) == 0) {
            throw std::invalid_argument("'frames' = " + std::to_string(frames) + " does not fit this model (family " + family +
                                        ", tubelet " + std::to_string(jepa_model_tubelet_size(m)) + ", trained on " +
                                        std::to_string(jepa_model_n_frames(m)) + " frames)");
        }
        if (!(max_rate >= 0)) throw std::invalid_argument("'max_rate' has to be >= 0");
        n_frames_ = (size_t) frames;
        period_ = max_rate > 0 ? 1.0 / max_rate : 0.0;

        pub_ = create_publisher<Feature>("~/feature", 10);
        // Best effort, which receives from any publisher; the overrides let a parameter ask for reliable
        // delivery, which large images need on a system with small network buffers.
        rclcpp::SubscriptionOptions sub_options;
        sub_options.qos_overriding_options = rclcpp::QosOverridingOptions::with_default_policies();
        sub_ = create_subscription<Image>("image", rclcpp::SensorDataQoS().keep_last(1),
                                          [this](Image::ConstSharedPtr msg) { on_image(std::move(msg)); }, sub_options);
    }

private:
    void on_image(Image::ConstSharedPtr msg) {
        const std::string problem = image_problem(*msg);
        if (!problem.empty()) {
            RCLCPP_WARN_THROTTLE(get_logger(), clock_, 5000, "image ignored: %s", problem.c_str());
            return;
        }
        const double now = clock_.now().seconds();
        if (now < next_) return;
        next_ = std::max(next_ + period_, now);   // keeps the average rate when the camera's is no multiple of it

        if (!window_.empty() && (window_.back()->width != msg->width || window_.back()->height != msg->height)) window_.clear();
        window_.push_back(std::move(msg));
        if (window_.size() > n_frames_) window_.pop_front();
        if (window_.size() == n_frames_) worker_.replace([this, clip = window_] { embed(clip); });
    }

    // On the worker thread, the only user of engine_.ctx().
    void embed(const std::deque<Image::ConstSharedPtr> & clip) {
        try {
            jepa_error_reset();
            std::vector<std::vector<uint8_t>> frames;
            for (const auto & msg : clip) frames.push_back(to_rgb(*msg));
            Output tokens, pooled;
            engine_.encode(frames, (int) clip.back()->height, (int) clip.back()->width, tokens);
            const int rc = pooling_ == "mean" ? jepa_pool_mean(engine_.model(), &tokens, &pooled)
                         : pooling_ == "cls"  ? jepa_pool_cls(engine_.model(), &tokens, &pooled)
                                              : jepa_lewm_project(engine_.ctx(), &tokens, &pooled);
            check(rc == 0, "pooling failed");

            auto out = std::make_unique<Feature>();
            out->header = clip.back()->header;
            out->model = jepa_model_name(engine_.model());
            out->pooling = pooling_;
            out->data = pooled.row();
            pub_->publish(std::move(out));
        } catch (const std::exception & e) {
            RCLCPP_ERROR_THROTTLE(get_logger(), clock_, 5000, "%s", e.what());
        }
    }

    Engine engine_;
    std::string pooling_;
    size_t n_frames_ = 1;
    double period_ = 0, next_ = 0;
    rclcpp::Clock clock_{RCL_STEADY_TIME};   // not the node's: simulated time can stand still
    std::deque<Image::ConstSharedPtr> window_;
    rclcpp::Publisher<Feature>::SharedPtr pub_;
    rclcpp::Subscription<Image>::SharedPtr sub_;
    Worker worker_;   // last: joined before anything its job uses goes away
};

}  // namespace jepa_ros

RCLCPP_COMPONENTS_REGISTER_NODE(jepa_ros::EmbedNode)
