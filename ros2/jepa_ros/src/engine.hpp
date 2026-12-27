// The C API as the two nodes use it: a model and a context built from node parameters, errors as
// exceptions, outputs that free themselves.
#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "jepa.h"
#include "rclcpp/rclcpp.hpp"

namespace jepa_ros {

// Every parameter is read once, at start-up.
template <typename T>
T param(rclcpp::Node & node, const char * name, const T & def, const char * description) {
    rcl_interfaces::msg::ParameterDescriptor d;
    d.description = description;
    d.read_only = true;
    return node.declare_parameter<T>(name, def, d);
}

struct Output : jepa_output {
    Output() : jepa_output{} {}
    ~Output() { jepa_free(data); }
    Output(const Output &) = delete;
    Output & operator=(const Output &) = delete;
    std::vector<float> row(int64_t i = 0) const { return {data + i * dim, data + (i + 1) * dim}; }
};

inline void check(bool ok, const std::string & what) {
    if (ok) return;
    std::string why = jepa_error_text();
    while (!why.empty() && why.back() == '\n') why.pop_back();
    throw std::runtime_error(why.empty() ? what : what + ": " + why);
}

// A jepa_context belongs to one thread at a time: once a node's Worker runs, only its jobs may use
// ctx(). The model is immutable and free to read from anywhere.
class Engine {
public:
    explicit Engine(rclcpp::Node & node) {
        const auto path = param<std::string>(node, "model", "", "path of the GGUF file");
        const auto threads = param<int64_t>(node, "threads", 0, "CPU threads, 0 = all of them");
        jepa_model_params mp = jepa_model_default_params();
        const auto device = param<int64_t>(node, "device", mp.device, "-1 = CPU, N = the N-th GPU (CUDA builds)");
        if (path.empty()) throw std::invalid_argument("the parameter 'model' has to name a GGUF file");
        if (threads < 0 || threads > 1024) throw std::invalid_argument("'threads' has to be 0 .. 1024");
        if (device < -1 || device > 1024) throw std::invalid_argument("'device' has to be -1 or a GPU index");

        jepa_error_reset();
        mp.device = (int) device;
        model_.reset(jepa_model_load_ex(path.c_str(), &mp));
        check(model_ != nullptr, "cannot load " + path);
        jepa_context_params cp = jepa_context_default_params();
        cp.n_threads = (int) threads;
        ctx_.reset(jepa_context_new(model_.get(), cp));
        check(ctx_ != nullptr, "cannot create a context");
        RCLCPP_INFO(node.get_logger(), "%s (%s, %s) on %s, %d threads, jepa.cpp %s", jepa_model_name(model()),
                    jepa_model_family(model()), jepa_model_file_type_name(model()), jepa_model_device_name(model()),
                    jepa_context_n_threads(ctx()), jepa_version());
    }

    jepa_model * model() const { return model_.get(); }
    jepa_context * ctx() const { return ctx_.get(); }

    // Preprocess `frames` (RGB8, one size) as one clip and encode it.
    void encode(const std::vector<std::vector<uint8_t>> & frames, int h, int w, Output & out) const {
        std::vector<const uint8_t *> rows;
        for (const auto & f : frames) rows.push_back(f.data());
        jepa_input in{};
        in.n_batch = 1; in.n_chans = 3; in.n_frames = (int) rows.size();
        const std::unique_ptr<float, void (*)(void *)> pixels(
            jepa_preprocess_frames_rgb(model(), rows.data(), in.n_frames, h, w, &in.height, &in.width), jepa_free);
        check(pixels != nullptr, "preprocessing failed");
        in.data = pixels.get();
        check(jepa_encode(ctx(), &in, &out) == 0, "encoding failed");
    }

private:
    std::unique_ptr<jepa_model, decltype(&jepa_model_free)> model_{nullptr, jepa_model_free};
    std::unique_ptr<jepa_context, decltype(&jepa_context_free)> ctx_{nullptr, jepa_context_free};
};

}  // namespace jepa_ros
