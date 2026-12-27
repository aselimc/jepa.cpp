// sensor_msgs/Image -> the tightly packed RGB8 buffer the jepa preprocessing takes.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "sensor_msgs/msg/image.hpp"

namespace jepa_ros {

// Why `m` cannot be converted, or "" if it can.
inline std::string image_problem(const sensor_msgs::msg::Image & m) {
    const bool mono = m.encoding == "mono8";
    if (!mono && m.encoding != "rgb8" && m.encoding != "bgr8") {
        return "unsupported encoding '" + m.encoding + "' (rgb8, bgr8 and mono8 are)";
    }
    if (m.width == 0 || m.height == 0 || m.width > INT32_MAX || m.height > INT32_MAX) return "bad image size";
    if (m.step < (uint64_t) m.width * (mono ? 1 : 3)) return "step is smaller than a row of pixels";
    if (m.data.size() < (uint64_t) m.step * m.height) return "data is shorter than step * height";
    return "";
}

// Requires image_problem(m) == "".
inline std::vector<uint8_t> to_rgb(const sensor_msgs::msg::Image & m) {
    const size_t w = m.width, h = m.height;
    std::vector<uint8_t> out(w * h * 3);
    for (size_t y = 0; y < h; y++) {
        const uint8_t * src = m.data.data() + y * m.step;
        uint8_t * dst = out.data() + y * w * 3;
        if (m.encoding == "rgb8") {
            std::memcpy(dst, src, w * 3);
        } else if (m.encoding == "bgr8") {
            for (size_t x = 0; x < w * 3; x += 3) { dst[x] = src[x + 2]; dst[x + 1] = src[x + 1]; dst[x + 2] = src[x]; }
        } else {
            for (size_t x = 0; x < w; x++) std::memset(dst + x * 3, src[x], 3);
        }
    }
    return out;
}

}  // namespace jepa_ros
