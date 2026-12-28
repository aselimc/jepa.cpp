#include "core/device.h"
#include "core/api-guard.h"
#include "core/log.h"
#include "jepa.h"

#include <atomic>
#include <cctype>
#include <cstdlib>
#include <string>

// The registry API is backend-agnostic, so a Vulkan / Metal / ROCm build would light up here with
// no further change -- subject to that backend building at all: -DGGML_VULKAN=ON additionally needs
// glslc and the Vulkan/SPIRV headers at configure time. With GGML_BACKEND_DL off (our case) the backends register themselves at
// static-init time and ggml_backend_load_all() is a no-op; it is called anyway so a DL build works.
const std::vector<ggml_backend_dev_t> & jepa_gpu_devices() {
    static std::vector<ggml_backend_dev_t> devs = [] {
        ggml_backend_load_all();
        std::vector<ggml_backend_dev_t> v;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const enum ggml_backend_dev_type t = ggml_backend_dev_type(d);
            if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) v.push_back(d);
        }
        return v;
    }();
    return devs;
}

ggml_backend_dev_t jepa_device_get(int device) {
    if (device < 0) return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    const std::vector<ggml_backend_dev_t> & devs = jepa_gpu_devices();
    if (device >= (int) devs.size()) {
        if (devs.empty()) {
            jepa_log("jepa: no GPU device is available — this build has no GPU backend "
                     "(configure with -DJEPA_CUDA=ON) or no GPU was detected\n");
        } else {
            jepa_log("jepa: GPU device %d does not exist (%d available: 0..%d)\n",
                     device, (int) devs.size(), (int) devs.size() - 1);
        }
        return nullptr;
    }
    return devs[device];
}

int jepa_device_count(void) try {
    return (int) jepa_gpu_devices().size();
} JEPA_API_CATCH(0)

const char * jepa_device_name(int device) try {
    ggml_backend_dev_t d = jepa_device_get(device);
    return d ? ggml_backend_dev_name(d) : nullptr;
} JEPA_API_CATCH(nullptr)
const char * jepa_device_description(int device) try {
    ggml_backend_dev_t d = jepa_device_get(device);
    return d ? ggml_backend_dev_description(d) : nullptr;
} JEPA_API_CATCH(nullptr)
void jepa_device_memory(int device, size_t * free_bytes, size_t * total_bytes) try {
    size_t f = 0, t = 0;
    ggml_backend_dev_t d = jepa_device_get(device);
    if (d) ggml_backend_dev_memory(d, &f, &t);
    if (free_bytes)  *free_bytes  = f;
    if (total_bytes) *total_bytes = t;
} JEPA_API_CATCH_VOID

// $JEPA_DEVICE: "cpu" | "cuda:N" | "gpu:N" | "N" (bare index). Anything else is reported and
// ignored, so a typo degrades to the CPU with a message rather than silently.
int jepa_device_from_env(void) try {
    const char * s = getenv("JEPA_DEVICE");
    if (!s || !*s) return -1;
    std::string v(s);
    for (char & c : v) c = (char) tolower((unsigned char) c);
    if (v == "cpu") return -1;
    size_t p = v.find(':');
    std::string head = p == std::string::npos ? v : v.substr(0, p);
    std::string tail = p == std::string::npos ? "" : v.substr(p + 1);
    if (head == "cuda" || head == "gpu") {
        const int n = tail.empty() ? 0 : atoi(tail.c_str());
        return n >= 0 ? n : -1;
    }
    if (p == std::string::npos && !v.empty() && v.find_first_not_of("0123456789") == std::string::npos) {
        return atoi(v.c_str());
    }
    // One-shot, and any number of threads may reach it at once (the parser runs once per model and
    // once per context). exchange() makes "have I said this already?" one atomic step, so the line
    // is emitted exactly once and there is no data race for TSAN to find — docs/architecture.md
    // "Robustness".
    static std::atomic<bool> warned_device{false};
    if (!warned_device.exchange(true)) {
        jepa_log("jepa: ignoring JEPA_DEVICE='%s' (expected cpu, cuda:N, gpu:N or a bare device index)\n", s);
    }
    return -1;
} JEPA_API_CATCH(-1)
