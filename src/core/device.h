// Compute devices of the ggml backend registry (docs/architecture.md "GPU backend").
#pragma once

#include "ggml-backend.h"

#include <vector>

// GPU devices of the ggml backend registry, in registry order (device 0 = the first GPU). Loads
// the registry on first use; the list is empty for a build without a GPU backend.
const std::vector<ggml_backend_dev_t> & jepa_gpu_devices();
// The ggml device for `device` (-1 -> the CPU device). Logs and returns null when out of range.
ggml_backend_dev_t jepa_device_get(int device);
// $JEPA_DEVICE parsed: "cpu" | "cuda:N" | "gpu:N" | "N". -1 when unset or unparseable.
int jepa_device_from_env(void);
