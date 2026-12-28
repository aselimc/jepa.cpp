// The erf GELU as a CPU graph node, vectorised.
#pragma once

#include "ggml.h"

#include <cstdint>

// y[i] = 0.5 * x[i] * (1 + erf(x[i] / sqrt(2))). y may be x.
void jepa_gelu_erf(int64_t n, const float * x, float * y);

// The same as a graph node that overwrites x, which nothing else may read: a contiguous F32 tensor,
// in a graph that runs on the CPU backend (a custom op has no kernel on any other).
ggml_tensor * jepa_build_gelu_erf_cpu(ggml_context * ctx, ggml_tensor * x);
