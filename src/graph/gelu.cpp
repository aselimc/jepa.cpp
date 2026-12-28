#include "graph/gelu.h"

#include <algorithm>
#include <cmath>
#include <cstring>

// ggml_gelu_erf calls erff once per element, which was 11-20 % of a small encoder's CPU time.
// The loop below has no call and no branch, so the compiler vectorises it for whatever the build
// targets. CMakeLists.txt compiles this file with contraction off: an element then has the same
// bits in the vector body and in the scalar remainder, whatever the number of threads.
void jepa_gelu_erf(int64_t n, const float * x, float * y) {
    for (int64_t i = 0; i < n; i++) {
        const float a = x[i] * 0.70710678118654752f;
        const float s = a * a;

        // |a| <= 0.9277: erf(a) = a + a * P(a^2)
        float p = -5.96761703e-4f;
        p = p * s + 4.99119423e-3f;
        p = p * s - 2.67681349e-2f;
        p = p * s + 1.12819925e-1f;
        p = p * s - 3.76125336e-1f;
        p = p * s + 1.28379166e-1f;
        const float small = p * a + a;

        // above: erf(|a|) = 1 - exp(Q(|a|)), which rounds to 1 from |a| = 4 on. A NaN stays one.
        const float abs_a = std::fabs(a);
        const float t = abs_a > 4.0f ? 4.0f : abs_a;
        float q = -1.72853470e-5f;
        q = q * t + 3.83197126e-4f;
        q = q * t - 3.88396438e-3f;
        q = q * t + 2.42546219e-2f;
        q = q * t - 1.06777877e-1f;
        q = q * t - 6.34846687e-1f;
        q = q * t - 1.28717512e-1f;
        q = q * t - t;

        // exp(q) = 2^k * exp(r), |r| <= ln(2) / 2; adding 1.5 * 2^23 leaves k in the low bits
        const float shifted = q * 1.44269504f + 12582912.0f;
        const float k = shifted - 12582912.0f;
        const float r = (q - k * 0.693359375f) + k * 2.12194440e-4f;
        float e = 1.3888889e-3f;
        e = e * r + 8.3333333e-3f;
        e = e * r + 4.1666667e-2f;
        e = e * r + 1.6666667e-1f;
        e = e * r + 0.5f;
        e = e * r + 1.0f;
        e = e * r + 1.0f;
        uint32_t bits;
        std::memcpy(&bits, &shifted, sizeof bits);
        bits = (bits << 23) + 0x3f800000u;
        float two_k;
        std::memcpy(&two_k, &bits, sizeof two_k);
        const float large = std::copysign(1.0f - e * two_k, a);

        y[i] = 0.5f * x[i] * (1.0f + (abs_a > 0.927734375f ? large : small));
    }
}

static void gelu_task(ggml_tensor * dst, const ggml_tensor * src, int ith, int nth, void * /*userdata*/) {
    // Whole cache lines per thread, and by element rather than by row: a head or a world model has
    // fewer rows than threads.
    const int64_t n     = ggml_nelements(dst);
    const int64_t chunk = ((n + nth - 1) / nth + 15) / 16 * 16;
    const int64_t begin = std::min(n, chunk * ith);
    const int64_t end   = std::min(n, begin + chunk);
    jepa_gelu_erf(end - begin, (const float *) src->data + begin, (float *) dst->data + begin);
}

ggml_tensor * jepa_build_gelu_erf_cpu(ggml_context * ctx, ggml_tensor * x) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    return ggml_map_custom1_inplace(ctx, x, gelu_task, GGML_N_TASKS_MAX, nullptr);
}
