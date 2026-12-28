// The uint8 antialiased resize: a faithful port of what
// torchvision.transforms.v2.functional.resize(antialias=True) runs on CPU (PyTorch
// aten/src/ATen/native/cpu/UpSampleKernel.cpp, `upsample_avx_bilinear_bicubic_uint8`, itself a port of
// Pillow's ImagingResample):
//   * separable: horizontal pass first, rounded to uint8, then vertical pass;
//   * filter support scaled by the downscale factor (triangle for bilinear, Keys cubic a=-0.5 for bicubic);
//   * weights computed in double, normalised, then quantised to int16 with a per-pass precision chosen so
//     that the largest weight fits 15 bits; accumulation in int32 with a rounding offset of 1<<(prec-1);
//   * output = clamp(acc >> prec, 0, 255).

#include "image/resize.h"
#include "core/api-guard.h"
#include "core/log.h"
#include "jepa.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

double filter_linear(double x) {
    x = std::fabs(x);
    return x < 1.0 ? 1.0 - x : 0.0;
}

double filter_cubic(double x) {
    // PyTorch cubic_convolution1 / cubic_convolution2 with A = -0.5 (same op order)
    const double A = -0.5;
    x = std::fabs(x);
    if (x < 1.0) return ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    if (x < 2.0) return ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    return 0.0;
}

struct aa_table {
    int ksize = 0;       // weights per output position
    int precision = 0;   // fixed-point bits
    std::vector<int>     xmin, xsize;
    std::vector<int16_t> k;
};

aa_table compute_aa_table(int in_size, int out_size, int resample) {
    // out_size 0 would make `scale` infinite and `(int) ceil(support)` undefined; callers check, so
    // this only closes the door.
    if (in_size <= 0 || out_size <= 0) return aa_table{};
    const int interp_size = resample == JEPA_RESAMPLE_BICUBIC ? 4 : 2;
    double (*filter)(double) = resample == JEPA_RESAMPLE_BICUBIC ? filter_cubic : filter_linear;
    const double scale = (double) in_size / (double) out_size;
    const double support = scale >= 1.0 ? (interp_size * 0.5) * scale : interp_size * 0.5;
    const int max_interp = (int) std::ceil(support) * 2 + 1;

    aa_table t;
    t.ksize = max_interp;
    t.xmin.assign(out_size, 0);
    t.xsize.assign(out_size, 0);
    std::vector<double> w((size_t) out_size * max_interp, 0.0);
    double wt_max = 0.0;
    for (int i = 0; i < out_size; i++) {
        const double center = scale * (i + 0.5);
        const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
        int64_t xmin = std::max((int64_t) (center - support + 0.5), (int64_t) 0);
        int64_t xsize = std::min((int64_t) (center + support + 0.5), (int64_t) in_size) - xmin;
        xsize = std::min(std::max(xsize, (int64_t) 0), (int64_t) max_interp);
        double * wp = w.data() + (size_t) i * max_interp;
        double total = 0.0;
        for (int64_t j = 0; j < xsize; j++) {
            const double v = filter((j + xmin - center + 0.5) * invscale);
            wp[j] = v;
            total += v;
        }
        if (total != 0.0) {
            for (int64_t j = 0; j < xsize; j++) {
                wp[j] /= total;
                wt_max = std::max(wt_max, wp[j]);
            }
        }
        t.xmin[i] = (int) xmin;
        t.xsize[i] = (int) xsize;
    }
    int prec = 0;
    for (prec = 0; prec < 22; prec++) {
        const int next_value = (int) (0.5 + wt_max * (double) (1 << (prec + 1)));
        if (next_value >= (1 << 15)) break;
    }
    t.precision = prec;
    t.k.assign(w.size(), 0);
    for (size_t j = 0; j < w.size(); j++) {
        const double v = w[j] * (double) (1 << prec);
        t.k[j] = (int16_t) (v < 0 ? (int) (-0.5 + v) : (int) (0.5 + v));
    }
    return t;
}

inline uint8_t clip8(int32_t acc, int prec) {
    const int32_t v = acc >> prec;
    return (uint8_t) (v < 0 ? 0 : (v > 255 ? 255 : v));
}

}  // namespace

void jepa_resize_antialias(const uint8_t * src, int h, int w, int c, uint8_t * dst, int out_h, int out_w, int resample) {
    if (h == out_h && w == out_w) {
        memcpy(dst, src, (size_t) h * w * c);
        return;
    }
    std::vector<uint8_t> tmp;
    const uint8_t * cur = src;
    int cur_w = w;
    if (out_w != w) {
        const aa_table t = compute_aa_table(w, out_w, resample);
        const int32_t init = t.precision > 0 ? (1 << (t.precision - 1)) : 0;
        uint8_t * out = out_h == h ? dst : (tmp.resize((size_t) h * out_w * c), tmp.data());
        for (int y = 0; y < h; y++) {
            const uint8_t * row = src + (size_t) y * w * c;
            uint8_t * orow = out + (size_t) y * out_w * c;
            for (int x = 0; x < out_w; x++) {
                const int xmin = t.xmin[x], xsize = t.xsize[x];
                const int16_t * kk = t.k.data() + (size_t) x * t.ksize;
                for (int ch = 0; ch < c; ch++) {
                    int32_t acc = init;
                    const uint8_t * p = row + (size_t) xmin * c + ch;
                    for (int j = 0; j < xsize; j++) acc += (int32_t) p[(size_t) j * c] * kk[j];
                    orow[(size_t) x * c + ch] = clip8(acc, t.precision);
                }
            }
        }
        if (out_h == h) return;
        cur = tmp.data();
        cur_w = out_w;
    }
    // vertical pass
    const aa_table t = compute_aa_table(h, out_h, resample);
    const int32_t init = t.precision > 0 ? (1 << (t.precision - 1)) : 0;
    std::vector<int32_t> acc((size_t) cur_w * c);
    for (int y = 0; y < out_h; y++) {
        const int ymin = t.xmin[y], ysize = t.xsize[y];
        const int16_t * kk = t.k.data() + (size_t) y * t.ksize;
        std::fill(acc.begin(), acc.end(), init);
        for (int j = 0; j < ysize; j++) {
            const uint8_t * row = cur + (size_t) (ymin + j) * cur_w * c;
            const int32_t kj = kk[j];
            for (size_t i = 0; i < acc.size(); i++) acc[i] += (int32_t) row[i] * kj;
        }
        uint8_t * orow = dst + (size_t) y * cur_w * c;
        for (size_t i = 0; i < acc.size(); i++) orow[i] = clip8(acc[i], t.precision);
    }
}

void jepa_resize_antialias_u8(const uint8_t * src, int h, int w, int c, uint8_t * dst, int out_h, int out_w, int resample) try {
    // Public entry point: a non-positive extent would turn into a huge size_t in the copies above.
    if (!src || !dst || h <= 0 || w <= 0 || c <= 0 || out_h <= 0 || out_w <= 0) {
        jepa_log("jepa: jepa_resize_antialias_u8: %dx%dx%d -> %dx%d is not a resize\n", h, w, c, out_h, out_w);
        return;
    }
    jepa_resize_antialias(src, h, w, c, dst, out_h, out_w, resample);
} JEPA_API_CATCH_VOID
