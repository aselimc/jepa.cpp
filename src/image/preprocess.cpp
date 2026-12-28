// Pixels to model input: resize (src/image/resize.cpp), centre crop (top = (H-c)/2, left = (W-c)/2),
// mean/std normalisation, in the CTHW layout jepa_encode reads.

#include "core/api-guard.h"
#include "core/log.h"
#include "core/model.h"
#include "core/output.h"
#include "image/resize.h"
#include "jepa.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

jepa_preprocess_params jepa_preprocess_default_params(const jepa_model * model) try {
    jepa_preprocess_params p;
    // A null model would otherwise be a null dereference; the library's own defaults are a
    // well-defined answer and the preprocessing entry points check the struct they are given anyway.
    static const jepa_pre_hparams fallback;
    const jepa_pre_hparams & h = model ? model->hp.pre : fallback;
    for (int i = 0; i < 3; i++) { p.mean[i] = h.mean[i]; p.std[i] = h.std[i]; }
    p.resize_short = h.resize_short;
    p.crop = h.crop;
    p.resample = h.resample == "bicubic" ? JEPA_RESAMPLE_BICUBIC : JEPA_RESAMPLE_BILINEAR;
    p.resize_mode = h.resize_mode == "squash" ? JEPA_RESIZE_SQUASH : JEPA_RESIZE_SHORTEST_EDGE;
    p.rescale = h.rescale;
    p.fused_norm = true;
    return p;
} JEPA_API_CATCH(jepa_preprocess_params{})

// The intermediate the shortest-edge resize goes through is `resize_short` on the short side and
// resize_short * long/short on the other, so a 16384x1 image (stb decodes up to 2^24 per axis) asks
// for a 224 x 3.6 M buffer — 2.5 GiB — from a 48 KB file. That is the whole aspect-ratio class, and
// the cap below is what turns it into a refusal. 64 megapixels is 25x the largest sane input
// (8000x8000) and 260x a 224-crop model's own working set.
#define JEPA_MAX_RESIZE_PIXELS (64ll * 1024 * 1024)

// Resize + centre crop one HWC RGB frame to crop x crop (uint8), following the transformers torchvision backend.
// Returns false when the geometry is not something this pipeline can carry out.
static bool resize_crop_u8(const jepa_preprocess_params * p, const uint8_t * rgb, int h, int w, std::vector<uint8_t> & out, int * out_size) {
    if (p->resize_short <= 0) {
        jepa_log("jepa: preprocess: resize_short is %d — nothing to resize to\n", p->resize_short);
        return false;
    }
    int64_t rh64, rw64;
    if (p->resize_mode == JEPA_RESIZE_SQUASH) {
        rh64 = rw64 = p->resize_short;
    } else if (w <= h) {
        rw64 = p->resize_short;
        rh64 = (int64_t) p->resize_short * h / w;
    } else {
        rh64 = p->resize_short;
        rw64 = (int64_t) p->resize_short * w / h;
    }
    if (rh64 < 1) rh64 = 1;
    if (rw64 < 1) rw64 = 1;
    if (rh64 * rw64 > JEPA_MAX_RESIZE_PIXELS) {
        jepa_log("jepa: preprocess: %dx%d at shortest edge %d resizes to %lldx%lld = %.1f megapixels, "
                 "over the %lld-megapixel limit — the aspect ratio, not the input size, is what makes "
                 "this buffer large\n", h, w, p->resize_short, (long long) rh64, (long long) rw64,
                 (double) (rh64 * rw64) / (1024.0 * 1024.0), (long long) (JEPA_MAX_RESIZE_PIXELS >> 20));
        return false;
    }
    const int rh = (int) rh64, rw = (int) rw64;
    std::vector<uint8_t> resized((size_t) rh * rw * 3);
    jepa_resize_antialias(rgb, h, w, 3, resized.data(), rh, rw, p->resample);

    const int crop = p->crop > 0 ? p->crop : std::min(rh, rw);
    const uint8_t * cur = resized.data();
    int ch = rh, cw = rw;
    std::vector<uint8_t> padded;
    if (crop > ch || crop > cw) {
        // torchvision center_crop pads with zeros when the image is smaller than the crop
        const int pl = crop > cw ? (crop - cw) / 2 : 0, pt = crop > ch ? (crop - ch) / 2 : 0;
        const int nw = std::max(crop, cw), nh = std::max(crop, ch);
        padded.assign((size_t) nh * nw * 3, 0);
        for (int y = 0; y < ch; y++) memcpy(padded.data() + ((size_t) (y + pt) * nw + pl) * 3, cur + (size_t) y * cw * 3, (size_t) cw * 3);
        cur = padded.data(); ch = nh; cw = nw;
    }
    const int top = (ch - crop) / 2, left = (cw - crop) / 2;
    out.resize((size_t) crop * crop * 3);
    for (int y = 0; y < crop; y++) {
        memcpy(out.data() + (size_t) y * crop * 3, cur + ((size_t) (top + y) * cw + left) * 3, (size_t) crop * 3);
    }
    *out_size = crop;
    return true;
}

float * jepa_preprocess_frames_rgb_ex(const jepa_preprocess_params * p, const uint8_t * const * frames, int n_frames, int h, int w, int * out_h, int * out_w) try {
    if (!p || !frames || n_frames <= 0 || h <= 0 || w <= 0) return nullptr;
    // The explicit-parameter entry points take this struct from the caller, so it gets the same
    // checks jepa_hparams_from_gguf applies to jepa.pre.*: a zero std divides every pixel by zero.
    if ((double) h * w * 3 >= (double) SIZE_MAX) {
        jepa_log("jepa: preprocess: a %dx%d RGB frame cannot be a buffer\n", h, w);
        return nullptr;
    }
    for (int c = 0; c < 3; c++) {
        if (!(p->std[c] > 1e-9f) || !(p->std[c] < 1e9f) || !(p->rescale > 0.0f)) {
            jepa_log("jepa: preprocess: std[%d] = %g and rescale = %g must be finite and non-zero\n",
                     c, (double) p->std[c], (double) p->rescale);
            return nullptr;
        }
    }
    // Invert the (float32) rescale factor the way the HF processors do in double: 1/0.00392156862745098
    // = 255.00000000000003 -> 255.0f. Snap to the nearest integer so that float32(1/255) round-trips.
    double invd = 1.0 / (double) p->rescale;
    if (std::fabs(invd - std::nearbyint(invd)) < 1e-3 * std::fabs(invd)) invd = std::nearbyint(invd);
    const float inv = (float) invd;   // 255
    float ms[3], ss[3];
    for (int c = 0; c < 3; c++) {
        if (p->fused_norm) { ms[c] = p->mean[c] * inv; ss[c] = p->std[c] * inv; }
        else               { ms[c] = p->mean[c];       ss[c] = p->std[c]; }
    }
    jepa_malloc_ptr<float> out;
    int crop = 0;
    std::vector<uint8_t> u8;
    for (int t = 0; t < n_frames; t++) {
        int sz = 0;
        if (!frames[t] || !resize_crop_u8(p, frames[t], h, w, u8, &sz) || sz <= 0) return nullptr;
        if (!out) {
            crop = sz;
            if ((double) 3 * n_frames * crop * crop * sizeof(float) >= (double) SIZE_MAX) {
                jepa_log("jepa: preprocess: %d frames of %dx%d floats do not fit in memory\n", n_frames, crop, crop);
                return nullptr;
            }
            out.reset((float *) malloc((size_t) 3 * n_frames * crop * crop * sizeof(float)));
            if (!out) return nullptr;
        }
        const size_t plane = (size_t) crop * crop;
        for (int c = 0; c < 3; c++) {
            float * dst = out.get() + ((size_t) c * n_frames + t) * plane;
            const uint8_t * src = u8.data() + c;
            if (p->fused_norm) {
                for (size_t i = 0; i < plane; i++) dst[i] = ((float) src[i * 3] - ms[c]) / ss[c];
            } else {
                for (size_t i = 0; i < plane; i++) dst[i] = ((float) src[i * 3] / inv - ms[c]) / ss[c];
            }
        }
    }
    if (out_h) *out_h = crop;
    if (out_w) *out_w = crop;
    return out.release();
} JEPA_API_CATCH(nullptr)

float * jepa_preprocess_image_rgb_ex(const jepa_preprocess_params * p, const uint8_t * rgb, int h, int w, int * out_h, int * out_w) {
    const uint8_t * frames[1] = { rgb };
    return jepa_preprocess_frames_rgb_ex(p, frames, 1, h, w, out_h, out_w);
}

float * jepa_preprocess_frames_rgb(const jepa_model * model, const uint8_t * const * frames, int n_frames, int h, int w, int * out_h, int * out_w) {
    const jepa_preprocess_params p = jepa_preprocess_default_params(model);
    return jepa_preprocess_frames_rgb_ex(&p, frames, n_frames, h, w, out_h, out_w);
}

float * jepa_preprocess_image_rgb(const jepa_model * model, const uint8_t * rgb, int h, int w, int * out_h, int * out_w) {
    const jepa_preprocess_params p = jepa_preprocess_default_params(model);
    return jepa_preprocess_image_rgb_ex(&p, rgb, h, w, out_h, out_w);
}

float * jepa_preprocess_image_file(const jepa_model * model, const char * path, int * out_h, int * out_w) {
    int h = 0, w = 0;
    const jepa_malloc_ptr<uint8_t> rgb(jepa_load_image_rgb(path, &h, &w));
    if (!rgb) return nullptr;
    return jepa_preprocess_image_rgb(model, rgb.get(), h, w, out_h, out_w);
}
