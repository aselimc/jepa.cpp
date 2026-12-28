// jepa_encode: which encoder a family runs.

#include "models/encoder.h"
#include "core/api-guard.h"
#include "core/log.h"

int64_t jepa_token_grid(const jepa_model * model, int n_frames, int height, int width, int * gt, int * gh, int * gw) {
    // 0 is this function's "not encodable", and a non-positive extent is exactly that
    if (!model || n_frames < 1 || height < 1 || width < 1) return 0;
    switch (model->hp.family) {
        case JEPA_FAMILY_VJEPA:
            // V-JEPA v1 (sincos3d tables) has no encoder path yet — jepa_encode would refuse the
            // clip, so do not hand out a token count that promises otherwise.
            jepa_log("jepa: jepa_token_grid: family 'vjepa' (V-JEPA 1) is not implemented\n");
            return 0;
        case JEPA_FAMILY_VJEPA2:
        case JEPA_FAMILY_VJEPA2_1:
        case JEPA_FAMILY_LEVJEPA: {
            jepa_video_shape vs;
            if (!jepa_video_shape_for(model, n_frames, height, width, vs, false)) return 0;
            if (gt) *gt = vs.gt;
            if (gh) *gh = vs.gh;
            if (gw) *gw = vs.gw;
            return vs.n_rows();   // levjepa: the CLS row is part of the output
        }
        default: {
            const jepa_enc_hparams & e = model->hp.enc;
            if (e.patch_size <= 0 || height % e.patch_size || width % e.patch_size) return 0;
            if (gt) *gt = n_frames;
            if (gh) *gh = height / e.patch_size;
            if (gw) *gw = width / e.patch_size;
            return (int64_t) n_frames * ((int64_t) (height / e.patch_size) * (width / e.patch_size)
                                         + jepa_model_n_prefix_tokens(model));
        }
    }
}

// What both encode entry points require of the caller's shape before anything indexes with it.
static bool encode_input_ok(const jepa_model * m, const jepa_input * in) {
    if (in->n_chans != m->hp.enc.in_chans) {
        jepa_log("jepa: input has %d channels, model expects %d\n", in->n_chans, m->hp.enc.in_chans);
        return false;
    }
    if (in->n_batch < 1 || in->n_frames < 1 || in->height < 1 || in->width < 1) {
        jepa_log("jepa: bad input shape [%d, %d, %d, %d, %d]\n", in->n_batch, in->n_chans, in->n_frames, in->height, in->width);
        return false;
    }
    // These five numbers are the only description of in->data there is, so a product that does not
    // fit a size_t is a description no buffer can match — refuse it before anything indexes with it.
    const double n_elems = (double) in->n_batch * in->n_chans * in->n_frames * in->height * in->width;
    if (n_elems * sizeof(float) >= (double) SIZE_MAX) {
        jepa_log("jepa: input shape [%d, %d, %d, %d, %d] describes %.3g floats, which cannot be a buffer\n",
                 in->n_batch, in->n_chans, in->n_frames, in->height, in->width, n_elems);
        return false;
    }
    return true;
}

int jepa_encode(jepa_context * ctx, const jepa_input * in, jepa_output * out) try {
    if (!ctx || !in || !out || !in->data) return -1;
    const jepa_model * m = ctx->model;
    if (!encode_input_ok(m, in)) return -1;
    out->data = nullptr; out->n_tokens = 0; out->dim = 0;
    switch (m->hp.family) {
        case JEPA_FAMILY_IJEPA:
        case JEPA_FAMILY_HFVIT:
        case JEPA_FAMILY_LEWM:
        case JEPA_FAMILY_HJEPA:
            // every (batch, frame) slice is encoded independently, rows concatenated in that order;
            // up to jepa_context_max_batch() of them share one graph (the ggml batch dimension)
            return jepa_encode_image(ctx, in, out);
        case JEPA_FAMILY_VJEPA2:
        case JEPA_FAMILY_VJEPA2_1:
        case JEPA_FAMILY_LEVJEPA:
            // One graph per clip: tubelet patchify + 3-D RoPE over the whole T x H x W token grid.
            // n_batch > 1 loops here rather than sharing a graph, on purpose: batching buys the
            // fixed per-call cost, ~5 ms on the image models, which is under 1 % of a clip's
            // 908-9000 ms, while a batched clip graph would multiply the engine's largest arena.
            // The loop is bit-identical to n_batch separate calls (tests/test-batch --video).
            return jepa_encode_video(ctx, in, out);
        default:
            jepa_log("jepa: jepa_encode: family '%s' is not implemented\n", m->hp.family_str.c_str());
            return -1;
    }
} JEPA_API_CATCH(-1)

int jepa_encode_hier(jepa_context * ctx, const jepa_input * in, jepa_output * out) try {
    if (!ctx || !in || !out || !in->data) return -1;
    const jepa_model * m = ctx->model;
    if (m->hp.family != JEPA_FAMILY_VJEPA2_1 || jepa_model_n_hier(m) == 0) {
        jepa_log("jepa: jepa_encode_hier: '%s' (family %s) has no hierarchical outputs\n",
                 m->hp.name.c_str(), m->hp.family_str.c_str());
        return -1;
    }
    if (!encode_input_ok(m, in)) return -1;
    out->data = nullptr; out->n_tokens = 0; out->dim = 0;
    return jepa_encode_video(ctx, in, out, /*hier=*/true);
} JEPA_API_CATCH(-1)
