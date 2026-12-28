// The encoders: image ViTs, and the video ViTs with 3-D RoPE.
#pragma once

#include "core/context.h"
#include "graph/builders.h"
#include "graph/rope3d.h"
#include "jepa.h"

#include <cstdint>
#include <vector>

// Rearrange one normalized CTHW image/clip (C-major) into patch rows [N, C*T_p*P*P]
// (token order t-major, then h, then w; inner order c, t, py, px). Returns N = gt*gh*gw and the grid.
// H and W must be multiples of P and T of tubelet (extra rows/cols are dropped like a conv would).
int64_t jepa_patchify(const float * cthw, int C, int T, int H, int W, int patch, int tubelet,
                      std::vector<float> & rows, int * gt, int * gh, int * gw);

// Build the encoder graph for B images of `n_patches` patch rows already uploaded to `inp`
// ([C*P*P, n_patches, B] F32, B = inp->ne[2]). Returns the [D, n_tokens, B] output tensor (after
// enc.norm) — contiguous, so its rows are the B items' token blocks back to back.
// Only the ijepa / hfvit / lewm image families are handled here; video builders live elsewhere.
ggml_tensor * jepa_build_encoder_image(jepa_context * ctx, ggml_tensor * inp, int gh, int gw);

// How one input shape maps onto the encoder: which patch embedding runs, the tubelet depth and the
// resulting token grid (T-major, then h, then w). Filled by jepa_video_shape_for().
struct jepa_video_shape {
    int  tubelet = 1;
    int  gt = 0, gh = 0, gw = 0;
    bool image_path = false;      // V-JEPA 2.1 patch_embed_img + img modality vector (n_frames == 1)
    int  n_prefix = 0;            // CLS rows prepended to the patch tokens (levjepa: 1)
    int64_t n_tokens = 0;         // PATCH tokens only, i.e. gt*gh*gw -- the RoPE grid
    int64_t patch_dim = 0;        // C * tubelet * patch * patch (row width fed to the patch embed)

    int64_t n_rows() const { return n_tokens + n_prefix; }   // rows of the encoder output
};

// Resolve the shape for `n_frames` x `height` x `width`; returns false if it is not encodable, and
// explains why on stderr when `log` is set (probes such as jepa_token_grid pass false).
bool jepa_video_shape_for(const jepa_model * m, int n_frames, int height, int width, jepa_video_shape & vs, bool log);

// 3-D RoPE parameters of the encoder at this token grid (variant / interpolation from the hparams).
jepa_rope3d_params jepa_encoder_rope_params(const jepa_model * m, int gt, int gh, int gw);

// Build the video encoder graph for one clip: `inp` [patch_dim, n_tokens] F32 patch rows, `cos_t` /
// `sin_t` the RoPE tables as graph inputs [head_dim, 1, n_tokens] F32 (jepa_rope3d_tables).
// Returns the [D, n_tokens] output tensor (after enc.norm == norms_block[-1] for 2.1), or with
// `hier` the [n_hier * D, n_tokens] concatenation of every jepa.enc.hier_layers level, each through
// its own enc.hier_norm.{k}.
ggml_tensor * jepa_build_encoder_video(jepa_context * ctx, ggml_tensor * inp,
                                       ggml_tensor * cos_t, ggml_tensor * sin_t, bool image_path,
                                       ggml_tensor * mask, bool hier = false);

// Host side of jepa.enc.attn_mode == "block_causal" (levjepa): the additive [N, N] F16 attention
// mask for `n_prefix` prefix rows followed by gt*gh*gw patch tokens in T-major order, 0 where the
// key is visible and -INFINITY where it is not. A patch query sees a patch key iff their frame ids
// satisfy frame(q) >= frame(k); the prefix rows see everything and the prefix columns are closed to
// every patch query (the CLS is a read-only sink). Rows are the queries, i.e. element [i*N + j] is
// "query i attends key j" -- the layout ggml_flash_attn_ext and ggml_soft_max_ext both read.
void jepa_block_causal_mask_f16(int gt, int gh, int gw, int n_prefix, std::vector<ggml_fp16_t> & out);

// What every block of the encoder (and of the attentive-pool head) is built with.
jepa_block_opts jepa_encoder_block_opts(const jepa_context * ctx);
// Estimated activation bytes of a graph over `n` items of `n_tokens` tokens.
size_t jepa_encoder_graph_bytes(const jepa_model * m, int64_t n, int64_t n_tokens);

// jepa_encode for one family of encoders; the input has been checked. 0 on success.
int jepa_encode_image(jepa_context * ctx, const jepa_input * in, jepa_output * out);
int jepa_encode_video(jepa_context * ctx, const jepa_input * in, jepa_output * out, bool hier = false);
