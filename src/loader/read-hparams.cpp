// Hyperparameters out of GGUF metadata, every value checked before anything is sized by it.

#include "loader/loader.h"
#include "core/log.h"

#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <sstream>

namespace {

struct kv_reader {
    const gguf_context * gg;

    int64_t find(const char * key) const { return gguf_find_key(gg, key); }
    bool has(const char * key) const { return find(key) >= 0; }

    // integer of any width (u8..i64) -> int64
    bool get_int(const char * key, int64_t & out) const {
        int64_t id = find(key);
        if (id < 0) return false;
        switch (gguf_get_kv_type(gg, id)) {
            case GGUF_TYPE_UINT8:   out = gguf_get_val_u8(gg, id);  return true;
            case GGUF_TYPE_INT8:    out = gguf_get_val_i8(gg, id);  return true;
            case GGUF_TYPE_UINT16:  out = gguf_get_val_u16(gg, id); return true;
            case GGUF_TYPE_INT16:   out = gguf_get_val_i16(gg, id); return true;
            case GGUF_TYPE_UINT32:  out = gguf_get_val_u32(gg, id); return true;
            case GGUF_TYPE_INT32:   out = gguf_get_val_i32(gg, id); return true;
            case GGUF_TYPE_UINT64:  out = (int64_t) gguf_get_val_u64(gg, id); return true;
            case GGUF_TYPE_INT64:   out = gguf_get_val_i64(gg, id); return true;
            case GGUF_TYPE_BOOL:    out = gguf_get_val_bool(gg, id) ? 1 : 0; return true;
            default: return false;
        }
    }
    int geti(const char * key, int def) const { int64_t v; return get_int(key, v) ? (int) v : def; }
    bool getb(const char * key, bool def) const {
        int64_t id = find(key);
        if (id < 0) return def;
        if (gguf_get_kv_type(gg, id) == GGUF_TYPE_BOOL) return gguf_get_val_bool(gg, id);
        int64_t v; return get_int(key, v) ? v != 0 : def;
    }
    float getf(const char * key, float def) const {
        int64_t id = find(key);
        if (id < 0) return def;
        switch (gguf_get_kv_type(gg, id)) {
            case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(gg, id);
            case GGUF_TYPE_FLOAT64: return (float) gguf_get_val_f64(gg, id);
            default: { int64_t v; return get_int(key, v) ? (float) v : def; }
        }
    }
    std::string gets(const char * key, const std::string & def) const {
        int64_t id = find(key);
        if (id < 0 || gguf_get_kv_type(gg, id) != GGUF_TYPE_STRING) return def;
        return gguf_get_val_str(gg, id);
    }
    bool get_farr(const char * key, float * out, size_t n) const {
        int64_t id = find(key);
        if (id < 0 || gguf_get_kv_type(gg, id) != GGUF_TYPE_ARRAY) return false;
        if (gguf_get_arr_n(gg, id) != n) return false;
        const void * data = gguf_get_arr_data(gg, id);
        switch (gguf_get_arr_type(gg, id)) {
            case GGUF_TYPE_FLOAT32: memcpy(out, data, n * sizeof(float)); return true;
            case GGUF_TYPE_FLOAT64: for (size_t i = 0; i < n; i++) out[i] = (float) ((const double *) data)[i]; return true;
            default: return false;
        }
    }
    std::vector<int> get_iarr(const char * key) const {
        std::vector<int> v;
        int64_t id = find(key);
        if (id < 0 || gguf_get_kv_type(gg, id) != GGUF_TYPE_ARRAY) return v;
        size_t n = gguf_get_arr_n(gg, id);
        const void * data = gguf_get_arr_data(gg, id);
        for (size_t i = 0; i < n; i++) {
            switch (gguf_get_arr_type(gg, id)) {
                case GGUF_TYPE_UINT32: v.push_back((int) ((const uint32_t *) data)[i]); break;
                case GGUF_TYPE_INT32:  v.push_back(((const int32_t *) data)[i]); break;
                case GGUF_TYPE_UINT64: v.push_back((int) ((const uint64_t *) data)[i]); break;
                case GGUF_TYPE_INT64:  v.push_back((int) ((const int64_t *) data)[i]); break;
                case GGUF_TYPE_UINT16: v.push_back(((const uint16_t *) data)[i]); break;
                case GGUF_TYPE_UINT8:  v.push_back(((const uint8_t *) data)[i]); break;
                default: return v;
            }
        }
        return v;
    }
    std::vector<std::string> get_sarr(const char * key) const {
        std::vector<std::string> v;
        int64_t id = find(key);
        if (id < 0 || gguf_get_kv_type(gg, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gg, id) != GGUF_TYPE_STRING) return v;
        size_t n = gguf_get_arr_n(gg, id);
        for (size_t i = 0; i < n; i++) v.push_back(gguf_get_arr_str(gg, id, i));
        return v;
    }

    // render any key as text (jepa-info)
    std::string render(int64_t id) const {
        std::ostringstream os;
        gguf_type t = gguf_get_kv_type(gg, id);
        switch (t) {
            case GGUF_TYPE_UINT8:   os << (int) gguf_get_val_u8(gg, id); break;
            case GGUF_TYPE_INT8:    os << (int) gguf_get_val_i8(gg, id); break;
            case GGUF_TYPE_UINT16:  os << gguf_get_val_u16(gg, id); break;
            case GGUF_TYPE_INT16:   os << gguf_get_val_i16(gg, id); break;
            case GGUF_TYPE_UINT32:  os << gguf_get_val_u32(gg, id); break;
            case GGUF_TYPE_INT32:   os << gguf_get_val_i32(gg, id); break;
            case GGUF_TYPE_UINT64:  os << gguf_get_val_u64(gg, id); break;
            case GGUF_TYPE_INT64:   os << gguf_get_val_i64(gg, id); break;
            case GGUF_TYPE_FLOAT32: os << gguf_get_val_f32(gg, id); break;
            case GGUF_TYPE_FLOAT64: os << gguf_get_val_f64(gg, id); break;
            case GGUF_TYPE_BOOL:    os << (gguf_get_val_bool(gg, id) ? "true" : "false"); break;
            case GGUF_TYPE_STRING:  os << '"' << gguf_get_val_str(gg, id) << '"'; break;
            case GGUF_TYPE_ARRAY: {
                size_t n = gguf_get_arr_n(gg, id);
                gguf_type at = gguf_get_arr_type(gg, id);
                const void * data = at == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(gg, id);
                os << '[';
                size_t shown = n > 16 ? 16 : n;
                for (size_t i = 0; i < shown; i++) {
                    if (i) os << ", ";
                    switch (at) {
                        case GGUF_TYPE_UINT32:  os << ((const uint32_t *) data)[i]; break;
                        case GGUF_TYPE_INT32:   os << ((const int32_t *) data)[i]; break;
                        case GGUF_TYPE_FLOAT32: os << ((const float *) data)[i]; break;
                        case GGUF_TYPE_FLOAT64: os << ((const double *) data)[i]; break;
                        case GGUF_TYPE_UINT64:  os << ((const uint64_t *) data)[i]; break;
                        case GGUF_TYPE_INT64:   os << ((const int64_t *) data)[i]; break;
                        case GGUF_TYPE_UINT8:   os << (int) ((const uint8_t *) data)[i]; break;
                        case GGUF_TYPE_BOOL:    os << (((const int8_t *) data)[i] ? "true" : "false"); break;
                        case GGUF_TYPE_STRING:  os << '"' << gguf_get_arr_str(gg, id, i) << '"'; break;
                        default: os << '?'; break;
                    }
                }
                if (shown < n) os << ", ... (" << n << " items)";
                os << ']';
                break;
            }
            default: os << '?';
        }
        return os.str();
    }
};

} // namespace

// ---------------------------------------------------------------------------------------------
// range checks (docs/architecture.md "Robustness")
// ---------------------------------------------------------------------------------------------
// Every integer below is metadata from a file the caller did not write. Left unchecked, a zero
// n_head divides by zero, a negative dimension becomes a huge size_t, and an n_layer of 2^31 asks
// for 300 GiB of per-block bundles before a single tensor is read. The bounds are two to three
// orders of magnitude above anything a real checkpoint uses (JEPA_LIMIT_* in core/hparams.h), so
// they only ever fire on a file that is broken or hostile — and they fire with a message naming the
// key, never with a silent clamp.
bool jepa_kv_range(const char * key, int64_t v, int64_t lo, int64_t hi) {
    if (v >= lo && v <= hi) return true;
    jepa_log("jepa: %s = %" PRId64 " is out of range [%" PRId64 ", %" PRId64 "]\n", key, v, lo, hi);
    return false;
}

static bool kv_finite(const char * key, float v, float lo, float hi) {
    if (v >= lo && v <= hi) return true;   // false for NaN, which is the point
    jepa_log("jepa: %s = %g is not a finite value in [%g, %g]\n", key, (double) v, (double) lo, (double) hi);
    return false;
}

bool jepa_hparams_from_gguf(const gguf_context * gg, jepa_hparams & hp) {
    kv_reader r{gg};

    // raw dump (file order)
    const int64_t n_kv = gguf_get_n_kv(gg);
    for (int64_t i = 0; i < n_kv; i++) {
        const char * key = gguf_get_key(gg, i);
        if (strncmp(key, "general.", 8) == 0 || strncmp(key, "jepa.", 5) == 0) {
            hp.raw_kv.emplace_back(key, r.render(i));
        }
    }

    hp.arch        = r.gets("general.architecture", "");
    hp.name        = r.gets("general.name", "");
    hp.license     = r.gets("general.license", "");
    hp.source_url  = r.gets("general.source_url", r.gets("general.source.url", ""));
    hp.description = r.gets("general.description", "");
    hp.file_type   = (uint32_t) r.geti("general.file_type", 0);
    hp.schema_version = (uint32_t) r.geti("jepa.schema_version", 0);
    if (hp.arch != "jepa") {
        jepa_log("jepa: general.architecture is '%s', expected 'jepa'\n", hp.arch.c_str());
        return false;
    }
    hp.family_str = r.gets("jepa.family", "");
    hp.family     = jepa_family_from_string(hp.family_str);
    hp.modality   = r.gets("jepa.modality", "image");
    if (hp.family == JEPA_FAMILY_UNKNOWN) {
        jepa_log("jepa: unknown jepa.family '%s'\n", hp.family_str.c_str());
        return false;
    }

    // --- encoder
    jepa_enc_hparams & e = hp.enc;
    const char * required[] = {"jepa.enc.embed_dim", "jepa.enc.n_layer", "jepa.enc.n_head", "jepa.enc.ffn_dim", "jepa.enc.patch_size"};
    for (const char * k : required) {
        if (!r.has(k)) { jepa_log("jepa: missing required key %s\n", k); return false; }
    }
    e.embed_dim    = r.geti("jepa.enc.embed_dim", 0);
    e.n_layer      = r.geti("jepa.enc.n_layer", 0);
    e.n_head       = r.geti("jepa.enc.n_head", 0);
    e.ffn_dim      = r.geti("jepa.enc.ffn_dim", 0);
    e.patch_size   = r.geti("jepa.enc.patch_size", 16);
    e.tubelet_size = r.geti("jepa.enc.tubelet_size", 1);
    e.img_size     = r.geti("jepa.enc.img_size", 224);
    e.n_frames     = r.geti("jepa.enc.n_frames", 1);
    e.in_chans     = r.geti("jepa.enc.in_chans", 3);
    if (!jepa_kv_range("jepa.enc.embed_dim",    e.embed_dim,    1, JEPA_LIMIT_EMBED_DIM)  ||
        !jepa_kv_range("jepa.enc.n_layer",      e.n_layer,      1, JEPA_LIMIT_N_LAYER)    ||
        !jepa_kv_range("jepa.enc.n_head",       e.n_head,       1, JEPA_LIMIT_N_HEAD)     ||
        !jepa_kv_range("jepa.enc.ffn_dim",      e.ffn_dim,      1, JEPA_LIMIT_FFN_DIM)    ||
        !jepa_kv_range("jepa.enc.patch_size",   e.patch_size,   1, JEPA_LIMIT_PATCH_SIZE) ||
        !jepa_kv_range("jepa.enc.tubelet_size", e.tubelet_size, 1, JEPA_LIMIT_PATCH_SIZE) ||
        !jepa_kv_range("jepa.enc.img_size",     e.img_size,     1, JEPA_LIMIT_IMG_SIZE)   ||
        !jepa_kv_range("jepa.enc.n_frames",     e.n_frames,     1, JEPA_LIMIT_N_FRAMES)   ||
        !jepa_kv_range("jepa.enc.in_chans",     e.in_chans,     1, JEPA_LIMIT_IN_CHANS)) {
        return false;
    }
    e.ln_eps       = r.getf("jepa.enc.ln_eps", 1e-6f);
    if (!kv_finite("jepa.enc.ln_eps", e.ln_eps, 0.0f, 1.0f)) return false;
    bool act_ok = true;
    e.act          = jepa_act_from_string(r.gets("jepa.enc.act", "gelu_erf"), &act_ok);
    if (!act_ok) return false;
    e.pos_type_str = r.gets("jepa.enc.pos_type", "");
    e.pos_type     = jepa_pos_from_string(e.pos_type_str);
    e.rope_theta   = r.getf("jepa.enc.rope_theta", 10000.0f);
    e.rope_interpolate = r.getb("jepa.enc.rope_interpolate", false);
    e.rope_freq_layout = r.gets("jepa.enc.rope_freq_layout", "");
    e.rope_ref_grid    = r.geti("jepa.enc.rope_ref_grid", 0);
    e.cls_token    = r.getb("jepa.enc.cls_token", false);
    e.n_registers  = r.geti("jepa.enc.n_registers", 0);
    e.qkv_fused    = r.getb("jepa.enc.qkv_fused", true);
    e.modality_embed    = r.getb("jepa.enc.modality_embed", false);
    e.image_patch_embed = r.getb("jepa.enc.image_patch_embed", false);
    e.hier_layers  = r.get_iarr("jepa.enc.hier_layers");
    e.layer_scale  = r.getb("jepa.enc.layer_scale", false);
    // Absent means "full", so no file written before this key existed changes meaning. An unknown
    // value is refused rather than silently downgraded to full attention: running levjepa weights
    // unmasked does not fail, it just returns worse features (docs/gguf-schema.md, levjepa note).
    e.attn_mode    = r.gets("jepa.enc.attn_mode", "full");
    if (e.attn_mode != "full" && e.attn_mode != "block_causal") {
        jepa_log("jepa: unknown jepa.enc.attn_mode '%s' (expected full | block_causal)\n", e.attn_mode.c_str());
        return false;
    }
    // Only the video encoder builds the mask, so the key is refused on a family whose graph would
    // ignore it. Loading such a file would run unmasked attention without saying so, which is the
    // one failure mode this key exists to prevent.
    if (e.block_causal() && hp.family != JEPA_FAMILY_VJEPA && hp.family != JEPA_FAMILY_VJEPA2 &&
        hp.family != JEPA_FAMILY_VJEPA2_1 && hp.family != JEPA_FAMILY_LEVJEPA) {
        jepa_log("jepa: jepa.enc.attn_mode = block_causal on family '%s', whose encoder graph has no "
                 "attention mask — it would run unmasked. Only the video families implement it.\n",
                 hp.family_str.c_str());
        return false;
    }
    e.has_proj     = r.has("jepa.enc.proj_act");
    e.proj_act     = jepa_act_from_string(r.gets("jepa.enc.proj_act", "gelu_erf"), &act_ok);
    if (!act_ok) return false;
    if (!jepa_kv_range("jepa.enc.n_registers", e.n_registers, 0, JEPA_LIMIT_N_TOKENS)) return false;
    // array-valued keys are bounded by the file's own length, which is not a bound worth having
    if (!jepa_kv_range("jepa.enc.hier_layers length", (int64_t) e.hier_layers.size(), 0, JEPA_LIMIT_N_LAYER)) return false;
    if (!kv_finite("jepa.enc.rope_theta", e.rope_theta, 1e-6f, 1e12f)) return false;
    if (!jepa_kv_range("jepa.enc.rope_ref_grid", e.rope_ref_grid, 0, JEPA_LIMIT_IMG_SIZE)) return false;
    // Interpolated RoPE rescales the grid by train_grid / grid, so it needs a training grid to
    // divide by; rope3d_build asserts on its absence rather than dividing by zero.
    if (e.rope_interpolate && e.rope_ref_grid < 1) {
        jepa_log("jepa: jepa.enc.rope_interpolate is set but jepa.enc.rope_ref_grid is %d — "
                 "interpolation has no training grid to rescale from\n", e.rope_ref_grid);
        return false;
    }
    // n_head is >= 1 by the range check above, so this modulo cannot divide by zero
    if (e.embed_dim % e.n_head != 0) {
        jepa_log("jepa: embed_dim %d not divisible by n_head %d\n", e.embed_dim, e.n_head);
        return false;
    }
    // 3-D RoPE rotates pairs, so jepa_rope3d_apply asserts head_dim % 2 == 0. Every released video
    // checkpoint has an even one; a file that does not would abort inside the graph builder.
    const bool rope3d_enc = hp.family == JEPA_FAMILY_VJEPA2 || hp.family == JEPA_FAMILY_VJEPA2_1 ||
                            hp.family == JEPA_FAMILY_LEVJEPA || e.pos_type == JEPA_POS_ROPE3D;
    if (rope3d_enc && e.head_dim() % 2 != 0) {
        jepa_log("jepa: 3-D RoPE rotates pairs, so the encoder head width has to be even; "
                 "embed_dim %d / n_head %d is %d\n", e.embed_dim, e.n_head, e.head_dim());
        return false;
    }

    // --- predictor
    jepa_pred_hparams & p = hp.pred;
    p.present = r.has("jepa.pred.kind") && r.gets("jepa.pred.kind", "none") != "none";
    if (p.present) {
        p.kind        = r.gets("jepa.pred.kind", "");
        p.embed_dim   = r.geti("jepa.pred.embed_dim", 0);
        p.n_layer     = r.geti("jepa.pred.n_layer", 0);
        p.n_head      = r.geti("jepa.pred.n_head", 0);
        p.ffn_dim     = r.geti("jepa.pred.ffn_dim", 0);
        p.n_mask_tokens = r.geti("jepa.pred.n_mask_tokens", 0);
        p.out_dim     = r.geti("jepa.pred.out_dim", e.embed_dim);
        p.rope_freq_layout = r.gets("jepa.pred.rope_freq_layout", "");
        p.rope_interpolate = r.getb("jepa.pred.rope_interpolate", false);
        p.rope_ref_grid = r.geti("jepa.pred.rope_ref_grid", 0);
        p.grid_size   = r.geti("jepa.pred.grid_size", 0);
        p.n_hier_in   = r.geti("jepa.pred.n_hier_in", 1);
        p.modality_embed = r.getb("jepa.pred.modality_embed", false);
        p.context_proj   = r.getb("jepa.pred.context_proj", false);
        p.action_dim  = r.geti("jepa.pred.action_dim", 0);
        p.state_dim   = r.geti("jepa.pred.state_dim", 0);
        p.n_cond_tokens = r.geti("jepa.pred.n_cond_tokens", 0);
        p.cond_order  = r.gets("jepa.pred.cond_order", "");
        p.normalize_reps = r.getb("jepa.pred.normalize_reps", false);
        p.norm_reps_eps  = r.getf("jepa.pred.norm_reps_eps", 1e-5f);
        p.frame_causal = r.getb("jepa.pred.frame_causal", false);
        p.n_frames    = r.geti("jepa.pred.n_frames", 0);
        p.head_dim    = r.geti("jepa.pred.head_dim", 0);
        p.ln_eps      = r.getf("jepa.pred.ln_eps", 1e-6f);
        p.adaln_eps   = r.getf("jepa.pred.adaln_eps", 1e-6f);
        p.act         = jepa_act_from_string(r.gets("jepa.pred.act", "gelu_erf"), &act_ok);
        p.qkv_bias    = r.getb("jepa.pred.qkv_bias", true);
        p.action_act  = jepa_act_from_string(r.gets("jepa.pred.action_act", "silu"), &act_ok);
        p.proj_act    = jepa_act_from_string(r.gets("jepa.pred.proj_act", "gelu_erf"), &act_ok);
        if (!act_ok) return false;
        if (!jepa_kv_range("jepa.pred.embed_dim",     p.embed_dim,     1, JEPA_LIMIT_EMBED_DIM) ||
            !jepa_kv_range("jepa.pred.n_layer",       p.n_layer,       1, JEPA_LIMIT_N_LAYER)   ||
            !jepa_kv_range("jepa.pred.n_head",        p.n_head,        1, JEPA_LIMIT_N_HEAD)    ||
            !jepa_kv_range("jepa.pred.ffn_dim",       p.ffn_dim,       1, JEPA_LIMIT_FFN_DIM)   ||
            !jepa_kv_range("jepa.pred.out_dim",       p.out_dim,       1, JEPA_LIMIT_FFN_DIM)   ||
            !jepa_kv_range("jepa.pred.head_dim",      p.head_dim,      0, JEPA_LIMIT_EMBED_DIM) ||
            !jepa_kv_range("jepa.pred.n_mask_tokens", p.n_mask_tokens, 0, JEPA_LIMIT_N_TOKENS)  ||
            !jepa_kv_range("jepa.pred.grid_size",     p.grid_size,     0, JEPA_LIMIT_IMG_SIZE)  ||
            !jepa_kv_range("jepa.pred.rope_ref_grid", p.rope_ref_grid, 0, JEPA_LIMIT_IMG_SIZE)  ||
            !jepa_kv_range("jepa.pred.n_hier_in",     p.n_hier_in,     0, JEPA_LIMIT_N_LAYER)   ||
            !jepa_kv_range("jepa.pred.action_dim",    p.action_dim,    0, JEPA_LIMIT_EMBED_DIM) ||
            !jepa_kv_range("jepa.pred.state_dim",     p.state_dim,     0, JEPA_LIMIT_EMBED_DIM) ||
            !jepa_kv_range("jepa.pred.n_frames",      p.n_frames,      0, JEPA_LIMIT_N_FRAMES)  ||
            // one extra row per frame per conditioning token, so this multiplies the sequence
            // length the AC graph builds; JEPA_LIMIT_N_HEAD is a small, safe ceiling for it
            !jepa_kv_range("jepa.pred.n_cond_tokens", p.n_cond_tokens, 0, JEPA_LIMIT_N_HEAD)    ||
            !kv_finite("jepa.pred.ln_eps",       p.ln_eps,        0.0f, 1.0f)              ||
            !kv_finite("jepa.pred.norm_reps_eps", p.norm_reps_eps, 0.0f, 1.0f)             ||
            !kv_finite("jepa.pred.adaln_eps",    p.adaln_eps,     0.0f, 1.0f)) {
            return false;
        }
        // head_dim_eff() divides by n_head, which the range check pinned at >= 1
        if (p.head_dim == 0 && p.embed_dim % p.n_head != 0) {
            jepa_log("jepa: jepa.pred.embed_dim %d is not divisible by jepa.pred.n_head %d and there is "
                     "no jepa.pred.head_dim to say what the head width should be\n", p.embed_dim, p.n_head);
            return false;
        }
        if (p.rope_interpolate && p.rope_ref_grid < 1) {
            jepa_log("jepa: jepa.pred.rope_interpolate is set but jepa.pred.rope_ref_grid is %d\n",
                     p.rope_ref_grid);
            return false;
        }
        if (p.kind == "masked" && p.head_dim_eff() % 2 != 0) {
            jepa_log("jepa: the masked predictor rotates pairs with 3-D RoPE, so its head width has "
                     "to be even; it is %d\n", p.head_dim_eff());
            return false;
        }
        if (p.kind == "masked" && p.grid_size <= 0 && e.grid_size() <= 0) {
            // jepa_predictor_rope_params divides the token id by grid*grid to recover the frame
            jepa_log("jepa: a masked predictor needs a position grid: jepa.pred.grid_size is %d and "
                     "jepa.enc.img_size / jepa.enc.patch_size is %d\n", p.grid_size, e.grid_size());
            return false;
        }
        // --- V-JEPA 2-AC (docs/gguf-schema.md "vjepa2_ac"; src/models/ac-predictor.cpp builds the graph)
        if (p.kind == "ac") {
            if (p.action_dim <= 0 || p.state_dim <= 0) {
                jepa_log("jepa: an ac predictor needs jepa.pred.action_dim > 0 (is %d) and "
                         "jepa.pred.state_dim > 0 (is %d)\n", p.action_dim, p.state_dim);
                return false;
            }
            if (p.n_cond_tokens <= 0) {
                jepa_log("jepa: an ac predictor needs jepa.pred.n_cond_tokens > 0 (is %d): it is how "
                         "many conditioning rows precede each frame's patch tokens\n", p.n_cond_tokens);
                return false;
            }
            if (p.grid_size <= 0) {
                // jepa_ac_predict divides the row count by grid*grid to recover the frame count and
                // decodes the RoPE ids on that grid; without it there is no token layout at all.
                jepa_log("jepa: an ac predictor needs jepa.pred.grid_size > 0 (is %d)\n", p.grid_size);
                return false;
            }
            if (p.head_dim_eff() % 2 != 0) {
                jepa_log("jepa: the ac predictor rotates pairs with 3-D RoPE, so its head width has "
                         "to be even; it is %d\n", p.head_dim_eff());
                return false;
            }
            if (p.n_frames <= 0) {
                jepa_log("jepa: an ac predictor needs jepa.pred.n_frames > 0 (is %d): it caps the "
                         "frame slots the block-causal mask is built for\n", p.n_frames);
                return false;
            }
        }
        if (p.kind == "lewm" && (p.action_dim <= 0 || p.n_frames <= 0)) {
            jepa_log("jepa: a lewm predictor needs jepa.pred.action_dim > 0 (is %d) and "
                     "jepa.pred.n_frames > 0 (is %d)\n", p.action_dim, p.n_frames);
            return false;
        }
    }

    // --- hjepa: per-level arrays, level 1 first
    if (hp.family == JEPA_FAMILY_HJEPA) {
        jepa_hjepa_hparams & hj = hp.hjepa;
        const int n_levels = r.geti("jepa.hjepa.n_levels", 0);
        if (!jepa_kv_range("jepa.hjepa.n_levels", n_levels, 1, JEPA_LIMIT_HJEPA_LEVELS)) return false;
        hj.present        = true;
        hj.ln_eps         = r.getf("jepa.hjepa.ln_eps", 1e-5f);
        hj.adaln_eps      = r.getf("jepa.hjepa.adaln_eps", 1e-6f);
        hj.proj_kind      = r.gets("jepa.hjepa.proj_kind", "identity");
        hj.pixel_dim      = r.geti("jepa.hjepa.pixel_dim", 0);
        hj.proprio_dim    = r.geti("jepa.hjepa.proprio_dim", 0);
        hj.raw_action_dim = r.geti("jepa.hjepa.raw_action_dim", 0);
        hj.frameskip      = r.geti("jepa.hjepa.frameskip", 0);
        if (!kv_finite("jepa.hjepa.ln_eps",    hj.ln_eps,    0.0f, 1.0f) ||
            !kv_finite("jepa.hjepa.adaln_eps", hj.adaln_eps, 0.0f, 1.0f) ||
            !jepa_kv_range("jepa.hjepa.pixel_dim",      hj.pixel_dim,      1, JEPA_LIMIT_EMBED_DIM) ||
            !jepa_kv_range("jepa.hjepa.proprio_dim",    hj.proprio_dim,    0, JEPA_LIMIT_EMBED_DIM) ||
            !jepa_kv_range("jepa.hjepa.raw_action_dim", hj.raw_action_dim, 0, JEPA_LIMIT_EMBED_DIM) ||
            !jepa_kv_range("jepa.hjepa.frameskip",      hj.frameskip,      0, JEPA_LIMIT_N_FRAMES)) {
            return false;
        }
        hj.levels.resize((size_t) n_levels);
        // every per-level key is an array with exactly one entry per level
        struct int_key { const char * key; int jepa_hjepa_level::* field; int lo, hi; };
        const int_key int_keys[] = {
            { "jepa.hjepa.embed_dim",         &jepa_hjepa_level::embed_dim,         1, JEPA_LIMIT_EMBED_DIM },
            { "jepa.hjepa.stride",            &jepa_hjepa_level::stride,            1, JEPA_LIMIT_N_FRAMES  },
            { "jepa.hjepa.window",            &jepa_hjepa_level::window,            1, 1                    },
            { "jepa.hjepa.target_length",     &jepa_hjepa_level::target_length,     0, JEPA_LIMIT_N_FRAMES  },
            { "jepa.hjepa.action_dim",        &jepa_hjepa_level::action_dim,        1, JEPA_LIMIT_EMBED_DIM },
            { "jepa.hjepa.act_embed_dim",     &jepa_hjepa_level::act_embed_dim,     1, JEPA_LIMIT_EMBED_DIM },
            { "jepa.hjepa.act_enc_dim",       &jepa_hjepa_level::act_enc_dim,       0, JEPA_LIMIT_EMBED_DIM },
            { "jepa.hjepa.act_enc_n_layer",   &jepa_hjepa_level::act_enc_n_layer,   0, JEPA_LIMIT_N_LAYER   },
            { "jepa.hjepa.act_enc_n_head",    &jepa_hjepa_level::act_enc_n_head,    0, JEPA_LIMIT_N_HEAD    },
            { "jepa.hjepa.act_enc_max_chunk", &jepa_hjepa_level::act_enc_max_chunk, 0, JEPA_LIMIT_N_FRAMES  },
            { "jepa.hjepa.pred_dim",          &jepa_hjepa_level::pred_dim,          1, JEPA_LIMIT_EMBED_DIM },
            { "jepa.hjepa.pred_n_layer",      &jepa_hjepa_level::pred_n_layer,      1, JEPA_LIMIT_N_LAYER   },
            { "jepa.hjepa.pred_n_head",       &jepa_hjepa_level::pred_n_head,       1, JEPA_LIMIT_N_HEAD    },
            { "jepa.hjepa.pred_head_dim",     &jepa_hjepa_level::pred_head_dim,     1, JEPA_LIMIT_EMBED_DIM },
            { "jepa.hjepa.pred_ffn_dim",      &jepa_hjepa_level::pred_ffn_dim,      1, JEPA_LIMIT_FFN_DIM   },
            { "jepa.hjepa.pred_n_frames",     &jepa_hjepa_level::pred_n_frames,     1, JEPA_LIMIT_N_FRAMES  },
        };
        for (const int_key & ik : int_keys) {
            const std::vector<int> v = r.get_iarr(ik.key);
            if ((int) v.size() != n_levels) {
                jepa_log("jepa: %s holds %zu values, expected one per level (%d)\n", ik.key, v.size(), n_levels);
                return false;
            }
            for (int i = 0; i < n_levels; i++) {
                if (!jepa_kv_range(ik.key, v[(size_t) i], ik.lo, ik.hi)) return false;
                hj.levels[(size_t) i].*ik.field = v[(size_t) i];
            }
        }
        struct str_key { const char * key; std::string jepa_hjepa_level::* field; };
        const str_key str_keys[] = {
            { "jepa.hjepa.enc_kind",     &jepa_hjepa_level::enc_kind     },
            { "jepa.hjepa.act_enc_kind", &jepa_hjepa_level::act_enc_kind },
            { "jepa.hjepa.pred_kind",    &jepa_hjepa_level::pred_kind    },
        };
        for (const str_key & sk : str_keys) {
            const std::vector<std::string> v = r.get_sarr(sk.key);
            if ((int) v.size() != n_levels) {
                jepa_log("jepa: %s holds %zu values, expected one per level (%d)\n", sk.key, v.size(), n_levels);
                return false;
            }
            for (int i = 0; i < n_levels; i++) hj.levels[(size_t) i].*sk.field = v[(size_t) i];
        }
    }

    // --- head
    jepa_head_hparams & h = hp.head;
    h.kind = r.gets("jepa.head.kind", "none");
    h.present = h.kind != "none" && !h.kind.empty();
    if (h.present) {
        h.n_classes     = r.geti("jepa.head.n_classes", 0);
        h.n_pool_layers = r.geti("jepa.head.n_pool_layers", 0);
        h.labels        = r.get_sarr("jepa.head.labels");
        if (!jepa_kv_range("jepa.head.n_classes",     h.n_classes,     0, JEPA_LIMIT_N_TOKENS) ||
            !jepa_kv_range("jepa.head.n_pool_layers", h.n_pool_layers, 0, JEPA_LIMIT_N_LAYER) ||
            !jepa_kv_range("jepa.head.labels length", (int64_t) h.labels.size(), 0, JEPA_LIMIT_N_TOKENS)) {
            return false;
        }
    }

    // --- preprocessing
    jepa_pre_hparams & pre = hp.pre;
    r.get_farr("jepa.pre.mean", pre.mean, 3);
    r.get_farr("jepa.pre.std", pre.std, 3);
    pre.resize_short = r.geti("jepa.pre.resize_short", e.img_size);
    pre.crop         = r.geti("jepa.pre.crop", e.img_size);
    pre.resample     = r.gets("jepa.pre.resample", "bilinear");
    pre.resize_mode  = r.gets("jepa.pre.resize_mode", "shortest_edge");
    pre.rescale      = r.getf("jepa.pre.rescale", 1.0f / 255.0f);
    // resize_short drives the intermediate buffer of src/image/preprocess.cpp; crop 0 means "the short
    // side of the resized image", which is why it is allowed to be zero and resize_short is not.
    if (!jepa_kv_range("jepa.pre.resize_short", pre.resize_short, 1, JEPA_LIMIT_IMG_SIZE) ||
        !jepa_kv_range("jepa.pre.crop",         pre.crop,         0, JEPA_LIMIT_IMG_SIZE) ||
        !kv_finite("jepa.pre.rescale",     pre.rescale,      1e-9f, 1e9f)) {
        return false;
    }
    for (int i = 0; i < 3; i++) {
        if (!kv_finite("jepa.pre.mean", pre.mean[i], -1e6f, 1e6f)) return false;
        // a zero std would divide every pixel by zero
        if (!kv_finite("jepa.pre.std", pre.std[i], 1e-9f, 1e6f)) return false;
    }
    return true;
}
