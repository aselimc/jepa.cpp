// Hyperparameters out of GGUF metadata, every value checked before anything is sized by it.
//
// Every number here is from a file the caller did not write. Left unchecked, a zero n_head divides by
// zero, a negative dimension becomes a huge size_t, and an n_layer of 2^31 asks for 300 GiB of
// per-block bundles before a single tensor is read. The bounds are two to three orders of magnitude
// above anything a real checkpoint uses (JEPA_LIMIT_* in core/hparams.h), so they only ever fire on a
// file that is broken or hostile, and they fire with a message naming the key, never with a silent
// clamp (docs/architecture.md "Robustness").
//
// Keys that need no more than a range are rows of the tables below. An absent key keeps the default
// its field has in core/hparams.h.
#include "core/family.h"
#include "core/log.h"
#include "loader/gguf-reader.h"
#include "loader/loader.h"

#include <cinttypes>
#include <cstdint>
#include <cstring>

namespace {

bool in_range(const char * key, int64_t v, int64_t lo, int64_t hi) {
    if (v >= lo && v <= hi) return true;
    jepa_log("jepa: %s = %" PRId64 " is out of range [%" PRId64 ", %" PRId64 "]\n", key, v, lo, hi);
    return false;
}

bool in_range(const char * key, float v, float lo, float hi) {
    if (v >= lo && v <= hi) return true;   // false for NaN, which is the point
    jepa_log("jepa: %s = %g is not a finite value in [%g, %g]\n", key, (double) v, (double) lo, (double) hi);
    return false;
}

// ---------------------------------------------------------------------------------------------
// tables: one row per key, `H` being the struct its field lives in
// ---------------------------------------------------------------------------------------------
template <typename H> struct int_key   { const char * key; int H::* field; int lo, hi; };
template <typename H> struct float_key { const char * key; float H::* field; float lo, hi; };
template <typename H> struct bool_key  { const char * key; bool H::* field; };
template <typename H> struct str_key   { const char * key; std::string H::* field; };
template <typename H> struct act_key   { const char * key; jepa_act_id H::* field; };

template <typename H> bool read(const jepa_gguf_reader & r, H & h, const int_key<H> & k) {
    const int64_t v = r.get_int(k.key, h.*k.field);
    if (!in_range(k.key, v, (int64_t) k.lo, (int64_t) k.hi)) return false;
    h.*k.field = (int) v;
    return true;
}
template <typename H> bool read(const jepa_gguf_reader & r, H & h, const float_key<H> & k) {
    h.*k.field = r.get_float(k.key, h.*k.field);
    return in_range(k.key, h.*k.field, k.lo, k.hi);
}
template <typename H> bool read(const jepa_gguf_reader & r, H & h, const bool_key<H> & k) {
    h.*k.field = r.get_bool(k.key, h.*k.field);
    return true;
}
template <typename H> bool read(const jepa_gguf_reader & r, H & h, const str_key<H> & k) {
    h.*k.field = r.get_str(k.key, h.*k.field);
    return true;
}
template <typename H> bool read(const jepa_gguf_reader & r, H & h, const act_key<H> & k) {
    bool ok = true;
    h.*k.field = jepa_act_from_string(r.get_str(k.key, jepa_act_name(h.*k.field)), &ok);
    return ok;
}

// Every row of a table, stopping at the first value that is refused.
template <typename H, typename Key, size_t N>
bool read_all(const jepa_gguf_reader & r, H & h, const Key (&table)[N]) {
    for (const Key & k : table) {
        if (!read(r, h, k)) return false;
    }
    return true;
}

const int_key<jepa_enc_hparams> ENC_INTS[] = {
    { "jepa.enc.embed_dim",     &jepa_enc_hparams::embed_dim,     1, JEPA_LIMIT_EMBED_DIM  },
    { "jepa.enc.n_layer",       &jepa_enc_hparams::n_layer,       1, JEPA_LIMIT_N_LAYER    },
    { "jepa.enc.n_head",        &jepa_enc_hparams::n_head,        1, JEPA_LIMIT_N_HEAD     },
    { "jepa.enc.ffn_dim",       &jepa_enc_hparams::ffn_dim,       1, JEPA_LIMIT_FFN_DIM    },
    { "jepa.enc.patch_size",    &jepa_enc_hparams::patch_size,    1, JEPA_LIMIT_PATCH_SIZE },
    { "jepa.enc.tubelet_size",  &jepa_enc_hparams::tubelet_size,  1, JEPA_LIMIT_PATCH_SIZE },
    { "jepa.enc.img_size",      &jepa_enc_hparams::img_size,      1, JEPA_LIMIT_IMG_SIZE   },
    { "jepa.enc.n_frames",      &jepa_enc_hparams::n_frames,      1, JEPA_LIMIT_N_FRAMES   },
    { "jepa.enc.in_chans",      &jepa_enc_hparams::in_chans,      1, JEPA_LIMIT_IN_CHANS   },
    { "jepa.enc.n_registers",   &jepa_enc_hparams::n_registers,   0, JEPA_LIMIT_N_TOKENS   },
    { "jepa.enc.rope_ref_grid", &jepa_enc_hparams::rope_ref_grid, 0, JEPA_LIMIT_IMG_SIZE   },
};
const float_key<jepa_enc_hparams> ENC_FLOATS[] = {
    { "jepa.enc.ln_eps",     &jepa_enc_hparams::ln_eps,     0.0f,  1.0f  },
    { "jepa.enc.rope_theta", &jepa_enc_hparams::rope_theta, 1e-6f, 1e12f },
};
const bool_key<jepa_enc_hparams> ENC_BOOLS[] = {
    { "jepa.enc.rope_interpolate",  &jepa_enc_hparams::rope_interpolate  },
    { "jepa.enc.cls_token",         &jepa_enc_hparams::cls_token         },
    { "jepa.enc.qkv_fused",         &jepa_enc_hparams::qkv_fused         },
    { "jepa.enc.modality_embed",    &jepa_enc_hparams::modality_embed    },
    { "jepa.enc.image_patch_embed", &jepa_enc_hparams::image_patch_embed },
    { "jepa.enc.layer_scale",       &jepa_enc_hparams::layer_scale       },
};
const str_key<jepa_enc_hparams> ENC_STRS[] = {
    { "jepa.enc.pos_type",         &jepa_enc_hparams::pos_type_str     },
    { "jepa.enc.rope_freq_layout", &jepa_enc_hparams::rope_freq_layout },
    { "jepa.enc.attn_mode",        &jepa_enc_hparams::attn_mode        },
};
const act_key<jepa_enc_hparams> ENC_ACTS[] = {
    { "jepa.enc.act",      &jepa_enc_hparams::act      },
    { "jepa.enc.proj_act", &jepa_enc_hparams::proj_act },
};

const int_key<jepa_pred_hparams> PRED_INTS[] = {
    { "jepa.pred.embed_dim",     &jepa_pred_hparams::embed_dim,     1, JEPA_LIMIT_EMBED_DIM },
    { "jepa.pred.n_layer",       &jepa_pred_hparams::n_layer,       1, JEPA_LIMIT_N_LAYER   },
    { "jepa.pred.n_head",        &jepa_pred_hparams::n_head,        1, JEPA_LIMIT_N_HEAD    },
    { "jepa.pred.ffn_dim",       &jepa_pred_hparams::ffn_dim,       1, JEPA_LIMIT_FFN_DIM   },
    { "jepa.pred.out_dim",       &jepa_pred_hparams::out_dim,       1, JEPA_LIMIT_FFN_DIM   },
    { "jepa.pred.head_dim",      &jepa_pred_hparams::head_dim,      0, JEPA_LIMIT_EMBED_DIM },
    { "jepa.pred.n_mask_tokens", &jepa_pred_hparams::n_mask_tokens, 0, JEPA_LIMIT_N_TOKENS  },
    { "jepa.pred.grid_size",     &jepa_pred_hparams::grid_size,     0, JEPA_LIMIT_IMG_SIZE  },
    { "jepa.pred.rope_ref_grid", &jepa_pred_hparams::rope_ref_grid, 0, JEPA_LIMIT_IMG_SIZE  },
    { "jepa.pred.n_hier_in",     &jepa_pred_hparams::n_hier_in,     0, JEPA_LIMIT_N_LAYER   },
    { "jepa.pred.action_dim",    &jepa_pred_hparams::action_dim,    0, JEPA_LIMIT_EMBED_DIM },
    { "jepa.pred.state_dim",     &jepa_pred_hparams::state_dim,     0, JEPA_LIMIT_EMBED_DIM },
    { "jepa.pred.n_frames",      &jepa_pred_hparams::n_frames,      0, JEPA_LIMIT_N_FRAMES  },
    // one extra row per frame per conditioning token, so this multiplies the sequence length the AC
    // graph builds; JEPA_LIMIT_N_HEAD is a small, safe ceiling for it
    { "jepa.pred.n_cond_tokens", &jepa_pred_hparams::n_cond_tokens, 0, JEPA_LIMIT_N_HEAD    },
};
const float_key<jepa_pred_hparams> PRED_FLOATS[] = {
    { "jepa.pred.ln_eps",        &jepa_pred_hparams::ln_eps,        0.0f, 1.0f },
    { "jepa.pred.norm_reps_eps", &jepa_pred_hparams::norm_reps_eps, 0.0f, 1.0f },
    { "jepa.pred.adaln_eps",     &jepa_pred_hparams::adaln_eps,     0.0f, 1.0f },
};
const bool_key<jepa_pred_hparams> PRED_BOOLS[] = {
    { "jepa.pred.rope_interpolate", &jepa_pred_hparams::rope_interpolate },
    { "jepa.pred.modality_embed",   &jepa_pred_hparams::modality_embed   },
    { "jepa.pred.context_proj",     &jepa_pred_hparams::context_proj     },
    { "jepa.pred.normalize_reps",   &jepa_pred_hparams::normalize_reps   },
    { "jepa.pred.frame_causal",     &jepa_pred_hparams::frame_causal     },
    { "jepa.pred.qkv_bias",         &jepa_pred_hparams::qkv_bias         },
};
const str_key<jepa_pred_hparams> PRED_STRS[] = {
    { "jepa.pred.rope_freq_layout", &jepa_pred_hparams::rope_freq_layout },
    { "jepa.pred.cond_order",       &jepa_pred_hparams::cond_order       },
};
const act_key<jepa_pred_hparams> PRED_ACTS[] = {
    { "jepa.pred.act",        &jepa_pred_hparams::act        },
    { "jepa.pred.action_act", &jepa_pred_hparams::action_act },
    { "jepa.pred.proj_act",   &jepa_pred_hparams::proj_act   },
};

const int_key<jepa_hjepa_hparams> HJEPA_INTS[] = {
    { "jepa.hjepa.pixel_dim",      &jepa_hjepa_hparams::pixel_dim,      1, JEPA_LIMIT_EMBED_DIM },
    { "jepa.hjepa.proprio_dim",    &jepa_hjepa_hparams::proprio_dim,    0, JEPA_LIMIT_EMBED_DIM },
    { "jepa.hjepa.raw_action_dim", &jepa_hjepa_hparams::raw_action_dim, 0, JEPA_LIMIT_EMBED_DIM },
    { "jepa.hjepa.frameskip",      &jepa_hjepa_hparams::frameskip,      0, JEPA_LIMIT_N_FRAMES  },
};
const float_key<jepa_hjepa_hparams> HJEPA_FLOATS[] = {
    { "jepa.hjepa.ln_eps",    &jepa_hjepa_hparams::ln_eps,    0.0f, 1.0f },
    { "jepa.hjepa.adaln_eps", &jepa_hjepa_hparams::adaln_eps, 0.0f, 1.0f },
};
// arrays with exactly one entry per level, level 1 first
const int_key<jepa_hjepa_level> LEVEL_INTS[] = {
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
const str_key<jepa_hjepa_level> LEVEL_STRS[] = {
    { "jepa.hjepa.enc_kind",     &jepa_hjepa_level::enc_kind     },
    { "jepa.hjepa.act_enc_kind", &jepa_hjepa_level::act_enc_kind },
    { "jepa.hjepa.pred_kind",    &jepa_hjepa_level::pred_kind    },
};

const int_key<jepa_head_hparams> HEAD_INTS[] = {
    { "jepa.head.n_classes",     &jepa_head_hparams::n_classes,     0, JEPA_LIMIT_N_TOKENS },
    { "jepa.head.n_pool_layers", &jepa_head_hparams::n_pool_layers, 0, JEPA_LIMIT_N_LAYER  },
};

// resize_short drives the intermediate buffer of src/image/preprocess.cpp; crop 0 means "the short
// side of the resized image", which is why it is allowed to be zero and resize_short is not.
const int_key<jepa_pre_hparams> PRE_INTS[] = {
    { "jepa.pre.resize_short", &jepa_pre_hparams::resize_short, 1, JEPA_LIMIT_IMG_SIZE },
    { "jepa.pre.crop",         &jepa_pre_hparams::crop,         0, JEPA_LIMIT_IMG_SIZE },
};
const float_key<jepa_pre_hparams> PRE_FLOATS[] = {
    { "jepa.pre.rescale", &jepa_pre_hparams::rescale, 1e-9f, 1e9f },
};
const str_key<jepa_pre_hparams> PRE_STRS[] = {
    { "jepa.pre.resample",    &jepa_pre_hparams::resample    },
    { "jepa.pre.resize_mode", &jepa_pre_hparams::resize_mode },
};

// ---------------------------------------------------------------------------------------------
// sections: the tables, then what one value alone cannot say
// ---------------------------------------------------------------------------------------------
bool read_general(const jepa_gguf_reader & r, jepa_hparams & hp) {
    hp.arch        = r.get_str("general.architecture", "");
    hp.name        = r.get_str("general.name", "");
    hp.license     = r.get_str("general.license", "");
    hp.source_url  = r.get_str("general.source_url", r.get_str("general.source.url", ""));
    hp.description = r.get_str("general.description", "");
    hp.file_type      = (uint32_t) r.get_int("general.file_type", 0);
    hp.schema_version = (uint32_t) r.get_int("jepa.schema_version", 0);
    if (hp.arch != "jepa") {
        jepa_log("jepa: general.architecture is '%s', expected 'jepa'\n", hp.arch.c_str());
        return false;
    }
    hp.family_str = r.get_str("jepa.family", "");
    hp.family     = jepa_family_from_string(hp.family_str);
    hp.modality   = r.get_str("jepa.modality", "image");
    if (hp.family == JEPA_FAMILY_UNKNOWN) {
        jepa_log("jepa: unknown jepa.family '%s'\n", hp.family_str.c_str());
        return false;
    }
    return true;
}

bool read_hier_layers(const jepa_gguf_reader & r, jepa_enc_hparams & e) {
    const std::vector<int64_t> layers = r.get_ints("jepa.enc.hier_layers");
    for (size_t k = 0; k < layers.size(); k++) {
        if (layers[k] < 0 || layers[k] >= e.n_layer || (k > 0 && layers[k] <= layers[k - 1])) {
            jepa_log("jepa: jepa.enc.hier_layers must be ascending layer ids below %d\n", e.n_layer);
            return false;
        }
        e.hier_layers.push_back((int) layers[k]);
    }
    return true;
}

// Only the video encoder builds the mask, so the key is refused on a family whose graph would ignore
// it, and so is a spelling nobody knows: running levjepa weights unmasked does not fail, it just
// returns worse features (docs/gguf-schema.md, levjepa note).
bool check_attn_mode(const jepa_hparams & hp) {
    const jepa_enc_hparams & e = hp.enc;
    if (e.attn_mode != "full" && e.attn_mode != "block_causal") {
        jepa_log("jepa: unknown jepa.enc.attn_mode '%s' (expected full | block_causal)\n", e.attn_mode.c_str());
        return false;
    }
    if (e.block_causal() && !jepa_family_of(hp.family).video) {
        jepa_log("jepa: jepa.enc.attn_mode = block_causal on family '%s', whose encoder graph has no "
                 "attention mask — it would run unmasked. Only the video families implement it.\n",
                 hp.family_str.c_str());
        return false;
    }
    return true;
}

bool read_encoder(const jepa_gguf_reader & r, jepa_hparams & hp) {
    jepa_enc_hparams & e = hp.enc;
    for (const char * k : { "jepa.enc.embed_dim", "jepa.enc.n_layer", "jepa.enc.n_head", "jepa.enc.ffn_dim", "jepa.enc.patch_size" }) {
        if (!r.has(k)) {
            jepa_log("jepa: missing required key %s\n", k);
            return false;
        }
    }
    if (!read_all(r, e, ENC_INTS) || !read_all(r, e, ENC_FLOATS) || !read_all(r, e, ENC_BOOLS) ||
        !read_all(r, e, ENC_STRS) || !read_all(r, e, ENC_ACTS) || !read_hier_layers(r, e)) {
        return false;
    }
    e.pos_type = jepa_pos_from_string(e.pos_type_str);
    e.has_proj = r.has("jepa.enc.proj_act");
    if (!check_attn_mode(hp)) return false;
    // Interpolated RoPE rescales the grid by train_grid / grid, so it needs a training grid to
    // divide by; rope3d_build asserts on its absence rather than dividing by zero.
    if (e.rope_interpolate && e.rope_ref_grid < 1) {
        jepa_log("jepa: jepa.enc.rope_interpolate is set but jepa.enc.rope_ref_grid is %d — "
                 "interpolation has no training grid to rescale from\n", e.rope_ref_grid);
        return false;
    }
    if (e.embed_dim % e.n_head != 0) {
        jepa_log("jepa: embed_dim %d not divisible by n_head %d\n", e.embed_dim, e.n_head);
        return false;
    }
    // jepa_rope3d_apply asserts head_dim % 2 == 0. Every released video checkpoint has an even one;
    // a file that does not would abort inside the graph builder.
    if ((jepa_family_of(hp.family).rope3d || e.pos_type == JEPA_POS_ROPE3D) && e.head_dim() % 2 != 0) {
        jepa_log("jepa: 3-D RoPE rotates pairs, so the encoder head width has to be even; "
                 "embed_dim %d / n_head %d is %d\n", e.embed_dim, e.n_head, e.head_dim());
        return false;
    }
    return true;
}

bool check_masked_predictor(const jepa_pred_hparams & p, const jepa_enc_hparams & e) {
    if (p.head_dim_eff() % 2 != 0) {
        jepa_log("jepa: the masked predictor rotates pairs with 3-D RoPE, so its head width has "
                 "to be even; it is %d\n", p.head_dim_eff());
        return false;
    }
    if (p.grid_size <= 0 && e.grid_size() <= 0) {
        // jepa_predictor_rope_params divides the token id by grid*grid to recover the frame
        jepa_log("jepa: a masked predictor needs a position grid: jepa.pred.grid_size is %d and "
                 "jepa.enc.img_size / jepa.enc.patch_size is %d\n", p.grid_size, e.grid_size());
        return false;
    }
    return true;
}

// docs/gguf-schema.md "vjepa2_ac"; src/models/ac-predictor.cpp builds the graph
bool check_ac_predictor(const jepa_pred_hparams & p) {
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
    return true;
}

bool check_lewm_predictor(const jepa_pred_hparams & p) {
    if (p.action_dim > 0 && p.n_frames > 0) return true;
    jepa_log("jepa: a lewm predictor needs jepa.pred.action_dim > 0 (is %d) and "
             "jepa.pred.n_frames > 0 (is %d)\n", p.action_dim, p.n_frames);
    return false;
}

bool read_predictor(const jepa_gguf_reader & r, jepa_hparams & hp) {
    jepa_pred_hparams & p = hp.pred;
    p.kind_str = r.get_str("jepa.pred.kind", "");
    p.kind = jepa_pred_kind_from_string(p.kind_str);
    if (!p.present()) return true;
    p.out_dim = hp.enc.embed_dim;
    if (!read_all(r, p, PRED_INTS) || !read_all(r, p, PRED_FLOATS) || !read_all(r, p, PRED_BOOLS) ||
        !read_all(r, p, PRED_STRS) || !read_all(r, p, PRED_ACTS)) {
        return false;
    }
    if (p.head_dim == 0 && p.embed_dim % p.n_head != 0) {
        jepa_log("jepa: jepa.pred.embed_dim %d is not divisible by jepa.pred.n_head %d and there is "
                 "no jepa.pred.head_dim to say what the head width should be\n", p.embed_dim, p.n_head);
        return false;
    }
    if (p.rope_interpolate && p.rope_ref_grid < 1) {
        jepa_log("jepa: jepa.pred.rope_interpolate is set but jepa.pred.rope_ref_grid is %d\n", p.rope_ref_grid);
        return false;
    }
    switch (p.kind) {
        case JEPA_PRED_MASKED: return check_masked_predictor(p, hp.enc);
        case JEPA_PRED_AC:     return check_ac_predictor(p);
        case JEPA_PRED_LEWM:   return check_lewm_predictor(p);
        default:               return true;   // a kind this version cannot run: the encoder still can
    }
}

// Whether an array has its one entry per level.
bool per_level(const char * key, size_t n, size_t n_levels) {
    if (n == n_levels) return true;
    jepa_log("jepa: %s holds %zu values, expected one per level (%zu)\n", key, n, n_levels);
    return false;
}

bool read_hjepa(const jepa_gguf_reader & r, jepa_hparams & hp) {
    if (hp.family != JEPA_FAMILY_HJEPA) return true;
    jepa_hjepa_hparams & hj = hp.hjepa;
    const int64_t n_levels = r.get_int("jepa.hjepa.n_levels", 0);
    if (!in_range("jepa.hjepa.n_levels", n_levels, (int64_t) 1, (int64_t) JEPA_LIMIT_HJEPA_LEVELS)) return false;
    hj.present = true;
    hj.proj_kind = r.get_str("jepa.hjepa.proj_kind", "identity");
    if (!read_all(r, hj, HJEPA_INTS) || !read_all(r, hj, HJEPA_FLOATS)) return false;
    hj.levels.resize((size_t) n_levels);
    for (const auto & k : LEVEL_INTS) {
        const std::vector<int64_t> v = r.get_ints(k.key);
        if (!per_level(k.key, v.size(), hj.levels.size())) return false;
        for (size_t i = 0; i < v.size(); i++) {
            if (!in_range(k.key, v[i], (int64_t) k.lo, (int64_t) k.hi)) return false;
            hj.levels[i].*k.field = (int) v[i];
        }
    }
    for (const auto & k : LEVEL_STRS) {
        const std::vector<std::string> v = r.get_strs(k.key);
        if (!per_level(k.key, v.size(), hj.levels.size())) return false;
        for (size_t i = 0; i < v.size(); i++) hj.levels[i].*k.field = v[i];
    }
    return true;
}

bool read_head(const jepa_gguf_reader & r, jepa_hparams & hp) {
    jepa_head_hparams & h = hp.head;
    h.kind = r.get_str("jepa.head.kind", "none");
    h.present = h.kind != "none" && !h.kind.empty();
    if (!h.present) return true;
    h.labels = r.get_strs("jepa.head.labels");
    return read_all(r, h, HEAD_INTS) &&
           in_range("jepa.head.labels length", (int64_t) h.labels.size(), (int64_t) 0, (int64_t) JEPA_LIMIT_N_TOKENS);
}

// Three finite values, or the defaults when the key does not hold three.
bool read_rgb(const jepa_gguf_reader & r, const char * key, float (&out)[3], float lo, float hi) {
    const std::vector<float> v = r.get_floats(key);
    if (v.size() == 3) memcpy(out, v.data(), sizeof(out));
    return in_range(key, out[0], lo, hi) && in_range(key, out[1], lo, hi) && in_range(key, out[2], lo, hi);
}

bool read_preprocessing(const jepa_gguf_reader & r, jepa_hparams & hp) {
    jepa_pre_hparams & pre = hp.pre;
    pre.resize_short = pre.crop = hp.enc.img_size;
    return read_all(r, pre, PRE_INTS) && read_all(r, pre, PRE_FLOATS) && read_all(r, pre, PRE_STRS) &&
           read_rgb(r, "jepa.pre.mean", pre.mean, -1e6f, 1e6f) &&
           read_rgb(r, "jepa.pre.std", pre.std, 1e-9f, 1e6f);   // a zero std would divide every pixel by zero
}

}  // namespace

bool jepa_hparams_from_gguf(const gguf_context * gg, jepa_hparams & hp) {
    const jepa_gguf_reader r(gg);
    const int64_t n_kv = gguf_get_n_kv(gg);
    for (int64_t i = 0; i < n_kv; i++) {
        const char * key = gguf_get_key(gg, i);
        if (strncmp(key, "general.", 8) == 0 || strncmp(key, "jepa.", 5) == 0) {
            hp.raw_kv.emplace_back(key, r.render(i));
        }
    }
    return read_general(r, hp) && read_encoder(r, hp) && read_predictor(r, hp) && read_hjepa(r, hp) &&
           read_head(r, hp) && read_preprocessing(r, hp);
}
