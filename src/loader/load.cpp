// jepa_model_load: the metadata, then the tensors onto the backend, then their dtypes and shapes.

#include "loader/loader.h"
#include "core/api-guard.h"
#include "core/device.h"
#include "core/log.h"
#include "jepa.h"
#include "ggml-cpu.h"

#include <cinttypes>
#include <cstdio>
#include <initializer_list>

static bool check_shape(const jepa_model & m, const char * name, int64_t ne0, int64_t ne1 = -1) {
    ggml_tensor * t = m.get(name);
    if (!t) return true;  // optional tensors are checked by the builders
    bool ok = t->ne[0] == ne0 && (ne1 < 0 || t->ne[1] == ne1);
    if (!ok) {
        jepa_log("jepa: tensor %s has shape [%" PRId64 ", %" PRId64 "], expected [%" PRId64 ", %" PRId64 "]\n",
                 name, t->ne[0], t->ne[1], ne0, ne1 < 0 ? (int64_t) 1 : ne1);
    }
    return ok;
}

// Tensors that are added to, multiplied by or concatenated with the F32 activations rather than
// multiplied through mul_mat. ggml_concat and the elementwise ops require matching types, so an
// f16 CLS token in an otherwise f32 graph aborts inside the builder. Quantization never touches
// these — even a q4_k file keeps every norm, bias, token and position table in f32, because
// tools/jepa-quantize.cpp converts only the matmul weights — and docs/gguf-schema.md
// "Quantization rules" states it as a requirement, which is what this enforces.
static bool check_f32(const jepa_model & m, const std::string & name) {
    ggml_tensor * t = m.get(name);
    if (!t || t->type == GGML_TYPE_F32) return true;
    jepa_log("jepa: tensor %s is %s, but it is added to or concatenated with the f32 activations and "
             "has to be f32 (only the matmul weights may be quantized)\n", name.c_str(), ggml_type_name(t->type));
    return false;
}

// A vector: exactly `n` f32 values, whatever rank the file gave it. Every one of these reaches ggml
// as the right-hand side of a ggml_mul or ggml_add, which asserts on a length that cannot broadcast
// and on a type that does not match — so an unchecked norm weight is an abort inside the graph
// builder rather than an error. Absent is fine: the builders treat a missing weight or bias as
// "no affine term".
static bool check_vec(const jepa_model & m, const std::string & name, int64_t n) {
    ggml_tensor * t = m.get(name);
    if (!t) return true;
    bool ok = check_f32(m, name);
    if (ggml_nelements(t) != n) {
        jepa_log("jepa: tensor %s holds %" PRId64 " values, expected %" PRId64 "\n",
                 name.c_str(), ggml_nelements(t), n);
        ok = false;
    }
    return ok;
}

// Refuse a weight whose dtype this backend has no matrix-multiply kernel for. ggml's CPU mul_mat
// dispatches through type_traits_cpu[type].vec_dot, which is a null pointer for the types that are
// part of the format but not of any GEMM — the fuzzer produced an i32 ffn_up.weight and it is a
// call through address 0 inside ggml_compute_forward, not an error. ggml_backend_dev_supports_op is
// the same predicate jepa_graph_validate walks a GPU graph with; here it is asked once per distinct
// dtype in the file, on a probe mul_mat, before anything is built.
// ggml_backend_dev_supports_op is no help here: its MUL_MAT arm looks at src1 (the f32 activation)
// and says nothing about the weight's own dtype. So the rule is stated directly — every tensor in a
// jepa GGUF is a weight, a bias or a table, so every one of them is float or quantized. That
// excludes exactly the integer types, which is the class the fuzzer found.
static bool check_tensor_types(const jepa_model & m, ggml_backend_dev_t dev) {
    const bool on_cpu = !dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
    bool ok = true;
    for (const auto & kv : m.tensors) {
        const ggml_type ty = kv.second->type;
        if (ty == GGML_TYPE_F32) continue;                       // always fine, and the common case
        const bool numeric = ty == GGML_TYPE_F16 || ty == GGML_TYPE_BF16 || ggml_is_quantized(ty);
        // ...and on the CPU, ask the backend itself: mul_mat dispatches through
        // type_traits_cpu[type].vec_dot, which is a null pointer for a type with no GEMM kernel and
        // is therefore a call through address 0 rather than an error.
        const bool has_kernel = !on_cpu || ggml_get_type_traits_cpu(ty)->vec_dot != nullptr;
        if (!numeric || !has_kernel) {
            jepa_log("jepa: tensor %s has dtype %s, which is not a weight dtype this engine can "
                     "compute with (f32, f16, bf16 or a quantized type)\n", kv.first.c_str(), ggml_type_name(ty));
            ok = false;
        }
    }
    return ok;
}

// Every tensor jepa_build_block may touch, for one block. `inner` is n_head * head_dim, which is D
// for the encoder and the head and is not for the LeWM predictor (16 heads x 64 over a 192-d model).
static bool check_block_shapes(const jepa_model & m, const std::string & p, int64_t D, int64_t inner, int64_t ffn) {
    bool ok = true;
    ok &= check_shape(m, (p + "attn_qkv.weight").c_str(), D, 3 * inner);
    ok &= check_vec(m, p + "attn_qkv.bias", 3 * inner);
    ok &= check_shape(m, (p + "attn_q.weight").c_str(), D, inner);
    ok &= check_shape(m, (p + "attn_k.weight").c_str(), D, inner);
    ok &= check_shape(m, (p + "attn_v.weight").c_str(), D, inner);
    ok &= check_vec(m, p + "attn_q.bias", inner);
    ok &= check_vec(m, p + "attn_k.bias", inner);
    ok &= check_vec(m, p + "attn_v.bias", inner);
    ok &= check_shape(m, (p + "attn_out.weight").c_str(), inner, D);
    ok &= check_vec(m, p + "attn_out.bias", D);
    ok &= check_vec(m, p + "ln1.weight", D);
    ok &= check_vec(m, p + "ln1.bias", D);
    ok &= check_vec(m, p + "ln2.weight", D);
    ok &= check_vec(m, p + "ln2.bias", D);
    ok &= check_shape(m, (p + "ffn_up.weight").c_str(), D, ffn);
    ok &= check_vec(m, p + "ffn_up.bias", ffn);
    ok &= check_shape(m, (p + "ffn_down.weight").c_str(), ffn, D);
    ok &= check_vec(m, p + "ffn_down.bias", D);
    ok &= check_vec(m, p + "ls1", D);
    ok &= check_vec(m, p + "ls2", D);
    return ok;
}

// 64-bit absolute seek / size. `fseek`+`ftell` take a `long`, which is 32-bit on Windows: the 2.5 GB
// I-JEPA ViT-H f32 file would fail to load there (tools/jepa-quantize.cpp carries the same pair).
static int jepa_seek64(FILE * f, uint64_t offset) {
#ifdef _WIN32
    return _fseeki64(f, (long long) offset, SEEK_SET);
#else
    return fseeko(f, (off_t) offset, SEEK_SET);
#endif
}

static int64_t jepa_file_size(FILE * f) {
#ifdef _WIN32
    if (_fseeki64(f, 0, SEEK_END) != 0) return -1;
    const int64_t n = _ftelli64(f);
#else
    if (fseeko(f, 0, SEEK_END) != 0) return -1;
    const int64_t n = (int64_t) ftello(f);
#endif
    return n;
}

// Tensors the graph builders call m->require() for. require() aborts when a name is missing, which
// is the right behaviour for an internal invariant and the wrong one for a file the caller did not
// write — so the file is checked here instead, once, and refused with the missing name. Everything
// listed is unconditionally dereferenced by the builder named in the comment.
static bool require_tensors(const jepa_model & m, const char * what, std::initializer_list<const char *> names) {
    bool ok = true;
    for (const char * n : names) {
        if (!m.get(n)) {
            jepa_log("jepa: %s needs tensor '%s', which is not in %s\n", what, n, m.path.c_str());
            ok = false;
        }
    }
    return ok;
}

// A transformer block jepa_build_block can actually run: the two layer norms, the output and FFN
// projections and either a fused qkv or all three of q/k/v (jepa_build_qkv asserts on the rest).
static bool block_complete(const jepa_layer & L, const char * prefix, int i) {
    if (L.ln1_w && L.ln2_w && L.out_w && L.up_w && L.down_w && (L.qkv_w || (L.q_w && L.k_w && L.v_w))) return true;
    jepa_log("jepa: block %d is incomplete (%s%d.*): needs ln1/ln2/attn_out/ffn_up/ffn_down and "
             "attn_qkv or attn_q+attn_k+attn_v\n", i, prefix, i);
    return false;
}

jepa_model_params jepa_model_default_params(void) {
    jepa_model_params p;
    p.verbose = false;
    p.device  = jepa_device_from_env();
    return p;
}

jepa_model * jepa_model_load(const char * gguf_path, bool verbose) {
    jepa_model_params p = jepa_model_default_params();
    p.verbose = verbose;
    return jepa_model_load_ex(gguf_path, &p);
}

jepa_model * jepa_model_load_ex(const char * gguf_path, const jepa_model_params * params) try {
    if (!gguf_path || !*gguf_path) {
        // Otherwise this reaches fopen(nullptr) and a "%s" of a null pointer, both undefined even
        // though glibc happens to print "(null)".
        jepa_log("jepa: jepa_model_load: no path given\n");
        return nullptr;
    }
    jepa_model_params defaults = jepa_model_default_params();
    const jepa_model_params & mp = params ? *params : defaults;
    const bool verbose = mp.verbose;
    // Resolve the device before touching the file: a bad --gpu N should fail immediately.
    ggml_backend_dev_t dev = jepa_device_get(mp.device);
    if (!dev) return nullptr;

    gguf_init_params ip;
    ip.no_alloc = true;
    ggml_context * meta = nullptr;
    ip.ctx = &meta;
    const jepa_gguf_context_ptr gguf(gguf_init_from_file(gguf_path, ip));
    jepa_ggml_context_ptr ctx_meta(meta);
    const gguf_context * gg = gguf.get();
    if (!gg) {
        jepa_log("jepa: cannot open GGUF %s\n", gguf_path);
        return nullptr;
    }

    auto m = std::make_unique<jepa_model>();
    m->path = gguf_path;
    if (!jepa_hparams_from_gguf(gg, m->hp)) return nullptr;

    // Every tensor has to be inside the file BEFORE anything is allocated. gguf_init_from_file with
    // no_alloc = true validates the offsets against each other but never against the file's length,
    // so a 4 KB file may legitimately parse as one that promises terabytes of weights — and the
    // weight buffer below is allocated from those promises, not from the bytes on disk.
    {
        const jepa_file_ptr probe(fopen(gguf_path, "rb"));
        if (!probe) {
            jepa_log("jepa: cannot open %s for tensor data\n", gguf_path);
            return nullptr;
        }
        const int64_t fsize = jepa_file_size(probe.get());
        const size_t data_offset = gguf_get_data_offset(gg);
        const int64_t n_tensors = gguf_get_n_tensors(gg);
        for (int64_t i = 0; i < n_tensors; i++) {
            const char * name = gguf_get_tensor_name(gg, i);
            ggml_tensor * t = ggml_get_tensor(ctx_meta.get(), name);
            if (!t) {
                jepa_log("jepa: tensor %s missing from the metadata context\n", name);
                return nullptr;
            }
            const uint64_t offs   = (uint64_t) data_offset + gguf_get_tensor_offset(gg, i);
            const uint64_t nbytes = (uint64_t) ggml_nbytes(t);
            if (fsize < 0 || offs > (uint64_t) fsize || nbytes > (uint64_t) fsize - offs) {
                jepa_log("jepa: tensor %s claims %" PRIu64 " bytes at offset %" PRIu64 ", past the end of "
                         "%s (%" PRId64 " bytes) — the file is truncated or its header is not describing it\n",
                         name, nbytes, offs, gguf_path, fsize);
                return nullptr;
            }
        }
    }

    // tensors: ctx_meta already holds one (unallocated) ggml_tensor per GGUF tensor.
    // ggml_backend_alloc_ctx_tensors + ggml_backend_tensor_set below both dispatch through the
    // backend interface, so putting the weights on a GPU is exactly this one choice of backend
    // (docs/architecture.md "GPU backend"). Every context built from this model computes on it.
    m->device  = mp.device;
    m->dev     = mp.device >= 0 ? dev : nullptr;
    m->backend.reset(mp.device >= 0 ? ggml_backend_dev_init(dev, nullptr) : ggml_backend_cpu_init());
    if (!m->backend) {
        jepa_log("jepa: could not initialise the %s backend\n", ggml_backend_dev_name(dev));
        return nullptr;
    }
    m->ctx_w = std::move(ctx_meta);
    m->buf_w.reset(ggml_backend_alloc_ctx_tensors(m->ctx_w.get(), m->backend.get()));
    if (!m->buf_w) {
        jepa_log("jepa: ggml_backend_alloc_ctx_tensors() failed\n");
        return nullptr;
    }
    ggml_backend_buffer_set_usage(m->buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    m->n_bytes_weights = ggml_backend_buffer_get_size(m->buf_w.get());

    const jepa_file_ptr f(fopen(gguf_path, "rb"));
    if (!f) {
        jepa_log("jepa: cannot reopen %s for tensor data\n", gguf_path);
        return nullptr;
    }
    const int64_t n_tensors = gguf_get_n_tensors(gg);
    const size_t data_offset = gguf_get_data_offset(gg);
    std::vector<uint8_t> buf;
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gg, i);
        ggml_tensor * t = ggml_get_tensor(m->ctx_w.get(), name);
        if (!t) {
            jepa_log("jepa: tensor %s missing from the metadata context\n", name);
            return nullptr;
        }
        const size_t nbytes = ggml_nbytes(t);
        const size_t offs = data_offset + gguf_get_tensor_offset(gg, i);
        buf.resize(nbytes);
        if (jepa_seek64(f.get(), offs) != 0 || fread(buf.data(), 1, nbytes, f.get()) != nbytes) {
            jepa_log("jepa: short read for tensor %s (%zu bytes @ %zu)\n", name, nbytes, offs);
            return nullptr;
        }
        ggml_backend_tensor_set(t, buf.data(), 0, nbytes);
        m->tensors[name] = t;
    }

    // wire up the encoder
    const jepa_enc_hparams & e = m->hp.enc;
    m->patch_embed_w = m->get("enc.patch_embed.weight");
    m->patch_embed_b = m->get("enc.patch_embed.bias");
    m->patch_embed_img_w = m->get("enc.patch_embed_img.weight");
    m->patch_embed_img_b = m->get("enc.patch_embed_img.bias");
    m->pos_embed  = m->get("enc.pos_embed");
    m->cls_token  = m->get("enc.cls_token");
    m->reg_tokens = m->get("enc.reg_tokens");
    m->mod_embed_img   = m->get("enc.mod_embed_img");
    m->mod_embed_video = m->get("enc.mod_embed_video");
    m->norm_w = m->get("enc.norm.weight");
    m->norm_b = m->get("enc.norm.bias");
    for (size_t k = 0; k < e.hier_layers.size(); k++) {
        std::string p = "enc.hier_norm." + std::to_string(k) + ".";
        m->hier_norms.emplace_back(m->get(p + "weight"), m->get(p + "bias"));
    }
    m->proj0_w = m->get("enc.proj.0.weight"); m->proj0_b = m->get("enc.proj.0.bias");
    m->proj2_w = m->get("enc.proj.2.weight"); m->proj2_b = m->get("enc.proj.2.bias");
    for (int i = 0; i < e.n_layer; i++) {
        m->enc_layers.push_back(jepa_layer_from_model(*m, "enc.blk." + std::to_string(i) + "."));
    }
    if (m->hp.pred.present) {
        for (int i = 0; i < m->hp.pred.n_layer; i++) {
            m->pred_layers.push_back(jepa_layer_from_model(*m, "pred.blk." + std::to_string(i) + "."));
        }
    }
    if (m->hp.head.present) {
        for (int i = 0; i < m->hp.head.n_pool_layers; i++) {
            m->head_layers.push_back(jepa_layer_from_model(*m, "head.blk." + std::to_string(i) + "."));
        }
    }

    // sanity checks on the dtypes and the shapes we rely on
    bool ok = check_tensor_types(*m, dev);
    const int64_t D = e.embed_dim;
    const int64_t patch_in = (int64_t) e.in_chans * e.tubelet_size * e.patch_size * e.patch_size;
    if (!m->patch_embed_w) { jepa_log("jepa: enc.patch_embed.weight missing\n"); ok = false; }
    ok &= check_shape(*m, "enc.patch_embed.weight", patch_in, D);
    ok &= check_vec(*m, "enc.patch_embed.bias", D);
    // The V-JEPA 2.1 image tokenizer: the same rows minus the tubelet, and its output is added to
    // the modality vector, so its width has to be D as well (jepa_video_shape_for checks only ne[0]).
    ok &= check_shape(*m, "enc.patch_embed_img.weight", (int64_t) e.in_chans * e.patch_size * e.patch_size, D);
    ok &= check_vec(*m, "enc.patch_embed_img.bias", D);
    ok &= check_shape(*m, "enc.pos_embed", D);
    ok &= check_vec(*m, "enc.cls_token", D);
    ok &= check_vec(*m, "enc.norm.weight", D);
    ok &= check_vec(*m, "enc.norm.bias", D);
    ok &= check_vec(*m, "enc.mod_embed_img", D);
    ok &= check_vec(*m, "enc.mod_embed_video", D);
    ok &= check_shape(*m, "enc.reg_tokens", D);
    ok &= check_f32(*m, "enc.reg_tokens");
    ok &= check_f32(*m, "enc.pos_embed");
    ok &= check_shape(*m, "enc.proj.0.weight", D);
    ok &= check_vec(*m, "enc.proj.2.bias", D);
    if (m->proj0_w && m->proj2_w) {   // the LeWM projector: D -> hidden -> D
        ok &= check_vec(*m, "enc.proj.0.bias", m->proj0_w->ne[1]);
        ok &= check_shape(*m, "enc.proj.2.weight", m->proj0_w->ne[1], D);
    }
    for (int i = 0; i < e.n_layer && ok; i++) {
        std::string p = "enc.blk." + std::to_string(i) + ".";
        if (!block_complete(m->enc_layers[i], "enc.blk.", i)) { ok = false; break; }
        // the encoder's head_dim is embed_dim / n_head, so its attention inner width is D
        ok &= check_block_shapes(*m, p, D, D, e.ffn_dim);
    }
    if (e.cls_token && !m->cls_token) { jepa_log("jepa: cls_token=true but enc.cls_token missing\n"); ok = false; }
    if (e.n_registers > 0 && (!m->reg_tokens || m->reg_tokens->ne[1] != e.n_registers)) {
        // jepa_build_encoder_image asserts on this rather than returning, so it has to be a load error
        jepa_log("jepa: jepa.enc.n_registers is %d but enc.reg_tokens is %s\n", e.n_registers,
                 m->reg_tokens ? "a different shape" : "missing");
        ok = false;
    }
    if (m->pos_embed && !jepa_kv_range("enc.pos_embed rows", m->pos_embed->ne[1], 1, JEPA_LIMIT_N_TOKENS)) ok = false;

    if (m->hp.hjepa.present && ok) ok = jepa_hjepa_bind(*m);

    // Predictor and head: the graph builders reach for these through m->require(), which aborts.
    // Check them here so an incomplete file is a refused load rather than a crash on first use.
    const jepa_pred_hparams & p = m->hp.pred;
    if (p.present && p.kind == "masked") {
        ok &= require_tensors(*m, "the masked predictor", { "pred.mask_tokens", "pred.norm.weight", "pred.proj.weight" });
        if (!m->get("pred.embed.weight") && !(m->get("pred.embed.0.weight") && m->get("pred.embed.2.weight"))) {
            jepa_log("jepa: the masked predictor needs pred.embed.weight, or pred.embed.0.weight and "
                     "pred.embed.2.weight for the 2-layer form\n");
            ok = false;
        }
        if (p.modality_embed && !m->get("pred.mod_embed_video")) {
            jepa_log("jepa: jepa.pred.modality_embed is set but pred.mod_embed_video is missing\n");
            ok = false;
        }
    }
    // V-JEPA 2.1 hierarchical outputs: a predictor that reads several levels can only be fed by
    // jepa_encode_hier, so its level count, the encoder's and the first layer's width must agree.
    // Checked here because ggml_mul_mat asserts on a mismatch rather than returning.
    if (!e.hier_layers.empty()) {
        for (size_t k = 0; k < e.hier_layers.size(); k++) {
            if (e.hier_layers[k] < 0 || e.hier_layers[k] >= e.n_layer ||
                (k > 0 && e.hier_layers[k] <= e.hier_layers[k - 1])) {
                jepa_log("jepa: jepa.enc.hier_layers must be ascending layer ids below %d\n", e.n_layer);
                ok = false;
                break;
            }
            const std::string q = "enc.hier_norm." + std::to_string(k) + ".";
            ok &= check_vec(*m, q + "weight", D);
            ok &= check_vec(*m, q + "bias", D);
        }
    }
    if (p.present && p.kind == "masked") {
        if (p.hier_in() > 1 && jepa_model_n_hier(m.get()) != p.hier_in()) {
            jepa_log("jepa: the masked predictor reads %d encoder levels but this file provides %d\n",
                     p.hier_in(), jepa_model_n_hier(m.get()));
            ok = false;
        }
        if (ggml_tensor * e0 = m->get("pred.embed.0.weight")) {
            ok &= check_shape(*m, "pred.embed.0.weight", D * p.hier_in());
            ok &= check_vec(*m, "pred.embed.0.bias", e0->ne[1]);
            ok &= check_shape(*m, "pred.embed.2.weight", e0->ne[1], p.embed_dim);
            ok &= check_vec(*m, "pred.embed.2.bias", p.embed_dim);
        }
    }
    if (p.present && p.kind == "ac") {
        ok &= require_tensors(*m, "the AC predictor",
                              { "pred.embed.weight", "pred.action_embed.weight", "pred.state_embed.weight",
                                "pred.norm.weight", "pred.proj.weight" });
    }
    if (p.present && p.kind == "lewm") {
        ok &= require_tensors(*m, "the LeWM predictor",
                              { "pred.action_embed.0.weight", "pred.action_embed.2.weight",
                                "pred.norm.weight", "pred.proj.0.weight", "pred.proj.2.weight" });
    }
    if (p.present) {
        const int64_t Dp = p.embed_dim;
        const int64_t inner_p = (int64_t) p.n_head * p.head_dim_eff();
        for (int i = 0; i < p.n_layer && ok; i++) {
            const std::string q = "pred.blk." + std::to_string(i) + ".";
            if (!block_complete(m->pred_layers[i], "pred.blk.", i)) { ok = false; break; }
            if (p.kind == "lewm" && !m->pred_layers[i].adaln_w) {
                jepa_log("jepa: the LeWM predictor needs tensor '%sadaln.weight', which is not in %s\n",
                         q.c_str(), m->path.c_str());
                ok = false;
                break;
            }
            ok &= check_block_shapes(*m, q, Dp, inner_p, p.ffn_dim);
            ok &= check_shape(*m, (q + "adaln.weight").c_str(), Dp, 6 * Dp);
            ok &= check_vec(*m, q + "adaln.bias", 6 * Dp);
        }
        ok &= check_vec(*m, "pred.norm.weight", Dp);
        ok &= check_vec(*m, "pred.norm.bias", Dp);
        ok &= check_shape(*m, "pred.mask_tokens", Dp);
        ok &= check_f32(*m, "pred.mask_tokens");
        // jepa_build_predictor_masked views row `mask_index % n_mask_tokens` out of this tensor, so
        // a declared count larger than the tensor has is a view past its end.
        if (ggml_tensor * mt = m->get("pred.mask_tokens")) {
            if (p.n_mask_tokens > mt->ne[1]) {
                jepa_log("jepa: jepa.pred.n_mask_tokens is %d but pred.mask_tokens holds %" PRId64 " rows\n",
                         p.n_mask_tokens, mt->ne[1]);
                ok = false;
            }
        }
        ok &= check_vec(*m, "pred.mod_embed_img", Dp);
        ok &= check_vec(*m, "pred.mod_embed_video", Dp);
        ok &= check_shape(*m, "pred.pos_embed", Dp);
        ok &= check_f32(*m, "pred.pos_embed");
        // jepa_build_lewm takes the first T rows of this table, T <= jepa.pred.n_frames
        if (ggml_tensor * pe = m->get("pred.pos_embed")) {
            if (p.n_frames > pe->ne[1]) {
                jepa_log("jepa: jepa.pred.n_frames is %d but pred.pos_embed holds %" PRId64 " rows\n",
                         p.n_frames, pe->ne[1]);
                ok = false;
            }
        }
        // The action MLP has to land on the predictor width: action_dim -> hidden -> embed_dim,
        // and its second layer feeds the adaLN matmul, which asserts on a mismatch.
        if (ggml_tensor * a0 = m->get("pred.action_embed.0.weight")) {
            ok &= check_vec(*m, "pred.action_embed.0.bias", a0->ne[1]);
            ok &= check_shape(*m, "pred.action_embed.2.weight", a0->ne[1], Dp);
            ok &= check_vec(*m, "pred.action_embed.2.bias", Dp);
        }
        ok &= check_shape(*m, "pred.embed.weight", D, Dp);
        ok &= check_vec(*m, "pred.embed.bias", Dp);
        ok &= check_shape(*m, "pred.proj.weight", Dp, p.out_dim);
        ok &= check_vec(*m, "pred.proj.bias", p.out_dim);
        if (p.action_dim > 0) ok &= check_shape(*m, "pred.action_embed.0.weight", p.action_dim);
        // AC: single Linear per conditioning stream, action_dim/state_dim -> pred embed_dim. Both
        // feed a ggml_concat with the projected context rows, which asserts on a width mismatch.
        if (p.action_dim > 0) ok &= check_shape(*m, "pred.action_embed.weight", p.action_dim, Dp);
        if (p.state_dim  > 0) ok &= check_shape(*m, "pred.state_embed.weight",  p.state_dim,  Dp);
        ok &= check_vec(*m, "pred.action_embed.bias", Dp);
        ok &= check_vec(*m, "pred.state_embed.bias", Dp);
    }
    if (m->hp.head.present && m->hp.head.kind == "attentive_pool") {
        ok &= require_tensors(*m, "the attentive-pool head",
                              { "head.query", "head.xattn.ln_kv.weight", "head.xattn.q.weight",
                                "head.xattn.k.weight", "head.xattn.v.weight", "head.xattn.ln2.weight",
                                "head.xattn.ffn_up.weight", "head.xattn.ffn_down.weight", "head.cls.weight" });
        for (int i = 0; i < m->hp.head.n_pool_layers && ok; i++) {
            const std::string q = "head.blk." + std::to_string(i) + ".";
            if (!block_complete(m->head_layers[i], "head.blk.", i)) { ok = false; break; }
            ok &= check_block_shapes(*m, q, D, D, e.ffn_dim);
        }
        // the cross-attention pooler runs at the encoder width throughout
        ok &= check_vec(*m, "head.query", D);
        ok &= check_vec(*m, "head.xattn.ln_kv.weight", D);
        ok &= check_vec(*m, "head.xattn.ln_kv.bias", D);
        ok &= check_vec(*m, "head.xattn.ln2.weight", D);
        ok &= check_vec(*m, "head.xattn.ln2.bias", D);
        ok &= check_shape(*m, "head.xattn.q.weight", D, D);
        ok &= check_shape(*m, "head.xattn.k.weight", D, D);
        ok &= check_shape(*m, "head.xattn.v.weight", D, D);
        ok &= check_shape(*m, "head.xattn.ffn_up.weight", D);
        ok &= check_shape(*m, "head.cls.weight", D);
    }
    if (!ok) return nullptr;

    if (verbose) {
        if (m->device >= 0) {
            size_t dfree = 0, dtotal = 0;
            ggml_backend_dev_memory(m->dev, &dfree, &dtotal);
            jepa_log("jepa: weights on %s (%s), %.1f MiB of %.0f MiB free\n",
                     ggml_backend_dev_name(m->dev), ggml_backend_dev_description(m->dev),
                     m->n_bytes_weights / (1024.0 * 1024.0), dtotal / (1024.0 * 1024.0));
        }
        jepa_log("jepa: loaded %s: family=%s name='%s' ftype=%s D=%d L=%d H=%d ffn=%d patch=%d tubelet=%d img=%d "
                 "cls=%d pos=%s tensors=%zu weights=%.1f MiB\n",
                 gguf_path, m->hp.family_str.c_str(), m->hp.name.c_str(), jepa_file_type_name(m->hp.file_type),
                 e.embed_dim, e.n_layer, e.n_head, e.ffn_dim, e.patch_size, e.tubelet_size, e.img_size,
                 (int) e.cls_token, e.pos_type_str.c_str(), m->tensors.size(), m->n_bytes_weights / (1024.0 * 1024.0));
    }
    return m.release();
} JEPA_API_CATCH(nullptr)
