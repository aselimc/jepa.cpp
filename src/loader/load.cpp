// jepa_model_load: the metadata, then the tensors onto the backend, then what they have to look like.
#include "core/api-guard.h"
#include "core/device.h"
#include "core/log.h"
#include "jepa.h"
#include "loader/loader.h"
#include "ggml-cpu.h"

#include <cinttypes>
#include <cstdio>

namespace {

// 64-bit absolute seek / size. `fseek`+`ftell` take a `long`, which is 32-bit on Windows: the 2.5 GB
// I-JEPA ViT-H f32 file would fail to load there (tools/jepa-quantize.cpp carries the same pair).
int seek64(FILE * f, uint64_t offset) {
#ifdef _WIN32
    return _fseeki64(f, (long long) offset, SEEK_SET);
#else
    return fseeko(f, (off_t) offset, SEEK_SET);
#endif
}

int64_t file_size(FILE * f) {
#ifdef _WIN32
    if (_fseeki64(f, 0, SEEK_END) != 0) return -1;
    const int64_t n = _ftelli64(f);
#else
    if (fseeko(f, 0, SEEK_END) != 0) return -1;
    const int64_t n = (int64_t) ftello(f);
#endif
    return n;
}

// Every tensor has to be inside the file BEFORE anything is allocated. gguf_init_from_file with
// no_alloc = true validates the offsets against each other but never against the file's length,
// so a 4 KB file may legitimately parse as one that promises terabytes of weights — and the
// weight buffer is allocated from those promises, not from the bytes on disk.
bool check_extents(const gguf_context * gg, const ggml_context * meta, FILE * f, const char * path) {
    const int64_t fsize = file_size(f);
    const size_t data_offset = gguf_get_data_offset(gg);
    const int64_t n_tensors = gguf_get_n_tensors(gg);
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gg, i);
        const ggml_tensor * t = ggml_get_tensor(const_cast<ggml_context *>(meta), name);
        if (!t) {
            jepa_log("jepa: tensor %s missing from the metadata context\n", name);
            return false;
        }
        const uint64_t offs   = (uint64_t) data_offset + gguf_get_tensor_offset(gg, i);
        const uint64_t nbytes = (uint64_t) ggml_nbytes(t);
        if (fsize < 0 || offs > (uint64_t) fsize || nbytes > (uint64_t) fsize - offs) {
            jepa_log("jepa: tensor %s claims %" PRIu64 " bytes at offset %" PRIu64 ", past the end of "
                     "%s (%" PRId64 " bytes) — the file is truncated or its header is not describing it\n",
                     name, nbytes, offs, path, fsize);
            return false;
        }
    }
    return true;
}

// The backend, the buffer every tensor of m.ctx_w lives in, and the bytes. All of it dispatches
// through the backend interface, so putting the weights on a GPU is exactly this one choice of
// backend (docs/architecture.md "GPU backend"). Every context built from this model computes on it.
bool read_tensors(jepa_model & m, const gguf_context * gg, FILE * f, ggml_backend_dev_t dev) {
    m.backend.reset(m.device >= 0 ? ggml_backend_dev_init(dev, nullptr) : ggml_backend_cpu_init());
    if (!m.backend) {
        jepa_log("jepa: could not initialise the %s backend\n", ggml_backend_dev_name(dev));
        return false;
    }
    m.buf_w.reset(ggml_backend_alloc_ctx_tensors(m.ctx_w.get(), m.backend.get()));
    if (!m.buf_w) {
        jepa_log("jepa: ggml_backend_alloc_ctx_tensors() failed\n");
        return false;
    }
    ggml_backend_buffer_set_usage(m.buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    m.n_bytes_weights = ggml_backend_buffer_get_size(m.buf_w.get());

    const int64_t n_tensors = gguf_get_n_tensors(gg);
    const size_t data_offset = gguf_get_data_offset(gg);
    std::vector<uint8_t> buf;
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gg, i);
        ggml_tensor * t = ggml_get_tensor(m.ctx_w.get(), name);   // there: check_extents() has seen it
        const size_t nbytes = ggml_nbytes(t);
        const size_t offs = data_offset + gguf_get_tensor_offset(gg, i);
        buf.resize(nbytes);
        if (seek64(f, offs) != 0 || fread(buf.data(), 1, nbytes, f) != nbytes) {
            jepa_log("jepa: short read for tensor %s (%zu bytes @ %zu)\n", name, nbytes, offs);
            return false;
        }
        ggml_backend_tensor_set(t, buf.data(), 0, nbytes);
        m.tensors[name] = t;
    }
    return true;
}

// Point the model's named fields at its tensors; what is absent stays null.
void bind_tensors(jepa_model & m) {
    const jepa_enc_hparams & e = m.hp.enc;
    m.patch_embed_w = m.get("enc.patch_embed.weight");
    m.patch_embed_b = m.get("enc.patch_embed.bias");
    m.patch_embed_img_w = m.get("enc.patch_embed_img.weight");
    m.patch_embed_img_b = m.get("enc.patch_embed_img.bias");
    m.pos_embed  = m.get("enc.pos_embed");
    m.cls_token  = m.get("enc.cls_token");
    m.reg_tokens = m.get("enc.reg_tokens");
    m.mod_embed_img   = m.get("enc.mod_embed_img");
    m.mod_embed_video = m.get("enc.mod_embed_video");
    m.norm_w = m.get("enc.norm.weight");
    m.norm_b = m.get("enc.norm.bias");
    for (size_t k = 0; k < e.hier_layers.size(); k++) {
        std::string p = "enc.hier_norm." + std::to_string(k) + ".";
        m.hier_norms.emplace_back(m.get(p + "weight"), m.get(p + "bias"));
    }
    m.proj0_w = m.get("enc.proj.0.weight"); m.proj0_b = m.get("enc.proj.0.bias");
    m.proj2_w = m.get("enc.proj.2.weight"); m.proj2_b = m.get("enc.proj.2.bias");
    for (int i = 0; i < e.n_layer; i++) {
        m.enc_layers.push_back(jepa_layer_from_model(m, "enc.blk." + std::to_string(i) + "."));
    }
    if (m.hp.pred.present()) {
        for (int i = 0; i < m.hp.pred.n_layer; i++) {
            m.pred_layers.push_back(jepa_layer_from_model(m, "pred.blk." + std::to_string(i) + "."));
        }
    }
    if (m.hp.head.present) {
        for (int i = 0; i < m.hp.head.n_pool_layers; i++) {
            m.head_layers.push_back(jepa_layer_from_model(m, "head.blk." + std::to_string(i) + "."));
        }
    }
}

void log_summary(const jepa_model & m) {
    const jepa_enc_hparams & e = m.hp.enc;
    if (m.device >= 0) {
        size_t dfree = 0, dtotal = 0;
        ggml_backend_dev_memory(m.dev, &dfree, &dtotal);
        jepa_log("jepa: weights on %s (%s), %.1f MiB of %.0f MiB free\n",
                 ggml_backend_dev_name(m.dev), ggml_backend_dev_description(m.dev),
                 m.n_bytes_weights / (1024.0 * 1024.0), dtotal / (1024.0 * 1024.0));
    }
    jepa_log("jepa: loaded %s: family=%s name='%s' ftype=%s D=%d L=%d H=%d ffn=%d patch=%d tubelet=%d img=%d "
             "cls=%d pos=%s tensors=%zu weights=%.1f MiB\n",
             m.path.c_str(), m.hp.family_str.c_str(), m.hp.name.c_str(), jepa_file_type_name(m.hp.file_type),
             e.embed_dim, e.n_layer, e.n_head, e.ffn_dim, e.patch_size, e.tubelet_size, e.img_size,
             (int) e.cls_token, e.pos_type_str.c_str(), m.tensors.size(), m.n_bytes_weights / (1024.0 * 1024.0));
}

}  // namespace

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
    const jepa_model_params mp = params ? *params : jepa_model_default_params();
    // Resolve the device before touching the file: a bad --gpu N should fail immediately.
    ggml_backend_dev_t dev = jepa_device_get(mp.device);
    if (!dev) return nullptr;

    auto m = std::make_unique<jepa_model>();
    // one (unallocated) ggml_tensor per GGUF tensor
    ggml_context * meta = nullptr;
    gguf_init_params ip;
    ip.no_alloc = true;
    ip.ctx = &meta;
    const jepa_gguf_context_ptr gguf(gguf_init_from_file(gguf_path, ip));
    m->ctx_w.reset(meta);
    if (!gguf) {
        jepa_log("jepa: cannot open GGUF %s\n", gguf_path);
        return nullptr;
    }
    m->path   = gguf_path;
    m->device = mp.device;
    m->dev    = mp.device >= 0 ? dev : nullptr;
    if (!jepa_hparams_from_gguf(gguf.get(), m->hp)) return nullptr;

    const jepa_file_ptr f(fopen(gguf_path, "rb"));
    if (!f) {
        jepa_log("jepa: cannot open %s for tensor data\n", gguf_path);
        return nullptr;
    }
    if (!check_extents(gguf.get(), m->ctx_w.get(), f.get(), gguf_path)) return nullptr;
    if (!read_tensors(*m, gguf.get(), f.get(), dev)) return nullptr;
    bind_tensors(*m);
    if (!jepa_validate_tensors(*m)) return nullptr;
    if (m->hp.hjepa.present && !jepa_hjepa_bind(*m)) return nullptr;
    if (mp.verbose) log_summary(*m);
    return m.release();
} JEPA_API_CATCH(nullptr)
