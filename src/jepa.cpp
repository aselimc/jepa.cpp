// jepa.cpp — core: context, graph builders (LN / linear / attention / block), image encoder graph,
// pooling and the LeWM projector. GGUF loading is in jepa-gguf.cpp, preprocessing in preprocess.cpp.
#include "jepa-internal.h"
#include "core/api-guard.h"
#include "core/output.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <thread>

// Diagnostics capture (jepa.h "APPEND-ONLY: diagnostics capture"). Every jepa_log line is teed into
// a thread-local buffer so a binding with no stderr to read can quote the reason a call failed.
// stderr still gets the line either way; the tee stops appending once the buffer is full so a
// runaway logger cannot grow it without bound.
static const size_t JEPA_ERROR_TEXT_MAX = 8192;
static thread_local std::string g_error_text;

void jepa_error_reset(void) { g_error_text.clear(); }
const char * jepa_error_text(void) { return g_error_text.c_str(); }

void jepa_log(const char * fmt, ...) noexcept {
    va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap);
    if (g_error_text.size() >= JEPA_ERROR_TEXT_MAX) return;
    char buf[1024];
    va_list ap2; va_start(ap2, fmt);
    const int n = vsnprintf(buf, sizeof(buf), fmt, ap2);
    va_end(ap2);
    if (n <= 0) return;
    try {
        g_error_text.append(buf, std::min((size_t) n, sizeof(buf) - 1));
        if (g_error_text.size() > JEPA_ERROR_TEXT_MAX) g_error_text.resize(JEPA_ERROR_TEXT_MAX);
    } catch (...) {
        // out of memory while saying so: the line is on stderr, only the copy is lost
    }
}

void jepa_report_exception(const char * fn) noexcept {
    try {
        throw;
    } catch (const std::bad_alloc &) {
        jepa_log("jepa: %s: out of memory\n", fn);
    } catch (const std::exception & e) {
        jepa_log("jepa: %s: %s\n", fn, e.what());
    } catch (...) {
        jepa_log("jepa: %s: unknown error\n", fn);
    }
}

bool jepa_rows::alloc(int64_t n_rows, int64_t dim) {
    const double bytes = (double) n_rows * (double) dim * sizeof(float);
    if (n_rows > 0 && dim > 0 && bytes < (double) SIZE_MAX) {
        data_.reset((float *) malloc((size_t) n_rows * (size_t) dim * sizeof(float)));
    }
    if (!data_) {
        jepa_log("jepa: could not allocate %.1f MiB for %lld output rows of %lld\n",
                 bytes / (1024.0 * 1024.0), (long long) n_rows, (long long) dim);
        return false;
    }
    n_rows_ = n_rows;
    dim_ = dim;
    return true;
}

int jepa_output_copy(jepa_output * out, const float * data, int64_t n_rows, int64_t dim) {
    jepa_rows rows;
    if (!rows.alloc(n_rows, dim)) return -1;
    memcpy(rows.data(), data, rows.n_bytes());
    rows.release_to(out);
    return 0;
}

const char * jepa_version(void) { return JEPA_VERSION; }
void jepa_print_system_info(void) {
    fprintf(stderr, "jepa.cpp %s | ggml | threads available: %d\n", JEPA_VERSION, (int) std::thread::hardware_concurrency());
}
jepa_context_params jepa_context_default_params(void) {
    jepa_context_params p;
    p.n_threads = 0;
    p.use_flash_attn = true;
    p.verbose = false;
    p.flash_kv = JEPA_KV_AUTO;
    return p;
}

// ---------------------------------------------------------------------------------------------
// devices (docs/architecture.md "GPU backend")
// ---------------------------------------------------------------------------------------------
// The registry API is backend-agnostic, so a Vulkan / Metal / ROCm build would light up here with
// no further change -- subject to that backend building at all: -DGGML_VULKAN=ON additionally needs
// glslc and the Vulkan/SPIRV headers at configure time. With GGML_BACKEND_DL off (our case) the backends register themselves at
// static-init time and ggml_backend_load_all() is a no-op; it is called anyway so a DL build works.
const std::vector<ggml_backend_dev_t> & jepa_gpu_devices() {
    static std::vector<ggml_backend_dev_t> devs = [] {
        ggml_backend_load_all();
        std::vector<ggml_backend_dev_t> v;
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const enum ggml_backend_dev_type t = ggml_backend_dev_type(d);
            if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) v.push_back(d);
        }
        return v;
    }();
    return devs;
}

ggml_backend_dev_t jepa_device_get(int device) {
    if (device < 0) return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    const std::vector<ggml_backend_dev_t> & devs = jepa_gpu_devices();
    if (device >= (int) devs.size()) {
        if (devs.empty()) {
            jepa_log("jepa: no GPU device is available — this build has no GPU backend "
                     "(configure with -DJEPA_CUDA=ON) or no GPU was detected\n");
        } else {
            jepa_log("jepa: GPU device %d does not exist (%d available: 0..%d)\n",
                     device, (int) devs.size(), (int) devs.size() - 1);
        }
        return nullptr;
    }
    return devs[device];
}

int jepa_device_count(void) try {
    return (int) jepa_gpu_devices().size();
} JEPA_API_CATCH(0)

const char * jepa_device_name(int device) try {
    ggml_backend_dev_t d = jepa_device_get(device);
    return d ? ggml_backend_dev_name(d) : nullptr;
} JEPA_API_CATCH(nullptr)
const char * jepa_device_description(int device) try {
    ggml_backend_dev_t d = jepa_device_get(device);
    return d ? ggml_backend_dev_description(d) : nullptr;
} JEPA_API_CATCH(nullptr)
void jepa_device_memory(int device, size_t * free_bytes, size_t * total_bytes) try {
    size_t f = 0, t = 0;
    ggml_backend_dev_t d = jepa_device_get(device);
    if (d) ggml_backend_dev_memory(d, &f, &t);
    if (free_bytes)  *free_bytes  = f;
    if (total_bytes) *total_bytes = t;
} JEPA_API_CATCH_VOID

// $JEPA_DEVICE: "cpu" | "cuda:N" | "gpu:N" | "N" (bare index). Anything else is reported and
// ignored, so a typo degrades to the CPU with a message rather than silently.
int jepa_device_from_env(void) try {
    const char * s = getenv("JEPA_DEVICE");
    if (!s || !*s) return -1;
    std::string v(s);
    for (char & c : v) c = (char) tolower((unsigned char) c);
    if (v == "cpu") return -1;
    size_t p = v.find(':');
    std::string head = p == std::string::npos ? v : v.substr(0, p);
    std::string tail = p == std::string::npos ? "" : v.substr(p + 1);
    if (head == "cuda" || head == "gpu") {
        const int n = tail.empty() ? 0 : atoi(tail.c_str());
        return n >= 0 ? n : -1;
    }
    if (p == std::string::npos && !v.empty() && v.find_first_not_of("0123456789") == std::string::npos) {
        return atoi(v.c_str());
    }
    // One-shot, and any number of threads may reach it at once (the parser runs once per model and
    // once per context). exchange() makes "have I said this already?" one atomic step, so the line
    // is emitted exactly once and there is no data race for TSAN to find — docs/architecture.md
    // "Robustness".
    static std::atomic<bool> warned_device{false};
    if (!warned_device.exchange(true)) {
        jepa_log("jepa: ignoring JEPA_DEVICE='%s' (expected cpu, cuda:N, gpu:N or a bare device index)\n", s);
    }
    return -1;
} JEPA_API_CATCH(-1)

// Whether a GPU context built for `fam` marks every mul_mat GGML_PREC_F32 by default.
//
// Two measurements decide each family, both on docs/performance.md ("Accumulation precision on a
// GPU") and both from committed artifacts. First, the family's GPU parity tier with f16
// accumulation: `tests/results/gpu-prec.json` runs test-parity over every fixture sample of every
// dtype at both settings, and the tiers themselves are unchanged. Second, the speed: f16
// accumulation is a win only where the GEMM is small enough for cuBLAS's F32-output conversion to
// matter, and a loss on long sequences.
//
// Only f16 weights are affected at all. A quantized file takes mmq, which never reaches cuBLAS, and
// ggml's "F32" path is TF32 by way of CUBLAS_GEMM_DEFAULT_TENSOR_OP and cannot be made strict from
// here; the flash-attention accumulator is set separately and is always GGML_PREC_F32.
//
//   ijepa     f32 — f16 accumulation FAILS the image f16 tier (worst token 0.8938 against the 0.90
//                   bar, rel_max 0.2021 against 0.15, on coco_000000039769), for the largest
//                   speed-up in the table: 15.88 -> 8.92 ms. The gate wins.
//   vjepa2    f32 — FAILS the video f16 tier (token-map mean 0.9887 against 0.99, rel_max 0.6953
//                   against 0.5, on bowling). Covers ViT-L, the SSv2 classifier, ViT-g and the
//                   2-AC encoder; 47.54 -> 38.42 ms at 2048 tokens if it had passed.
//   vjepa2_1  f32 — passes every tier, but only its 576-token image shape is faster (4.55 -> 3.53
//                   ms); its 4 608- and 18 432-token clips lose 2-4 %, and clips are the shapes
//                   this family exists for. $JEPA_GPU_PREC=f16 is there for the image case.
//   lewm      f32 — passes every tier with no time to gain: f16 accumulation measures consistently
//                   slower at this size, 0.878-0.881 ms against 0.850-0.853 over four alternating
//                   launches of each, on a 257-token encode that is launch-bound anyway.
//   hfvit     f16 — passes every tier with room (token map 0.999994 -> 0.999988 mean, rel_max
//                   5.8e-03 -> 6.3e-03) and gains 1.11x (1.132 -> 1.018 ms).
//   levjepa   f16 — passes every tier with room (rel_max 4.1e-03 -> 1.6e-02 against a 0.62 bar)
//                   and gains 1.06x (89.85 -> 84.72 ms at 3 137 tokens).
//   vjepa     f32 — no released weights and no fixtures, so nothing is measured: it keeps the
//                   conservative setting.
bool jepa_gpu_prec_f32_default(jepa_family_id fam) {
    switch (fam) {
        case JEPA_FAMILY_HFVIT:
        case JEPA_FAMILY_LEVJEPA:
            return false;
        default:
            return true;
    }
}

// ---------------------------------------------------------------------------------------------
// context
// ---------------------------------------------------------------------------------------------
jepa_context * jepa_context_new(jepa_model * model, jepa_context_params params) try {
    if (!model) return nullptr;
    auto ctx = std::make_unique<jepa_context>();
    ctx->model  = model;
    ctx->params = params;
    ctx->n_threads = params.n_threads > 0 ? params.n_threads : (int) std::thread::hardware_concurrency();
    if (ctx->n_threads < 1) ctx->n_threads = 1;
    // The compute backend is the model's: weights and activations must share one address space,
    // and a split graph is a bug rather than a feature here (docs/architecture.md "GPU
    // backend"). There is no
    // way to ask for a different one, so a model/context device mismatch cannot be constructed.
    ctx->is_gpu = model->device >= 0;
    if (ctx->is_gpu) {
        ctx->dev = model->dev;
        ctx->backend.reset(ggml_backend_dev_init(ctx->dev, nullptr));
        if (!ctx->backend) {
            jepa_log("jepa: ggml_backend_dev_init(%s) failed\n", ggml_backend_dev_name(ctx->dev));
            return nullptr;
        }
    } else {
        ctx->backend.reset(ggml_backend_cpu_init());
        if (!ctx->backend) {
            jepa_log("jepa: ggml_backend_cpu_init() failed\n");
            return nullptr;
        }
        ctx->dev = ggml_backend_get_device(ctx->backend.get());
        ggml_backend_cpu_set_n_threads(ctx->backend.get(), ctx->n_threads);
    }
    // Graph validation (jepa_graph_validate): mandatory on a GPU, opt-in on the CPU.
    ctx->validate_graph = ctx->is_gpu;
    if (const char * s = getenv("JEPA_VALIDATE_GRAPH")) ctx->validate_graph = atoi(s) != 0;
    // GGML_PREC_F32 mul_mat: a GPU default decided per family, off on the CPU where it means
    // nothing. $JEPA_GPU_PREC selects either value explicitly; docs/architecture.md "Attention and
    // precision" and docs/performance.md "Accumulation precision on a GPU" carry the measurements.
    ctx->prec_f32 = ctx->is_gpu && jepa_gpu_prec_f32_default(model->hp.family);
    if (const char * s = getenv("JEPA_GPU_PREC")) {
        if (strcmp(s, "f16") == 0)      ctx->prec_f32 = false;
        else if (strcmp(s, "f32") == 0) ctx->prec_f32 = true;
        else jepa_log("jepa: ignoring JEPA_GPU_PREC='%s' (expected f16 or f32)\n", s);
    }
    ctx->galloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(ctx->backend.get())));
    // encoder batching knobs, overridable without touching the caller (JEPA_MAX_BATCH=1 = no batching)
    if (const char * s = getenv("JEPA_MAX_BATCH")) {
        const int v = atoi(s);
        if (v > 0) ctx->max_batch = v;
    }
    if (const char * s = getenv("JEPA_MAX_GRAPH_MIB")) {
        const long long v = atoll(s);
        if (v > 0) ctx->max_graph_bytes = (size_t) v << 20;
    }
    return ctx.release();
} JEPA_API_CATCH(nullptr)

void jepa_context_set_max_batch(jepa_context * ctx, int n) {
    if (ctx) ctx->max_batch = n > 0 ? n : 0;
}
int jepa_context_max_batch(const jepa_context * ctx) {
    if (!ctx) return 0;
    return ctx->max_batch > 0 ? ctx->max_batch : JEPA_DEFAULT_MAX_BATCH;
}
int jepa_context_last_batch(const jepa_context * ctx) { return ctx ? ctx->last_batch : 0; }

void jepa_context_set_mul_mat_prec_f32(jepa_context * ctx, bool on) { if (ctx) ctx->prec_f32 = on; }
bool jepa_context_mul_mat_prec_f32(const jepa_context * ctx)        { return ctx && ctx->prec_f32; }

void jepa_context_free(jepa_context * ctx) { delete ctx; }

int    jepa_context_n_threads(const jepa_context * ctx)       { return ctx ? ctx->n_threads : 0; }
double jepa_context_last_compute_ms(const jepa_context * ctx) { return ctx ? ctx->last_compute_ms : 0.0; }

// ---------------------------------------------------------------------------------------------
// graph execution
// ---------------------------------------------------------------------------------------------
void jepa_graph_begin(jepa_context * ctx, size_t max_nodes) {
    jepa_mul_mat_prec_f32 = ctx->prec_f32;   // read by jepa_build_linear while this graph is built
    if (max_nodes < 64) max_nodes = 64;
    const size_t mem = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false) + 4096;
    ctx->ctx_g.reset();   // before graph_meta, which its tensors live in, may move
    ctx->gf = nullptr;
    ctx->graph_meta.resize(mem);
    ggml_init_params ip = { mem, ctx->graph_meta.data(), true };
    ctx->ctx_g.reset(ggml_init(ip));
    ctx->gf = ggml_new_graph_custom(ctx->ctx_g.get(), max_nodes, false);
    ctx->graph_max_nodes = max_nodes;
}

// docs/architecture.md "GPU backend": ggml_backend_cuda_graph_compute walks the graph and calls
// ggml_cuda_compute_forward on every node without ever consulting supports_op — that predicate is
// wired only into the *device* interface, which only ggml_backend_sched reads. A node the backend
// cannot really run (the classic being ggml_roll on a strided view, whose CUDA kernel indexes as
// if the tensor were contiguous) therefore produces no error, no warning and a wrong answer. This
// walk is what turns that into a loud failure, and what makes qualifying a new backend one run.
// ggml's own predicate, which is static in ggml-backend.cpp (same four ops).
static bool jepa_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

bool jepa_graph_validate(jepa_context * ctx) {
    if (!ctx->validate_graph || !ctx->dev) return true;
    const int n = ggml_graph_n_nodes(ctx->gf);
    int n_bad = 0;
    for (int i = 0; i < n; i++) {
        ggml_tensor * node = ggml_graph_node(ctx->gf, i);
        // view ops are pure metadata and never dispatch a kernel
        if (node->op == GGML_OP_NONE || jepa_is_view_op(node->op)) continue;
        if (ggml_backend_dev_supports_op(ctx->dev, node)) continue;
        if (++n_bad <= 8) {   // enough to identify the pattern; the count below has the rest
            const ggml_tensor * s0 = node->src[0];
            jepa_log("jepa: node %d '%s' (%s, %s [%lld,%lld,%lld,%lld]) is not supported by %s"
                     "%s\n",
                     i, node->name, ggml_op_name(node->op), ggml_type_name(node->type),
                     (long long) node->ne[0], (long long) node->ne[1],
                     (long long) node->ne[2], (long long) node->ne[3],
                     ggml_backend_dev_name(ctx->dev),
                     s0 && !ggml_is_contiguous(s0) ? "  [src0 is not contiguous]" : "");
        }
    }
    if (n_bad > 0) {
        jepa_log("jepa: %d of %d graph nodes cannot run on %s — refusing to compute, because this "
                 "backend would silently produce a wrong answer "
                 "(docs/architecture.md 'GPU backend'). Run on the CPU, or fix the graph.\n", n_bad, n, ggml_backend_dev_name(ctx->dev));
        return false;
    }
    return true;
}

bool jepa_graph_alloc(jepa_context * ctx) {
    if (!jepa_graph_validate(ctx)) return false;
    if (!ggml_gallocr_alloc_graph(ctx->galloc.get(), ctx->gf)) {
        jepa_log("jepa: ggml_gallocr_alloc_graph failed (%d nodes)\n", ggml_graph_n_nodes(ctx->gf));
        return false;
    }
    return true;
}

int jepa_graph_compute(jepa_context * ctx) {
    auto t0 = std::chrono::steady_clock::now();
    ggml_status st = ggml_backend_graph_compute(ctx->backend.get(), ctx->gf);
    auto t1 = std::chrono::steady_clock::now();
    ctx->last_compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (st != GGML_STATUS_SUCCESS) {
        jepa_log("jepa: ggml_backend_graph_compute failed (status %d)\n", (int) st);
        return -1;
    }
    return 0;
}

int jepa_graph_run(jepa_context * ctx, ggml_tensor * inp, const float * inp_data, size_t inp_bytes,
                   ggml_tensor * out_t, std::vector<float> & out) {
    ggml_build_forward_expand(ctx->gf, out_t);
    if (!jepa_graph_alloc(ctx)) return -1;
    if (inp && inp_data) {
        if (inp_bytes != ggml_nbytes(inp)) {
            jepa_log("jepa: input size mismatch (%zu vs tensor %zu bytes)\n", inp_bytes, ggml_nbytes(inp));
            return -1;
        }
        ggml_backend_tensor_set(inp, inp_data, 0, inp_bytes);
    }
    if (jepa_graph_compute(ctx) != 0) return -1;
    out.resize((size_t) ggml_nelements(out_t));
    if (out_t->type != GGML_TYPE_F32) {
        jepa_log("jepa: output tensor is not F32\n");
        return -1;
    }
    ggml_backend_tensor_get(out_t, out.data(), 0, ggml_nbytes(out_t));
    return 0;
}

// ---------------------------------------------------------------------------------------------
// graph builders
// ---------------------------------------------------------------------------------------------
ggml_tensor * jepa_build_layer_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
    x = ggml_norm(ctx, x, eps);
    if (w) x = ggml_mul(ctx, x, w);
    if (b) x = ggml_add(ctx, x, b);
    return x;
}

thread_local bool jepa_mul_mat_prec_f32 = false;

ggml_tensor * jepa_build_linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b) {
    x = ggml_mul_mat(ctx, w, x);
    // On CUDA an f16 weight otherwise runs cuBLAS at CUBLAS_COMPUTE_16F *and* (on Ada, where
    // prefer_f32_output is off) writes the GEMM output as half — F16 accumulation over a 1024- to
    // 5120-long reduction. GGML_PREC_F32 is a no-op on the CPU and on quantized weights (they never
    // reach cuBLAS), and it does not touch f32 weights either, whose "F32" path is TF32 by way of
    // the CUBLAS_GEMM_DEFAULT_TENSOR_OP algo enum and cannot be made strict from here at all.
    if (jepa_mul_mat_prec_f32) ggml_mul_mat_set_prec(x, GGML_PREC_F32);
    if (b) x = ggml_add(ctx, x, b);
    return x;
}

ggml_tensor * jepa_build_act(ggml_context * ctx, ggml_tensor * x, jepa_act_id act) {
    switch (act) {
        case JEPA_ACT_GELU_ERF:  return ggml_gelu_erf(ctx, x);
        case JEPA_ACT_GELU_TANH: return ggml_gelu(ctx, x);
        case JEPA_ACT_SILU:      return ggml_silu(ctx, x);
        case JEPA_ACT_RELU:      return ggml_relu(ctx, x);
    }
    return x;
}

ggml_tensor * jepa_build_mlp2(ggml_context * ctx, ggml_tensor * x,
                              ggml_tensor * w1, ggml_tensor * b1, ggml_tensor * w2, ggml_tensor * b2, jepa_act_id act) {
    x = jepa_build_linear(ctx, x, w1, b1);
    x = jepa_build_act(ctx, x, act);
    return jepa_build_linear(ctx, x, w2, b2);
}

void jepa_build_qkv(ggml_context * ctx, ggml_tensor * x, const jepa_layer & L, int n_head, int head_dim,
                    ggml_tensor ** q, ggml_tensor ** k, ggml_tensor ** v) {
    const int64_t N = x->ne[1];
    const int64_t B = x->ne[2];                                        // batched items (1 = one sequence)
    const int64_t inner = (int64_t) n_head * head_dim;
    if (L.qkv_w) {
        ggml_tensor * qkv = jepa_build_linear(ctx, x, L.qkv_w, L.qkv_b);   // [3*inner, N, B]
        GGML_ASSERT(qkv->ne[0] == 3 * inner);
        const size_t es = ggml_element_size(qkv);
        // [head_dim, n_head, N, B]; for B == 1 these are byte-for-byte the old ggml_view_3d views
        // (view_3d sets nb[3] = nb[2]*ne[2] = qkv->nb[2], which is what is passed here).
        *q = ggml_view_4d(ctx, qkv, head_dim, n_head, N, B, head_dim * es, qkv->nb[1], qkv->nb[2], 0);
        *k = ggml_view_4d(ctx, qkv, head_dim, n_head, N, B, head_dim * es, qkv->nb[1], qkv->nb[2], inner * es);
        *v = ggml_view_4d(ctx, qkv, head_dim, n_head, N, B, head_dim * es, qkv->nb[1], qkv->nb[2], 2 * inner * es);
    } else {
        GGML_ASSERT(L.q_w && L.k_w && L.v_w);
        *q = ggml_reshape_4d(ctx, jepa_build_linear(ctx, x, L.q_w, L.q_b), head_dim, n_head, N, B);
        *k = ggml_reshape_4d(ctx, jepa_build_linear(ctx, x, L.k_w, L.k_b), head_dim, n_head, N, B);
        *v = ggml_reshape_4d(ctx, jepa_build_linear(ctx, x, L.v_w, L.v_b), head_dim, n_head, N, B);
    }
}

ggml_tensor * jepa_build_attention(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                                   const jepa_attn_opts & opts) {
    const int64_t hd = q->ne[0], n_head = q->ne[1], n_q = q->ne[2], B = q->ne[3];
    const float scale = opts.scale > 0.0f ? opts.scale : 1.0f / sqrtf((float) hd);
    // [hd, n_head, N, B] -> [hd, N, n_head, B]: the item index stays on ne[3], which both
    // ggml_flash_attn_ext and ggml_mul_mat iterate as an outer batch loop — no item ever sees
    // another item's keys (docs/ggml-notes.md §1: q/k/v [D, N, H, ne3], res [D, H, N, ne3]).
    ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
    ggml_tensor * kp = ggml_permute(ctx, k, 0, 2, 1, 3);
    ggml_tensor * vp = ggml_permute(ctx, v, 0, 2, 1, 3);
    if (opts.flash) {
        if (opts.kv_type != GGML_TYPE_F32) {
            kp = ggml_cast(ctx, kp, opts.kv_type);
            vp = ggml_cast(ctx, vp, opts.kv_type);
        }
        ggml_tensor * out = ggml_flash_attn_ext(ctx, qp, kp, vp, opts.mask, scale, 0.0f, 0.0f);  // [hd, n_head, n_q, B]
        ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
        return ggml_reshape_3d(ctx, out, hd * n_head, n_q, B);
    }
    // naive: softmax(k^T q * scale) v
    ggml_tensor * kq = ggml_mul_mat(ctx, kp, qp);                       // [n_kv, n_q, n_head, B]
    kq = ggml_soft_max_ext(ctx, kq, opts.mask, scale, 0.0f);
    ggml_tensor * vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3)); // [n_kv, hd, n_head, B]
    ggml_tensor * kqv = ggml_mul_mat(ctx, vt, kq);                      // [hd, n_q, n_head, B]
    ggml_tensor * out = ggml_cont(ctx, ggml_permute(ctx, kqv, 0, 2, 1, 3)); // [hd, n_head, n_q, B]
    return ggml_reshape_3d(ctx, out, hd * n_head, n_q, B);
}

ggml_tensor * jepa_build_block(ggml_context * ctx, ggml_tensor * x, const jepa_layer & L, const jepa_block_opts & opts) {
    const int64_t D = x->ne[0];
    const int n_head = opts.n_head;
    const int head_dim = opts.head_dim > 0 ? opts.head_dim : (int) (D / n_head);
    GGML_ASSERT(n_head > 0 && head_dim > 0);

    // attention
    ggml_tensor * h = jepa_build_layer_norm(ctx, x, L.ln1_w, L.ln1_b, opts.ln_eps);
    ggml_tensor * q, * k, * v;
    jepa_build_qkv(ctx, h, L, n_head, head_dim, &q, &k, &v);
    if (opts.qk_hook) {
        q = opts.qk_hook(ctx, q, false);
        k = opts.qk_hook(ctx, k, true);
    }
    ggml_tensor * a = jepa_build_attention(ctx, q, k, v, opts.attn);
    a = jepa_build_linear(ctx, a, L.out_w, L.out_b);
    if (L.ls1) a = ggml_mul(ctx, a, L.ls1);
    x = ggml_add(ctx, x, a);

    // ffn
    h = jepa_build_layer_norm(ctx, x, L.ln2_w, L.ln2_b, opts.ln_eps);
    ggml_tensor * f = jepa_build_linear(ctx, h, L.up_w, L.up_b);
    f = jepa_build_act(ctx, f, opts.act);
    f = jepa_build_linear(ctx, f, L.down_w, L.down_b);
    if (L.ls2) f = ggml_mul(ctx, f, L.ls2);
    x = ggml_add(ctx, x, f);
    return x;
}

// ---------------------------------------------------------------------------------------------
// host helpers
// ---------------------------------------------------------------------------------------------
int64_t jepa_patchify(const float * cthw, int C, int T, int H, int W, int patch, int tubelet,
                      std::vector<float> & rows, int * gt, int * gh, int * gw) {
    const int GT = T / tubelet, GH = H / patch, GW = W / patch;
    const int64_t N = (int64_t) GT * GH * GW;
    const int64_t K = (int64_t) C * tubelet * patch * patch;
    rows.resize((size_t) N * K);
    for (int t = 0; t < GT; t++) {
        for (int h = 0; h < GH; h++) {
            for (int w = 0; w < GW; w++) {
                float * row = rows.data() + ((int64_t) t * GH * GW + (int64_t) h * GW + w) * K;
                int64_t o = 0;
                for (int c = 0; c < C; c++) {
                    for (int tt = 0; tt < tubelet; tt++) {
                        const int64_t plane = ((int64_t) c * T + (int64_t) t * tubelet + tt) * H * W;
                        for (int py = 0; py < patch; py++) {
                            const float * src = cthw + plane + (int64_t) (h * patch + py) * W + (int64_t) w * patch;
                            memcpy(row + o, src, patch * sizeof(float));
                            o += patch;
                        }
                    }
                }
            }
        }
    }
    if (gt) *gt = GT;
    if (gh) *gh = GH;
    if (gw) *gw = GW;
    return N;
}

// ---------------------------------------------------------------------------------------------
// image encoder graph (ijepa / hfvit / lewm)
// ---------------------------------------------------------------------------------------------
ggml_type jepa_context_kv_type(const jepa_context * ctx) {
    // On a GPU the F32-K/V policy cannot be honoured and asking for it only costs a conversion
    // pass. ggml_cuda_flash_attn_ext_get_alloc_size / launch_fattn set need_f16_K = need_f16_V for
    // the MMA and tile kernels and convert an F32 K or V into a scratch buffer before the kernel
    // runs, and the MMA kernel's PV accumulator is half2 regardless; ggml_flash_attn_ext_set_prec
    // is likewise a no-op there (only mul_mat reads it). docs/architecture.md "Attention and
    // precision": the two
    // settings agreeing to three digits (rel 5.21e-03 vs 5.25e-03) with F32 K/V *slower*. The
    // honest F32 attention path on a GPU is --no-flash, which is free at I-JEPA's 256 tokens and
    // 2.8x at 2048, and whose score matrix is 4*N^2*H bytes.
    if (ctx->is_gpu) {
        if (ctx->params.flash_kv == JEPA_KV_F32) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true)) {
                jepa_log("jepa: F32 K/V was requested but no GPU flash-attention kernel keeps K/V in F32 — "
                         "they are converted to F16 before the kernel runs and the PV accumulator is F16 "
                         "either way (docs/architecture.md 'Attention and precision'). Use "
                         "--no-flash for an F32 attention path.\n");
            }
        }
        return GGML_TYPE_F16;
    }
    switch (ctx->params.flash_kv) {
        case JEPA_KV_F16: return GGML_TYPE_F16;
        case JEPA_KV_F32: return GGML_TYPE_F32;
        default:          return ctx->model->hp.file_type == 0 ? GGML_TYPE_F32 : GGML_TYPE_F16;
    }
}

bool jepa_gpu_flash_ok(const jepa_context * ctx, int head_dim) {
    if (!ctx->is_gpu) return true;
    // The one gap at jepa.cpp's shapes. ggml_cuda_get_best_fattn_kernel (fattn.cu) switches on
    // K->ne[0] over {40,64,72,80,96,112,128,192,256,320,512,576} and returns
    // BEST_FATTN_KERNEL_NONE in default: — 32 is in none of the MMA, vec or tile instantiations.
    // It hits the V-JEPA 2 / 2.1 masked predictors (384-d, 12 heads) and nothing else: the encoders
    // are head_dim 64 (ViT-L/B) or 80 (I-JEPA ViT-H), and the LeWM predictor is 64.
    if (head_dim != 32) return true;
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
        jepa_log("jepa: no GPU flash-attention kernel exists at head_dim 32, so this predictor uses the "
                 "naive mul_mat + soft_max_ext path (fully F32, and supported) — "
                 "docs/architecture.md 'GPU backend'\n");
    }
    return false;
}

bool jepa_gpu_naive_attn_fits(const jepa_context * ctx, int64_t n_rows, int n_head, const char * what) {
    if (!ctx->is_gpu || n_rows <= 0 || n_head <= 0) return true;
    // The naive path materialises the [n_kv, n_q, n_head] F32 score matrix; the graph allocator
    // reuses that block for the softmax output, so 4*N^2*H is the real peak
    // (docs/architecture.md "GPU backend";
    // measured 0.76 GiB at N=4096, H=12 against 4*4096^2*12 = 0.75 GiB).
    const double bytes = 4.0 * (double) n_rows * (double) n_rows * (double) n_head;
    size_t dfree = 0, dtotal = 0;
    ggml_backend_dev_memory(ctx->dev, &dfree, &dtotal);
    const double budget = 0.85 * (double) dfree;   // leave room for the weights already resident
    if (bytes <= budget) return true;
    jepa_log("jepa: %s needs a %.1f GiB attention score matrix (%lld rows x %d heads, F32) but only "
             "%.1f GiB is free on %s. head_dim 32 has no GPU flash kernel, so there is no smaller "
             "form of this graph — run this shape on the CPU (docs/architecture.md 'GPU backend').\n",
             what, bytes / (1024.0 * 1024.0 * 1024.0), (long long) n_rows, n_head,
             (double) dfree / (1024.0 * 1024.0 * 1024.0), ggml_backend_dev_name(ctx->dev));
    return false;
}

static jepa_block_opts encoder_block_opts(const jepa_context * ctx) {
    const jepa_enc_hparams & e = ctx->model->hp.enc;
    jepa_block_opts o;
    o.ln_eps = e.ln_eps;
    o.act = e.act;
    o.n_head = e.n_head;
    o.head_dim = e.head_dim();
    o.attn.flash = ctx->params.use_flash_attn;
    o.attn.kv_type = jepa_context_kv_type(ctx);
    return o;
}

ggml_tensor * jepa_build_encoder_image(jepa_context * ctx, ggml_tensor * inp, int gh, int gw) {
    const jepa_model * m = ctx->model;
    const jepa_enc_hparams & e = m->hp.enc;
    ggml_context * g = ctx->ctx_g.get();
    const int64_t D = e.embed_dim;
    const int64_t n_patches = (int64_t) gh * gw;
    const int64_t B = inp->ne[2];      // items in this graph; every tensor below carries them on ne[2]
    GGML_ASSERT(inp->ne[1] == n_patches);

    ggml_tensor * x = jepa_build_linear(g, inp, m->patch_embed_w, m->patch_embed_b);   // [D, N, B]
    // The prefix tokens are the same vector for every item, but ggml_concat wants matching ne[2],
    // so they are broadcast to [D, n_prefix, B] first (a copy; B == 1 keeps the old op sequence).
    if (e.n_registers > 0) {
        GGML_ASSERT(m->reg_tokens && m->reg_tokens->ne[1] == e.n_registers);
        ggml_tensor * reg = m->reg_tokens;
        if (B > 1) reg = ggml_repeat_4d(g, reg, D, e.n_registers, B, 1);
        x = ggml_concat(g, reg, x, 1);
    }
    if (e.cls_token) {
        ggml_tensor * cls = ggml_reshape_2d(g, m->cls_token, D, 1);
        if (B > 1) cls = ggml_repeat_4d(g, cls, D, 1, B, 1);
        x = ggml_concat(g, cls, x, 1);
    }
    if (m->pos_embed) {
        if (m->pos_embed->ne[1] != x->ne[1]) {
            jepa_log("jepa: token grid %dx%d (+%d prefix) = %lld tokens does not match enc.pos_embed (%lld rows); "
                     "position-table interpolation is not implemented yet — feed a %dx%d input\n",
                     gh, gw, (int) (x->ne[1] - n_patches), (long long) x->ne[1], (long long) m->pos_embed->ne[1],
                     e.img_size, e.img_size);
            return nullptr;
        }
        x = ggml_add(g, x, m->pos_embed);
    }
    const jepa_block_opts opts = encoder_block_opts(ctx);
    for (int i = 0; i < e.n_layer; i++) {
        x = jepa_build_block(g, x, m->enc_layers[i], opts);
    }
    x = jepa_build_layer_norm(g, x, m->norm_w, m->norm_b, e.ln_eps);
    ggml_set_name(x, "last_hidden_state");
    ggml_set_output(x);
    return x;
}

static size_t encoder_graph_nodes(const jepa_model * m) {
    return (size_t) m->hp.enc.n_layer * 40 + 64;
}

// Rough peak of the ggml activation arena for one encoder graph of `n` items x `n_tokens` tokens:
// the fused qkv (3D wide), the FFN hidden (ffn_dim) and a handful of D-wide residuals/norms alive at
// the same time, all F32. It is a deliberate *ceiling* — the real arena reuses blocks, so measured
// peak RSS grows by ~3.0 MiB per LeJEPA item against the 4.3 MiB predicted here, and ~11.5 MiB per
// I-JEPA ViT-H item against 18.8 MiB. That is all a "this B is absurd" guard needs.
static size_t encoder_graph_bytes(const jepa_model * m, int64_t n, int64_t n_tokens) {
    const jepa_enc_hparams & e = m->hp.enc;
    const double per_token = 3.0 * e.embed_dim + (double) e.ffn_dim + 8.0 * e.embed_dim;
    const double bytes = (double) n * (double) n_tokens * per_token * sizeof(float);
    return bytes >= (double) SIZE_MAX ? SIZE_MAX : (size_t) bytes;
}

// One graph for up to ctx->max_batch (batch, frame) slices. The image families have no temporal
// dimension, so every slice is an independent sequence: it gets its own column of the ggml batch
// dimension (ne[2] on [D, N, B] activations, ne[3] on the [head_dim, N, n_head, B] attention
// tensors), which both ggml_mul_mat and ggml_flash_attn_ext iterate as an outer loop. No item ever
// attends to another item's tokens, and every per-item dot product runs over exactly the same
// values in the same order as the B == 1 graph — hence the bit-identical rows tests/test-batch.cpp
// asserts. Output rows stay concatenated in (batch, frame) order.
static int jepa_encode_image(jepa_context * ctx, const jepa_input * in, jepa_output * out) {
    const jepa_model * m = ctx->model;
    const jepa_enc_hparams & e = m->hp.enc;
    if (in->height % e.patch_size != 0 || in->width % e.patch_size != 0) {
        jepa_log("jepa: input %dx%d is not a multiple of the patch size %d\n", in->height, in->width, e.patch_size);
        return -1;
    }
    const int gh = in->height / e.patch_size, gw = in->width / e.patch_size;
    const int64_t n_patches = (int64_t) gh * gw;
    const int64_t n_tokens  = n_patches + (e.cls_token ? 1 : 0) + e.n_registers;
    const int64_t D = e.embed_dim;
    const int64_t K = (int64_t) e.in_chans * e.patch_size * e.patch_size;
    const int64_t n_items = (int64_t) in->n_batch * in->n_frames;
    const size_t  plane = (size_t) in->height * in->width;

    // how many items go into one graph
    int64_t bmax = ctx->max_batch > 0 ? ctx->max_batch : JEPA_DEFAULT_MAX_BATCH;
    if (bmax > n_items) bmax = n_items;
    const size_t budget = ctx->max_graph_bytes ? ctx->max_graph_bytes : JEPA_DEFAULT_MAX_GRAPH_BYTES;
    if (encoder_graph_bytes(m, bmax, n_tokens) > budget) {
        // shrink rather than fail when a single item still fits — only a genuinely absurd request errors
        while (bmax > 1 && encoder_graph_bytes(m, bmax, n_tokens) > budget) bmax /= 2;
        const double mib = 1024.0 * 1024.0;
        if (encoder_graph_bytes(m, 1, n_tokens) > budget) {
            jepa_log("jepa: one %lld-token item of '%s' needs about %.1f MiB of graph activations, over the "
                     "%.1f MiB limit — raise $JEPA_MAX_GRAPH_MIB or feed fewer/smaller items\n",
                     (long long) n_tokens, m->hp.name.c_str(),
                     (double) encoder_graph_bytes(m, 1, n_tokens) / mib, (double) budget / mib);
            return -1;
        }
        if (ctx->params.verbose) {
            jepa_log("jepa: batch capped at %lld items (~%.1f MiB of graph activations, limit %.1f MiB)\n",
                     (long long) bmax, (double) encoder_graph_bytes(m, bmax, n_tokens) / mib,
                     (double) budget / mib);
        }
    }

    // In double, because `n_items * n_tokens` is exactly the multiply that would overflow: both
    // factors are the caller's and int64 wraps silently into a small, wrong allocation.
    if ((double) n_items * (double) n_tokens * (double) D * sizeof(float) >= (double) SIZE_MAX) {
        jepa_log("jepa: %lld items x %lld tokens x %lld dims does not fit in memory\n",
                 (long long) n_items, (long long) n_tokens, (long long) D);
        return -1;
    }
    const int64_t out_rows = n_items * n_tokens;
    if (out_rows <= 0) {
        jepa_log("jepa: %lld items x %lld tokens is not a positive row count\n",
                 (long long) n_items, (long long) n_tokens);
        return -1;
    }
    jepa_rows res;
    if (!res.alloc(out_rows, D)) return -1;

    std::vector<float> chw((size_t) e.in_chans * plane), rows, batch_rows;
    double total_ms = 0;
    for (int64_t base = 0; base < n_items; base += bmax) {
        const int64_t nb = std::min(bmax, n_items - base);
        batch_rows.resize((size_t) nb * n_patches * K);
        for (int64_t j = 0; j < nb; j++) {
            const int64_t item = base + j, b = item / in->n_frames, t = item % in->n_frames;
            // gather the (b, t) slice into CHW
            for (int c = 0; c < e.in_chans; c++) {
                const float * src = in->data + (((size_t) b * in->n_chans + c) * in->n_frames + t) * plane;
                memcpy(chw.data() + (size_t) c * plane, src, plane * sizeof(float));
            }
            jepa_patchify(chw.data(), e.in_chans, 1, in->height, in->width, e.patch_size, 1, rows, nullptr, nullptr, nullptr);
            memcpy(batch_rows.data() + (size_t) j * n_patches * K, rows.data(), rows.size() * sizeof(float));
        }

        jepa_graph_begin(ctx, encoder_graph_nodes(m));
        ggml_tensor * inp = ggml_new_tensor_3d(ctx->ctx_g.get(), GGML_TYPE_F32, K, n_patches, nb);
        ggml_set_name(inp, "patches");
        ggml_set_input(inp);
        ggml_tensor * y = jepa_build_encoder_image(ctx, inp, gh, gw);   // [D, n_tokens, nb]
        if (!y) return -1;
        ggml_build_forward_expand(ctx->gf, y);
        if (!jepa_graph_alloc(ctx)) return -1;
        GGML_ASSERT(batch_rows.size() * sizeof(float) == ggml_nbytes(inp));
        GGML_ASSERT(y->type == GGML_TYPE_F32);
        ggml_backend_tensor_set(inp, batch_rows.data(), 0, batch_rows.size() * sizeof(float));
        if (jepa_graph_compute(ctx) != 0) return -1;
        total_ms += ctx->last_compute_ms;
        // y is contiguous [D, n_tokens, nb], i.e. exactly nb * n_tokens rows of D in item order
        ggml_backend_tensor_get(y, res.data() + (size_t) base * n_tokens * D, 0,
                                (size_t) nb * n_tokens * D * sizeof(float));
    }
    ctx->last_batch = (int) bmax;
    ctx->last_compute_ms = total_ms;
    res.release_to(out);
    return 0;
}

// ---------------------------------------------------------------------------------------------
// video encoder (V-JEPA 2 / V-JEPA 2.1 / LeVJEPA)
// ---------------------------------------------------------------------------------------------
// What the families share: tubelet patchify -> one mul_mat, 3-D RoPE on q/k of every block
// (host-side cos/sin tables uploaded once per input shape, src/rope3d.*), final enc.norm.
// V-JEPA 2.1 adds the 1-frame image tokenizer (enc.patch_embed_img) and the img/video modality
// vector added to every token.  LeVJEPA adds a CLS token in front of the patch tokens (with an
// identity row in the RoPE tables, because the reference rotates the patch rows only) and the
// block-causal attention mask below; its tubelet is 1, so a 16-frame clip is 16 token planes.
// Exact conventions: scripts/jepa_convert/VJEPA_NOTES.md S3-S4 and its numpy twin
// vjepa2_numpy_ref.py, plus the levjepa note in docs/gguf-schema.md and the numpy oracle
// scripts/jepa_convert/selftest.py::levjepa_encoder_forward.
bool jepa_video_shape_for(const jepa_model * m, int n_frames, int height, int width, jepa_video_shape & vs, bool log) {
    const jepa_enc_hparams & e = m->hp.enc;
    const int P = e.patch_size;
    if (P <= 0 || n_frames <= 0 || height <= 0 || width <= 0) return false;
    if (height % P != 0 || width % P != 0) {
        if (log) jepa_log("jepa: input %dx%d is not a multiple of the patch size %d\n", height, width, P);
        return false;
    }
    vs.image_path = false;
    vs.tubelet = e.tubelet_size > 0 ? e.tubelet_size : 1;
    if (n_frames == 1 && e.image_patch_embed && m->patch_embed_img_w) {
        // V-JEPA 2.1 native image path: 1x16x16 patches + the image modality vector.
        vs.image_path = true;
        vs.tubelet = 1;
    }
    if (n_frames % vs.tubelet != 0) {
        if (log) jepa_log("jepa: %d frames is not a multiple of the tubelet size %d (an image has to be fed to this "
                          "model as a %d-frame clip, i.e. repeated)\n", n_frames, vs.tubelet, vs.tubelet);
        return false;
    }
    vs.gt = n_frames / vs.tubelet;
    vs.gh = height / P;
    vs.gw = width / P;
    vs.n_prefix  = (e.cls_token ? 1 : 0) + e.n_registers;   // levjepa: the CLS row (see n_rows())
    vs.n_tokens  = (int64_t) vs.gt * vs.gh * vs.gw;
    vs.patch_dim = (int64_t) e.in_chans * vs.tubelet * P * P;
    ggml_tensor * pe = vs.image_path ? m->patch_embed_img_w : m->patch_embed_w;
    if (!pe || pe->ne[0] != vs.patch_dim) {
        if (log) jepa_log("jepa: patch embedding %s takes rows of %lld values, this shape needs %lld\n",
                          vs.image_path ? "enc.patch_embed_img.weight" : "enc.patch_embed.weight",
                          pe ? (long long) pe->ne[0] : 0LL, (long long) vs.patch_dim);
        return false;
    }
    // RoPE positions are decoded from the ACTUAL patch grid (what Meta's V-JEPA 2.1 does). HF's
    // VJEPA2RopeAttention instead hard-codes grid_size = crop_size / patch_size from the config
    // (modeling_vjepa2.py:235), so the two only agree at the checkpoint's native resolution.
    if (log && m->hp.family == JEPA_FAMILY_VJEPA2 && e.grid_size() > 0 && (vs.gh != e.grid_size() || vs.gw != e.grid_size())) {
        jepa_log("jepa: note: %dx%d gives a %dx%d patch grid, but this checkpoint was trained at %dx%d; RoPE "
                 "positions use the actual grid here, HF uses the config one, so the outputs will differ\n",
                 width, height, vs.gw, vs.gh, e.grid_size(), e.grid_size());
    }
    return true;
}

jepa_rope3d_params jepa_encoder_rope_params(const jepa_model * m, int gt, int gh, int gw) {
    const jepa_enc_hparams & e = m->hp.enc;
    jepa_rope3d_params rp;
    rp.grid_t = gt; rp.grid_h = gh; rp.grid_w = gw;
    rp.head_dim = e.head_dim();
    rp.theta = e.rope_theta;
    // "interleaved" = V-JEPA 2.1 (true rotation); "tiled" / unset = V-JEPA 2 (the HF/Meta layout).
    rp.variant = e.rope_freq_layout == "interleaved" ? JEPA_ROPE3D_VJEPA2_1 : JEPA_ROPE3D_VJEPA2;
    rp.interpolate = e.rope_interpolate;
    rp.train_grid_h = rp.train_grid_w = e.rope_ref_grid;
    return rp;
}

// Host side of the block-causal mask. F16 serves both consumers: ggml_flash_attn_ext requires it,
// ggml_soft_max_ext accepts it (docs/ggml-notes.md S2), so one buffer covers the flash and the
// naive path and both backends. The table is [n_kv, n_q] with the query on the row -- ne[0] is the
// key axis. It is built once per jepa_encode() call, shared by every layer and every clip of that
// call, and uploaded into the graph once per clip; it is not cached across calls.
//
// It is also the only R^2 term in this graph, which is what video_graph_bytes() budgets: R*R F16
// on the host plus the same again in the graph arena. 39 MiB at the released 16-frame shape
// (R = 3137), 600 MiB at 64 frames (R = 12545).
void jepa_block_causal_mask_f16(int gt, int gh, int gw, int n_prefix, std::vector<ggml_fp16_t> & out) {
    const int64_t tpf = (int64_t) gh * gw;                 // patch tokens per temporal slot
    const int64_t np  = n_prefix;
    const int64_t N   = np + (int64_t) gt * tpf;
    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f), ninf = ggml_fp32_to_fp16(-INFINITY);
    out.assign((size_t) N * N, ninf);
    for (int64_t i = 0; i < np; i++) {                     // prefix rows read the whole clip
        for (int64_t j = 0; j < N; j++) out[(size_t) i * N + j] = zero;
    }
    for (int64_t q = 0; q < N - np; q++) {                 // patch queries: same slot or earlier
        const int64_t fq = q / tpf;
        ggml_fp16_t * row = out.data() + (size_t) (np + q) * N;
        // the prefix columns stay -inf: the CLS is a read-only sink for the patch tokens
        for (int64_t k = 0; k <= fq; k++) {
            for (int64_t j = k * tpf; j < (k + 1) * tpf; j++) row[np + j] = zero;
        }
    }
}

ggml_tensor * jepa_build_encoder_video(jepa_context * ctx, ggml_tensor * inp,
                                       ggml_tensor * cos_t, ggml_tensor * sin_t, bool image_path,
                                       ggml_tensor * mask, bool hier) {
    const jepa_model * m = ctx->model;
    const jepa_enc_hparams & e = m->hp.enc;
    ggml_context * g = ctx->ctx_g.get();
    const int64_t D = e.embed_dim;

    ggml_tensor * pw = image_path ? m->patch_embed_img_w : m->patch_embed_w;
    ggml_tensor * pb = image_path ? m->patch_embed_img_b : m->patch_embed_b;
    ggml_tensor * x = jepa_build_linear(g, inp, pw, pb);                        // [D, N]
    if (e.modality_embed) {
        ggml_tensor * mod = image_path ? m->mod_embed_img : m->mod_embed_video;
        if (!mod) {
            jepa_log("jepa: jepa.enc.modality_embed is set but enc.mod_embed_%s is missing\n", image_path ? "img" : "video");
            return nullptr;
        }
        x = ggml_add(g, x, mod);
    }
    // levjepa: CLS goes in front of the patch tokens, after the patch embedding and with no
    // position information of any kind -- the RoPE tables carry an identity row for it instead
    // (jepa_encode_video). Video never batches, so no broadcast over ne[2] is needed here.
    if (e.n_registers > 0) {
        if (!m->reg_tokens || m->reg_tokens->ne[1] != e.n_registers) {
            jepa_log("jepa: jepa.enc.n_registers is %d but enc.reg_tokens is missing or mis-shaped\n", e.n_registers);
            return nullptr;
        }
        x = ggml_concat(g, m->reg_tokens, x, 1);
    }
    if (e.cls_token) {
        if (!m->cls_token) {
            jepa_log("jepa: jepa.enc.cls_token is set but enc.cls_token is missing\n");
            return nullptr;
        }
        x = ggml_concat(g, ggml_reshape_2d(g, m->cls_token, D, 1), x, 1);
    }
    jepa_block_opts opts = encoder_block_opts(ctx);
    opts.attn.mask = mask;
    opts.qk_hook = [cos_t, sin_t](ggml_context * c, ggml_tensor * t, bool /*is_k*/) {
        return jepa_rope3d_apply(c, t, cos_t, sin_t);   // q and k (not v), before the 1/sqrt(d) scale
    };
    ggml_tensor * levels = nullptr;
    for (int i = 0; i < e.n_layer; i++) {
        x = jepa_build_block(g, x, m->enc_layers[i], opts);
        if (!hier) continue;
        for (size_t k = 0; k < e.hier_layers.size(); k++) {
            if (e.hier_layers[k] != i) continue;
            ggml_tensor * lvl = jepa_build_layer_norm(g, x, m->hier_norms[k].first, m->hier_norms[k].second, e.ln_eps);
            levels = levels ? ggml_concat(g, levels, lvl, 0) : lvl;   // hier_layers is ascending (checked at load)
        }
    }
    if (hier) {
        ggml_set_name(levels, "hier_hidden_states");
        ggml_set_output(levels);
        return levels;
    }
    // 2.1: enc.norm is norms_block[-1], which is what VisionTransformer.forward returns.
    x = jepa_build_layer_norm(g, x, m->norm_w, m->norm_b, e.ln_eps);
    ggml_set_name(x, "last_hidden_state");
    ggml_set_output(x);
    return x;
}

static size_t video_graph_nodes(const jepa_model * m) {
    // ~40 nodes per block: LN 3 + qkv 2 + 3 views + 2x5 RoPE (src/rope3d.cpp) + attention 7 + out 2
    // + ffn 5 + 2 adds. The 96 is left as headroom, not a tight bound.
    return (size_t) m->hp.enc.n_layer * 96 + 256;
}

// Rough peak of one video encoder graph: the per-token activations of encoder_graph_bytes (video
// never batches, so always one item) plus, for a block-causal file, the R x R F16 attention mask
// counted twice -- the host buffer and the graph input it is uploaded to are alive at the same
// time. Everything else here is linear in R; the mask is not, and at 64 frames it is the larger
// half of the total.
static size_t video_graph_bytes(const jepa_model * m, int64_t n_rows, bool block_causal) {
    const size_t act = encoder_graph_bytes(m, 1, n_rows);
    if (!block_causal) return act;
    const double mask = 2.0 * 2.0 * (double) n_rows * (double) n_rows;   // host + device, 2 B/entry
    return mask >= (double) (SIZE_MAX - act) ? SIZE_MAX : act + (size_t) mask;
}

static int jepa_encode_video(jepa_context * ctx, const jepa_input * in, jepa_output * out, bool hier = false) {
    const jepa_model * m = ctx->model;
    const jepa_enc_hparams & e = m->hp.enc;
    jepa_video_shape vs;
    if (!jepa_video_shape_for(m, in->n_frames, in->height, in->width, vs, true)) return -1;
    if (ctx->params.verbose) {
        char prefix_note[48] = "";
        if (vs.n_prefix > 0) {
            snprintf(prefix_note, sizeof(prefix_note), " + %d prefix (CLS/registers)", vs.n_prefix);
        }
        jepa_log("jepa: %s path: %d frames %dx%d -> grid %dx%dx%d = %lld tokens%s (tubelet %d, patch %d)%s\n",
                 vs.image_path ? "image" : "video", in->n_frames, in->height, in->width, vs.gt, vs.gh, vs.gw,
                 (long long) vs.n_tokens, prefix_note, vs.tubelet, e.patch_size,
                 e.block_causal() ? ", block-causal attention" : "");
    }

    const int64_t D = hier ? (int64_t) e.embed_dim * (int64_t) e.hier_layers.size() : e.embed_dim;  // output width
    const int64_t N = vs.n_tokens;          // patch tokens: the RoPE grid and the patchify output
    const int64_t R = vs.n_rows();          // rows that actually go through the blocks (N + CLS)
    // --no-flash is the only honest F32 attention path on a GPU (docs/architecture.md
    // "Attention and precision") but its score
    // matrix is 4*N^2*H bytes — 0.30 GiB at 2048 tokens and 15 GiB at 18432. Say so before trying.
    if (!ctx->params.use_flash_attn &&
        !jepa_gpu_naive_attn_fits(ctx, R, e.n_head, "the video encoder with --no-flash")) return -1;

    // Same $JEPA_MAX_GRAPH_MIB budget jepa_encode_image applies, and for the same reason: a clip
    // long enough to be a mistake should say so rather than allocate. There is no batch to shrink
    // here, so an over-budget clip is a refusal.
    const double mib = 1024.0 * 1024.0;
    const size_t budget = ctx->max_graph_bytes ? ctx->max_graph_bytes : JEPA_DEFAULT_MAX_GRAPH_BYTES;
    // the hierarchical output keeps its levels and their running concatenation alive to the end
    const size_t need = video_graph_bytes(m, R, e.block_causal()) +
                        (hier ? (size_t) (2 * R * D) * sizeof(float) : 0);
    if (need > budget) {
        jepa_log("jepa: one %lld-row clip of '%s' needs about %.1f MiB of graph memory%s, over the "
                 "%.1f MiB limit — raise $JEPA_MAX_GRAPH_MIB or feed a shorter or smaller clip\n",
                 (long long) R, m->hp.name.c_str(), (double) need / mib,
                 e.block_causal() ? " (most of it the R x R attention mask, held on the host and on the device)" : "",
                 (double) budget / mib);
        return -1;
    }
    if (e.block_causal()) {
        const double mask_mib = 2.0 * (double) R * (double) R / mib;   // one copy
        static std::atomic<bool> warned_mask{false};
        if (mask_mib > 64.0 && !warned_mask.exchange(true)) {
            jepa_log("jepa: %lld rows put the block-causal attention mask at %.0f MiB (R x R F16), held "
                     "once on the host and once in the graph — it is the one part of this graph that "
                     "grows with the square of the clip length\n", (long long) R, mask_mib);
        }
    }
    const int64_t n_clips = in->n_batch;
    jepa_rows res;
    if (!res.alloc(n_clips * R, D)) return -1;

    // RoPE tables: identical for every clip of this shape, so build them once and upload per graph.
    // A prefix token is not on the grid and the reference never rotates it, so it gets an identity
    // row (cos 1, sin 0) rather than being fed a position — jepa_rope3d_apply stays untouched.
    std::vector<float> rope_cos, rope_sin;
    jepa_rope3d_tables(jepa_encoder_rope_params(m, vs.gt, vs.gh, vs.gw), rope_cos, rope_sin);
    const int hd = e.head_dim();
    if (vs.n_prefix > 0) {
        rope_cos.insert(rope_cos.begin(), (size_t) vs.n_prefix * hd, 1.0f);
        rope_sin.insert(rope_sin.begin(), (size_t) vs.n_prefix * hd, 0.0f);
    }

    // Block-causal attention (jepa.enc.attn_mode): one [R, R] F16 buffer shared by every layer and
    // every clip of this call, re-uploaded into each clip's graph.
    std::vector<ggml_fp16_t> mask_data;
    if (e.block_causal()) {
        jepa_block_causal_mask_f16(vs.gt, vs.gh, vs.gw, (int) vs.n_prefix, mask_data);
    }

    const size_t clip_floats = (size_t) in->n_chans * in->n_frames * in->height * in->width;
    std::vector<float> rows;
    double total_ms = 0;
    for (int64_t b = 0; b < n_clips; b++) {
        jepa_patchify(in->data + (size_t) b * clip_floats, in->n_chans, in->n_frames, in->height, in->width,
                      e.patch_size, vs.tubelet, rows, nullptr, nullptr, nullptr);

        jepa_graph_begin(ctx, video_graph_nodes(m));
        ggml_tensor * inp = ggml_new_tensor_2d(ctx->ctx_g.get(), GGML_TYPE_F32, vs.patch_dim, N);
        ggml_set_name(inp, "patches");
        ggml_set_input(inp);
        ggml_tensor * cos_t = ggml_new_tensor_3d(ctx->ctx_g.get(), GGML_TYPE_F32, hd, 1, R);
        ggml_tensor * sin_t = ggml_new_tensor_3d(ctx->ctx_g.get(), GGML_TYPE_F32, hd, 1, R);
        ggml_set_name(cos_t, "rope_cos"); ggml_set_input(cos_t);
        ggml_set_name(sin_t, "rope_sin"); ggml_set_input(sin_t);
        ggml_tensor * mask = nullptr;
        if (!mask_data.empty()) {
            mask = ggml_new_tensor_2d(ctx->ctx_g.get(), GGML_TYPE_F16, R, R);
            ggml_set_name(mask, "attn_mask");
            ggml_set_input(mask);
        }
        ggml_tensor * y = jepa_build_encoder_video(ctx, inp, cos_t, sin_t, vs.image_path, mask, hier);
        if (!y) return -1;
        ggml_build_forward_expand(ctx->gf, y);
        if (!jepa_graph_alloc(ctx)) return -1;
        ggml_backend_tensor_set(inp, rows.data(), 0, rows.size() * sizeof(float));
        ggml_backend_tensor_set(cos_t, rope_cos.data(), 0, rope_cos.size() * sizeof(float));
        ggml_backend_tensor_set(sin_t, rope_sin.data(), 0, rope_sin.size() * sizeof(float));
        if (mask) ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));
        if (jepa_graph_compute(ctx) != 0) return -1;
        total_ms += ctx->last_compute_ms;
        ggml_backend_tensor_get(y, res.data() + (size_t) b * R * D, 0, (size_t) R * D * sizeof(float));
    }
    ctx->last_batch = 1;      // still one clip per graph, see the note in jepa_encode()
    ctx->last_compute_ms = total_ms;
    res.release_to(out);
    return 0;
}

// ---------------------------------------------------------------------------------------------
// attentive-pool head (V-JEPA 2 video classifiers)
// ---------------------------------------------------------------------------------------------
// HF VJEPA2AttentivePooler + classifier, in this exact order (VJEPA_NOTES.md S2):
//   x = enc_out; for i in 0..n_pool_layers-1: x = block_i(x)        # plain self-attention, no RoPE
//   q0 = head.query (raw, un-normalised); kv = ln_kv(x)             # the LN is on K/V only
//   o  = softmax(q Wq^T (kv Wk^T)^T / sqrt(hd)) (kv Wv^T)           # NO output projection
//   y  = q0 + o ; y += ffn_down(gelu(ffn_up(ln2(y))))               # residual on the RAW query
//   logits = y Wcls^T + bcls                                        # no final norm
ggml_tensor * jepa_build_head(jepa_context * ctx, ggml_tensor * inp, ggml_tensor ** pooled_out) {
    const jepa_model * m = ctx->model;
    const jepa_enc_hparams & e = m->hp.enc;
    ggml_context * g = ctx->ctx_g.get();
    const int64_t D = e.embed_dim, N = inp->ne[1];
    const int n_head = e.n_head, hd = e.head_dim();

    ggml_tensor * x = inp;
    jepa_block_opts opts = encoder_block_opts(ctx);   // same ln_eps / act / heads, no RoPE hook
    for (size_t i = 0; i < m->head_layers.size(); i++) {
        x = jepa_build_block(g, x, m->head_layers[i], opts);
    }

    ggml_tensor * q0 = ggml_reshape_2d(g, m->require("head.query"), D, 1);
    ggml_tensor * kv = jepa_build_layer_norm(g, x, m->require("head.xattn.ln_kv.weight"),
                                             m->get("head.xattn.ln_kv.bias"), e.ln_eps);
    ggml_tensor * q = jepa_build_linear(g, q0, m->require("head.xattn.q.weight"), m->get("head.xattn.q.bias"));
    ggml_tensor * k = jepa_build_linear(g, kv, m->require("head.xattn.k.weight"), m->get("head.xattn.k.bias"));
    ggml_tensor * v = jepa_build_linear(g, kv, m->require("head.xattn.v.weight"), m->get("head.xattn.v.bias"));
    jepa_attn_opts ao;
    ao.flash = ctx->params.use_flash_attn;
    // N_q == 1 -> ggml's per-row kernel, which would round q and the PV accumulator to F16 with
    // F16 K/V (docs/ggml-notes.md S1). CPU-only: on CUDA the vec kernel converts an F32 K to F16
    // before it runs and accumulates PV in F16 anyway, so F32 there is a wasted pass
    // (docs/architecture.md "Attention and precision").
    ao.kv_type = ctx->is_gpu ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_tensor * o = jepa_build_attention(g, ggml_reshape_3d(g, q, hd, n_head, 1),
                                              ggml_reshape_3d(g, k, hd, n_head, N),
                                              ggml_reshape_3d(g, v, hd, n_head, N), ao);   // [D, 1]
    ggml_tensor * y = ggml_add(g, o, q0);                       // residual = the raw query token
    ggml_tensor * h = jepa_build_layer_norm(g, y, m->require("head.xattn.ln2.weight"), m->get("head.xattn.ln2.bias"), e.ln_eps);
    h = jepa_build_mlp2(g, h, m->require("head.xattn.ffn_up.weight"), m->get("head.xattn.ffn_up.bias"),
                        m->require("head.xattn.ffn_down.weight"), m->get("head.xattn.ffn_down.bias"), e.act);
    y = ggml_add(g, y, h);
    ggml_set_name(y, "pooled");
    ggml_set_output(y);
    if (pooled_out) *pooled_out = y;
    ggml_tensor * logits = jepa_build_linear(g, y, m->require("head.cls.weight"), m->get("head.cls.bias"));
    ggml_set_name(logits, "logits");
    ggml_set_output(logits);
    return logits;
}

int jepa_head_ex(jepa_context * ctx, const jepa_output * enc, jepa_output * pooled, jepa_output * logits) try {
    if (!ctx || !enc || !enc->data || enc->n_tokens <= 0) return -1;
    const jepa_model * m = ctx->model;
    if (!m->hp.head.present || m->hp.head.kind != "attentive_pool") {
        jepa_log("jepa: jepa_head: model '%s' has no attentive-pool head\n", m->hp.name.c_str());
        return -1;
    }
    if (enc->dim != m->hp.enc.embed_dim) {
        jepa_log("jepa: jepa_head: encoder rows are %lld wide, expected %d\n", (long long) enc->dim, m->hp.enc.embed_dim);
        return -1;
    }
    if ((double) enc->n_tokens * (double) enc->dim * sizeof(float) >= (double) SIZE_MAX) {
        jepa_log("jepa: jepa_head: %lld x %lld tokens do not fit in memory\n",
                 (long long) enc->n_tokens, (long long) enc->dim);
        return -1;
    }
    const int64_t D = enc->dim, N = enc->n_tokens;
    jepa_graph_begin(ctx, (size_t) m->hp.head.n_pool_layers * 64 + 128);
    ggml_tensor * inp = ggml_new_tensor_2d(ctx->ctx_g.get(), GGML_TYPE_F32, D, N);
    ggml_set_name(inp, "tokens");
    ggml_set_input(inp);
    ggml_tensor * pooled_t = nullptr;
    ggml_tensor * logits_t = jepa_build_head(ctx, inp, &pooled_t);
    if (!logits_t) return -1;
    ggml_build_forward_expand(ctx->gf, pooled_t);
    ggml_build_forward_expand(ctx->gf, logits_t);
    if (!jepa_graph_alloc(ctx)) return -1;
    ggml_backend_tensor_set(inp, enc->data, 0, (size_t) D * N * sizeof(float));
    if (jepa_graph_compute(ctx) != 0) return -1;
    // both or neither: a failure hands back no half-filled pair
    jepa_rows pooled_rows, logits_rows;
    if (pooled && !pooled_rows.alloc(1, D)) return -1;
    if (logits && !logits_rows.alloc(1, logits_t->ne[0])) return -1;
    if (pooled) {
        ggml_backend_tensor_get(pooled_t, pooled_rows.data(), 0, pooled_rows.n_bytes());
        pooled_rows.release_to(pooled);
    }
    if (logits) {
        ggml_backend_tensor_get(logits_t, logits_rows.data(), 0, logits_rows.n_bytes());
        logits_rows.release_to(logits);
    }
    return 0;
} JEPA_API_CATCH(-1)

// ---------------------------------------------------------------------------------------------
// small host helpers for the classification tools
// ---------------------------------------------------------------------------------------------
void jepa_softmax(const float * logits, int n, float * probs) {
    if (n <= 0 || !logits || !probs) return;
    float mx = logits[0];
    for (int i = 1; i < n; i++) mx = logits[i] > mx ? logits[i] : mx;
    double sum = 0;
    for (int i = 0; i < n; i++) { probs[i] = expf(logits[i] - mx); sum += probs[i]; }
    const float inv = (float) (1.0 / (sum > 0 ? sum : 1.0));
    for (int i = 0; i < n; i++) probs[i] *= inv;
}

int jepa_top_k(const float * logits, int n, int k, int32_t * idx) try {
    if (n <= 0 || k <= 0 || !logits || !idx) return 0;
    if (k > n) k = n;
    std::vector<int32_t> order(n);
    for (int i = 0; i < n; i++) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int32_t a, int32_t b) { return logits[a] != logits[b] ? logits[a] > logits[b] : a < b; });
    for (int i = 0; i < k; i++) idx[i] = order[i];
    return k;
} JEPA_API_CATCH(0)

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

// ---------------------------------------------------------------------------------------------
// jepa_encode: per-family dispatch
// ---------------------------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------------------------
// pooling / projector
// ---------------------------------------------------------------------------------------------
int jepa_pool_mean(const jepa_model * model, const jepa_output * enc, jepa_output * out) try {
    if (!model || !enc || !out || !enc->data) return -1;
    const int64_t skip = jepa_model_n_prefix_tokens(model);
    const int64_t D = enc->dim, n = enc->n_tokens - skip;
    // enc is a plain struct the caller fills in: a non-positive dim would become a huge size_t in
    // the calloc below, and a row count under the prefix would walk backwards through the buffer.
    if (D <= 0 || enc->n_tokens <= 0) {
        jepa_log("jepa: jepa_pool_mean: encoder output is [%lld tokens, %lld dims]\n",
                 (long long) enc->n_tokens, (long long) D);
        return -1;
    }
    if (n <= 0) return -1;
    jepa_rows mean;
    if (!mean.alloc(1, D)) return -1;
    std::vector<double> acc((size_t) D, 0.0);
    for (int64_t i = skip; i < enc->n_tokens; i++) {
        const float * row = enc->data + i * D;
        for (int64_t d = 0; d < D; d++) acc[d] += row[d];
    }
    for (int64_t d = 0; d < D; d++) mean.data()[d] = (float) (acc[d] / (double) n);
    mean.release_to(out);
    return 0;
} JEPA_API_CATCH(-1)

int jepa_pool_cls(const jepa_model * model, const jepa_output * enc, jepa_output * out) try {
    if (!model || !enc || !out || !enc->data) return -1;
    if (!model->hp.enc.cls_token) {
        jepa_log("jepa: jepa_pool_cls: model has no CLS token\n");
        return -1;
    }
    if (enc->dim <= 0 || enc->n_tokens < 1) {
        jepa_log("jepa: jepa_pool_cls: encoder output is [%lld tokens, %lld dims]\n",
                 (long long) enc->n_tokens, (long long) enc->dim);
        return -1;
    }
    return jepa_output_copy(out, enc->data, 1, enc->dim);
} JEPA_API_CATCH(-1)

int jepa_lewm_project_rows(jepa_context * ctx, const float * cls_rows, int n_rows, jepa_output * out) try {
    if (!ctx || !cls_rows || !out || n_rows <= 0) return -1;
    const jepa_model * m = ctx->model;
    if (!m->proj0_w || !m->proj2_w) {
        jepa_log("jepa: model has no enc.proj.* projector\n");
        return -1;
    }
    const int64_t D = m->hp.enc.embed_dim;
    if ((double) D * (double) n_rows * sizeof(float) >= (double) SIZE_MAX) {
        jepa_log("jepa: jepa_lewm_project_rows: %d rows of %lld do not fit in memory\n", n_rows, (long long) D);
        return -1;
    }
    jepa_graph_begin(ctx, 64);
    ggml_tensor * inp = ggml_new_tensor_2d(ctx->ctx_g.get(), GGML_TYPE_F32, D, n_rows);
    ggml_set_input(inp);
    ggml_tensor * y = jepa_build_mlp2(ctx->ctx_g.get(), inp, m->proj0_w, m->proj0_b, m->proj2_w, m->proj2_b, m->hp.enc.proj_act);
    ggml_set_output(y);
    std::vector<float> res;
    if (jepa_graph_run(ctx, inp, cls_rows, (size_t) D * n_rows * sizeof(float), y, res) != 0) return -1;
    return jepa_output_copy(out, res.data(), n_rows, y->ne[0]);
} JEPA_API_CATCH(-1)

int jepa_lewm_project(jepa_context * ctx, const jepa_output * enc, jepa_output * out) {
    if (!ctx || !enc || !enc->data || !out || enc->n_tokens < 1) return -1;
    if (!ctx->model->hp.enc.cls_token) {
        jepa_log("jepa: jepa_lewm_project: model has no CLS token\n");
        return -1;
    }
    return jepa_lewm_project_rows(ctx, enc->data, 1, out);
}

int jepa_head(jepa_context * ctx, const jepa_output * enc, jepa_output * out) {
    return jepa_head_ex(ctx, enc, nullptr, out);
}

// jepa_predict / jepa_predict_ex: implemented in src/predictor.cpp (masked predictor).
// jepa_lewm_predict / jepa_lewm_rollout: implemented in src/lewm.cpp.
