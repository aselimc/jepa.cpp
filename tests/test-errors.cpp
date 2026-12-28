// test-errors — the failure paths of the public API. Every case here asserts three things at once:
// the call returns an error (nullptr / non-zero), jepa_error_text() says why, and the process is
// still standing afterwards. Run under ASAN and UBSAN it also asserts there is no leak and no
// undefined behaviour on the way out.
//
//   test-errors [--model MODEL.gguf ...] [-v]
//
// The first block forges its own GGUFs in a temp directory (a 2-layer, 8-dimension hfvit that the
// loader really does accept, then one field of it broken per case), so it needs no weights and runs
// in every CI job. --model adds the cases that need real weights: the graph-memory budget, the
// oversized and NULL inference inputs, the image pipeline.
//
// What is deliberately NOT here: calling jepa_encode on a context that was already freed. That is a
// use-after-free, undefined for this API exactly as it is for free(), and a test asserting anything
// about it would be asserting about undefined behaviour. The defined form of "after close" — a NULL
// handle — is case `null-handles` below, and include/jepa.h says which is which.
#include "jepa.h"
#include "forge-gguf.h"

#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// setenv/unsetenv are POSIX; MSVC ships _putenv_s, where an empty value removes the variable.
#ifdef _WIN32
static int  errs_setenv(const char * k, const char * v) { return _putenv_s(k, v); }
static void errs_unsetenv(const char * k)               { _putenv_s(k, ""); }
#else
static int  errs_setenv(const char * k, const char * v) { return setenv(k, v, 1); }
static void errs_unsetenv(const char * k)               { unsetenv(k); }
#endif

#ifdef _WIN32
#  include <direct.h>
#  include <process.h>
#  define jepa_mkdir(p) _mkdir(p)
#  define jepa_getpid() _getpid()
#else
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <unistd.h>
#  define jepa_mkdir(p) mkdir((p), 0755)
#  define jepa_getpid() getpid()
#endif

static int  g_fail = 0, g_pass = 0;
static bool g_verbose = false;
static std::string g_tmpdir;
static std::vector<std::string> g_written;   // removed on the way out

// --------------------------------------------------------------------------------------------
// harness
// --------------------------------------------------------------------------------------------
// Every case runs jepa_error_reset() first, so `jepa_error_text()` afterwards holds exactly the
// lines this call produced. A refusal with an empty message is a failure: a binding with no stderr
// has nothing else to report (include/jepa.h "diagnostics capture").
static void check(const char * name, bool refused, bool want_message = true) {
    const char * msg = jepa_error_text();
    const bool has_msg = msg && msg[0];
    if (!refused) {
        printf("FAIL %-34s the call did not report an error\n", name);
        g_fail++;
        return;
    }
    if (want_message && !has_msg) {
        printf("FAIL %-34s refused, but jepa_error_text() is empty\n", name);
        g_fail++;
        return;
    }
    g_pass++;
    if (g_verbose) {
        std::string first(msg ? msg : "");
        const size_t nl = first.find('\n');
        if (nl != std::string::npos) first.resize(nl);
        printf("ok   %-34s %s\n", name, first.c_str());
    }
}

// Same, but the message has to name `needle`. A refusal is not automatically the RIGHT refusal:
// a too-large image on a learned-position model is rejected for its token grid long before any
// budget is consulted, and a case that cannot tell those apart proves nothing.
static void check_msg(const char * name, bool refused, const char * needle) {
    if (!refused) { printf("FAIL %-34s the call did not report an error\n", name); g_fail++; return; }
    const char * msg = jepa_error_text();
    if (!msg || !strstr(msg, needle)) {
        printf("FAIL %-34s refused, but not for the expected reason (no '%s' in: %.200s)\n",
               name, needle, msg ? msg : "");
        g_fail++;
        return;
    }
    g_pass++;
    if (g_verbose) printf("ok   %-34s names '%s'\n", name, needle);
}

static int g_skip = 0;
static void skip(const char * name, const char * why) {
    g_skip++;
    if (g_verbose) printf("skip %-34s %s\n", name, why);
}

static void check_ok(const char * name, bool succeeded) {
    if (succeeded) { g_pass++; if (g_verbose) printf("ok   %-34s (accepted, as it must be)\n", name); return; }
    printf("FAIL %-34s a valid input was refused: %s\n", name, jepa_error_text());
    g_fail++;
}

static std::string tmp(const char * leaf) {
    const std::string p = g_tmpdir + "/" + leaf;
    g_written.push_back(p);
    return p;
}

static void write_bytes(const std::string & path, const void * data, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(2); }
    if (n) fwrite(data, 1, n, f);
    fclose(f);
}

static std::vector<uint8_t> read_bytes(const std::string & path) {
    std::vector<uint8_t> v;
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return v;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n > 0) { v.resize((size_t) n); if (fread(v.data(), 1, v.size(), f) != v.size()) v.clear(); }
    fclose(f);
    return v;
}

// Overwrite one integer / float metadata value in an already-written GGUF. Some of the values worth
// testing cannot be forged — a file with embed_dim 0 has no tensors to write — and patching the
// bytes is also the more faithful shape of the attack: metadata that no longer describes the data.
// GGUF KV layout is <u64 key length><key><u32 type><value>, so the value sits 4 bytes past the key.
static bool patch_kv(std::vector<uint8_t> & b, const char * key, const void * value, size_t vsize) {
    const size_t klen = strlen(key);
    for (size_t i = 8; i + klen + 4 + vsize <= b.size(); i++) {
        if (memcmp(b.data() + i, key, klen) != 0) continue;
        uint64_t n = 0;
        memcpy(&n, b.data() + i - 8, 8);
        if (n != klen) continue;                 // a substring of another key, not the key itself
        memcpy(b.data() + i + klen + 4, value, vsize);
        return true;
    }
    return false;
}

static void patched_case(const char * name, const std::string & src, const char * leaf,
                         const char * key, int32_t value) {
    std::vector<uint8_t> b = read_bytes(src);
    if (!patch_kv(b, key, &value, sizeof value)) {
        printf("FAIL %-34s could not find %s in the forged file\n", name, key);
        g_fail++;
        return;
    }
    const std::string p = tmp(leaf);
    write_bytes(p, b.data(), b.size());
    jepa_error_reset();
    jepa_model * m = jepa_model_load(p.c_str(), false);
    check(name, m == nullptr);
    jepa_model_free(m);
}

// Load `path` and expect a refusal (or, with want_ok, a successful load that is freed again).
static void load_case(const char * name, const std::string & path, bool want_ok = false) {
    jepa_error_reset();
    jepa_model * m = jepa_model_load(path.c_str(), false);
    if (want_ok) { check_ok(name, m != nullptr); }
    else         { check(name, m == nullptr); }
    jepa_model_free(m);
}

// --------------------------------------------------------------------------------------------
// 1. loader
// --------------------------------------------------------------------------------------------
static void test_loader() {
    const std::string good = tmp("good.gguf");
    forge(good, forge_opts{});
    load_case("load/valid-forged", good, true);

    // a path that is not there, and one that is a directory
    jepa_error_reset();
    check("load/missing-file", jepa_model_load(tmp("no-such-file.gguf").c_str(), false) == nullptr);
    jepa_error_reset();
    check("load/directory", jepa_model_load(g_tmpdir.c_str(), false) == nullptr);
    jepa_error_reset();
    check("load/null-path", jepa_model_load(nullptr, false) == nullptr);

    // empty, magic-only, wrong magic, a version from the future
    write_bytes(tmp("empty.gguf"), "", 0);
    load_case("load/empty-file", tmp("empty.gguf"));
    write_bytes(tmp("magic.gguf"), "GGUF", 4);
    load_case("load/magic-only", tmp("magic.gguf"));
    {
        std::vector<uint8_t> b = read_bytes(good);
        b[0] = 'X';
        write_bytes(tmp("badmagic.gguf"), b.data(), b.size());
        load_case("load/wrong-magic", tmp("badmagic.gguf"));
        b = read_bytes(good);
        b[4] = 99;                       // version
        write_bytes(tmp("badver.gguf"), b.data(), b.size());
        load_case("load/future-version", tmp("badver.gguf"));
    }

    // Truncation. Two regions, and the split is deliberate:
    //
    //   the fixed header      — 4/8/16/24 bytes in, where the magic, version and the two counts are
    //   the data section      — every tensor the metadata promises is now past the end of the file,
    //                           which is the class jepa_model_load_ex's own length check owns
    //
    // Truncation INSIDE the key-value / tensor-info block is ggml's parser and it rejects it
    // correctly, but at this submodule pin it reads the type tag into an uninitialised `gguf_type`
    // on its own failure path (ggml/src/gguf.cpp:575), which UBSan reports as an invalid enum load.
    // That is upstream's to fix and it would make this suite fail the sanitizer job for a bug it
    // does not have, so those offsets are left to tests/fuzz/fuzz-gguf-load.cpp, which runs UBSan
    // in recoverable mode and grades reports by which source file they name.
    {
        const std::vector<uint8_t> b = read_bytes(good);
        size_t data_offset = 0;
        {
            gguf_init_params ip = { /*no_alloc*/ true, nullptr };
            gguf_context * gg = gguf_init_from_file(good.c_str(), ip);
            if (gg) { data_offset = gguf_get_data_offset(gg); gguf_free(gg); }
        }
        for (size_t n : { (size_t) 4, (size_t) 8, (size_t) 16, (size_t) 24 }) {
            const std::string p = tmp(("trunc-h" + std::to_string(n) + ".gguf").c_str());
            write_bytes(p, b.data(), n);
            load_case(("load/truncated-header-" + std::to_string(n) + "B").c_str(), p);
        }
        if (data_offset > 0 && data_offset < b.size()) {
            const size_t data_len = b.size() - data_offset;
            for (int k = 0; k < 8; k++) {
                const size_t n = data_offset + data_len * (size_t) k / 8;
                const std::string p = tmp(("trunc-d" + std::to_string(k) + ".gguf").c_str());
                write_bytes(p, b.data(), n);
                load_case(("load/truncated-data-" + std::to_string(k * 100 / 8) + "%").c_str(), p);
            }
        } else {
            printf("FAIL load/truncated-data could not find the data offset of the forged file\n");
            g_fail++;
        }
    }

    forge_opts o;
    o.family = "not_a_family";  forge(tmp("f1.gguf"), o); load_case("load/unknown-family", tmp("f1.gguf"));
    o = forge_opts{}; o.family = "";
    forge(tmp("f2.gguf"), o); load_case("load/empty-family", tmp("f2.gguf"));
    o = forge_opts{}; o.arch = "llama";
    forge(tmp("f3.gguf"), o); load_case("load/wrong-architecture", tmp("f3.gguf"));
    o = forge_opts{}; o.attn_mode = "causal";
    forge(tmp("f4.gguf"), o); load_case("load/unknown-attn-mode", tmp("f4.gguf"));
    // block_causal is a real mode, but only the video families build the mask; on an image family
    // it would silently run unmasked, which is the one thing the key exists to prevent.
    o = forge_opts{}; o.attn_mode = "block_causal";
    forge(tmp("f5.gguf"), o); load_case("load/block-causal-on-image-family", tmp("f5.gguf"));
    o = forge_opts{}; o.act = "relu6";
    forge(tmp("f6.gguf"), o); load_case("load/unknown-activation", tmp("f6.gguf"));
    // 3-D RoPE rotates pairs; an odd head width used to load and then abort inside
    // jepa_rope3d_apply's GGML_ASSERT(D % 2 == 0) on the first encode.
    o = forge_opts{}; o.family = "vjepa2"; o.embed_dim = 6; o.n_head = 2;   // head_dim 3
    forge(tmp("f7.gguf"), o); load_case("load/rope3d-odd-head-dim", tmp("f7.gguf"));
    // ...and the same shape with an even head width still loads, so the check is not just "vjepa2"
    o = forge_opts{}; o.family = "vjepa2"; o.embed_dim = 8; o.n_head = 2;   // head_dim 4
    forge(tmp("f8.gguf"), o); load_case("load/rope3d-even-head-dim-ok", tmp("f8.gguf"), true);

    // Dimensions: zero, negative, and past the loader's ceiling. All patched into the bytes of the
    // good file, so each case changes exactly one number and nothing else.
    patched_case("load/n_head-zero",       good, "d1.gguf", "jepa.enc.n_head", 0);   // used to SIGFPE
    patched_case("load/n_head-negative",   good, "d2.gguf", "jepa.enc.n_head", -2);
    patched_case("load/n_head-INT32_MAX",  good, "d3.gguf", "jepa.enc.n_head", 2147483647);
    patched_case("load/embed_dim-zero",    good, "d4.gguf", "jepa.enc.embed_dim", 0);
    patched_case("load/embed_dim-negative", good, "d5.gguf", "jepa.enc.embed_dim", -8);
    patched_case("load/embed_dim-not-divisible", good, "d6.gguf", "jepa.enc.embed_dim", 9);
    patched_case("load/n_layer-zero",      good, "d7.gguf", "jepa.enc.n_layer", 0);
    patched_case("load/n_layer-negative",  good, "d8.gguf", "jepa.enc.n_layer", -1);
    patched_case("load/n_layer-INT32_MAX", good, "d9.gguf", "jepa.enc.n_layer", 2147483647);
    patched_case("load/ffn_dim-INT32_MAX", good, "e1.gguf", "jepa.enc.ffn_dim", 2147483647);
    patched_case("load/patch_size-zero",   good, "e2.gguf", "jepa.enc.patch_size", 0);
    patched_case("load/patch_size-negative", good, "e3.gguf", "jepa.enc.patch_size", -3);
    patched_case("load/img_size-INT32_MAX", good, "e4.gguf", "jepa.enc.img_size", 2147483647);
    patched_case("load/in_chans-huge",     good, "e5.gguf", "jepa.enc.in_chans", 1 << 30);
    patched_case("load/tubelet-huge",      good, "e6.gguf", "jepa.enc.tubelet_size", 1 << 30);
    patched_case("load/n_frames-negative", good, "e7.gguf", "jepa.enc.n_frames", -1);
    patched_case("load/n_registers-huge",  good, "e8.gguf", "jepa.enc.n_registers", 2147483647);

    o = forge_opts{}; o.ln_eps = NAN;
    forge(tmp("d10.gguf"), o); load_case("load/ln_eps-nan", tmp("d10.gguf"));
    o = forge_opts{}; o.pre_std0 = 0.0f;
    forge(tmp("d11.gguf"), o); load_case("load/pre-std-zero", tmp("d11.gguf"));
    o = forge_opts{}; o.pre_resize_short = 0;
    forge(tmp("d12.gguf"), o); load_case("load/pre-resize-zero", tmp("d12.gguf"));

    // tensors: a shape the hparams do not describe, a missing tensor a block needs, a type whose
    // block size does not divide the row, and a promised tensor the file is too short to hold
    o = forge_opts{}; o.extra_patch_in = 1;
    forge(tmp("t1.gguf"), o); load_case("load/shape-mismatch", tmp("t1.gguf"));
    o = forge_opts{}; o.drop_ln1 = true;
    forge(tmp("t2.gguf"), o); load_case("load/incomplete-block", tmp("t2.gguf"));
    o = forge_opts{}; o.drop_cls_tensor = true;
    forge(tmp("t3.gguf"), o); load_case("load/cls-token-missing", tmp("t3.gguf"));
    o = forge_opts{}; o.quantize_patch_embed = true;    // Q4_0 rows of 12, block size 32
    forge(tmp("t4.gguf"), o); load_case("load/unsupported-tensor-type", tmp("t4.gguf"));
    // A norm weight, a bias or a layer-scale vector of the wrong length reaches ggml_mul / ggml_add
    // as a right-hand side that cannot broadcast — a GGML_ASSERT abort inside the graph builder,
    // found by the fuzzer, now a load error.
    o = forge_opts{}; o.ln1_len = 7;
    forge(tmp("t6.gguf"), o); load_case("load/ln-weight-wrong-length", tmp("t6.gguf"));
    o = forge_opts{}; o.qkv_bias_len = 7;
    forge(tmp("t7.gguf"), o); load_case("load/qkv-bias-wrong-length", tmp("t7.gguf"));
    o = forge_opts{}; o.add_layer_scale = true;
    forge(tmp("t8.gguf"), o); load_case("load/layer-scale-wrong-length", tmp("t8.gguf"));
    // An f16 CLS token in an f32 graph is a type mismatch inside ggml_concat; an i32 matmul weight
    // is a call through a null vec_dot pointer. Both were fuzzer finds, both are load errors now.
    o = forge_opts{}; o.f16_cls_token = true;
    forge(tmp("t9.gguf"), o); load_case("load/f16-operand-in-f32-graph", tmp("t9.gguf"));
    o = forge_opts{}; o.i32_ffn_up = true;
    forge(tmp("t10.gguf"), o); load_case("load/integer-matmul-weight", tmp("t10.gguf"));
    o = forge_opts{}; o.ffn_up_3d = true;
    forge(tmp("t18.gguf"), o); load_case("load/3d-matmul-weight", tmp("t18.gguf"));
    o = forge_opts{}; o.n_registers = 4;                // reg_tokens exist but the graph needs a match
    forge(tmp("t5.gguf"), o); load_case("load/registers-vs-pos-table", tmp("t5.gguf"), true);

    // a predictor and a head the metadata promises and the tensors do not deliver: these used to be
    // an abort() inside m->require() on the first jepa_predict / jepa_head call
    o = forge_opts{}; o.pred_kind = "masked";
    forge(tmp("p1.gguf"), o); load_case("load/masked-predictor-without-tensors", tmp("p1.gguf"));
    o = forge_opts{}; o.pred_kind = "lewm";
    forge(tmp("p2.gguf"), o); load_case("load/lewm-predictor-without-tensors", tmp("p2.gguf"));
    o = forge_opts{}; o.head_kind = "attentive_pool";
    forge(tmp("p3.gguf"), o); load_case("load/head-without-tensors", tmp("p3.gguf"));

    // V-JEPA 2-AC: every invariant src/models/ac-predictor.cpp relies on, broken one at a time. Without these
    // the graph builder would divide by a zero grid, index a conditioning row that does not exist,
    // rotate an odd head width inside jepa_rope3d_apply, or matmul the wrong action width.
    o = forge_opts{}; o.ac_pred = true; o.ac_drop_tensors = true;
    forge(tmp("a1.gguf"), o); load_case("load/ac-predictor-without-tensors", tmp("a1.gguf"));
    o = forge_opts{}; o.ac_pred = true; o.ac_action_dim = 0;
    forge(tmp("a2.gguf"), o); load_case("load/ac-predictor-no-action-dim", tmp("a2.gguf"));
    o = forge_opts{}; o.ac_pred = true; o.ac_state_dim = 0;
    forge(tmp("a3.gguf"), o); load_case("load/ac-predictor-no-state-dim", tmp("a3.gguf"));
    o = forge_opts{}; o.ac_pred = true; o.ac_cond_tokens = 0;
    forge(tmp("a4.gguf"), o); load_case("load/ac-predictor-no-cond-tokens", tmp("a4.gguf"));
    o = forge_opts{}; o.ac_pred = true; o.ac_grid = 0;
    forge(tmp("a5.gguf"), o); load_case("load/ac-predictor-no-grid", tmp("a5.gguf"));
    o = forge_opts{}; o.ac_pred = true; o.ac_frames = 0;
    forge(tmp("a6.gguf"), o); load_case("load/ac-predictor-no-frame-slots", tmp("a6.gguf"));
    o = forge_opts{}; o.ac_pred = true; o.ac_pred_dim = 6; o.ac_pred_heads = 2; o.ac_pred_ffn = 12;
    forge(tmp("a7.gguf"), o); load_case("load/ac-predictor-odd-head-width", tmp("a7.gguf"));
    o = forge_opts{}; o.ac_pred = true; o.ac_bad_action_shape = true;
    forge(tmp("a8.gguf"), o); load_case("load/ac-predictor-action-embed-shape", tmp("a8.gguf"));

    // A file whose metadata declares three conditioning rows per frame (Meta's use_extrinsics
    // variant) loads — the count is in range — and is refused by the graph, which builds exactly
    // two. Without this the sequence would be one row per frame shorter than its own mask.
    o = forge_opts{}; o.ac_pred = true; o.ac_cond_tokens = 3;
    forge(tmp("a10.gguf"), o);
    if (jepa_model * em = jepa_model_load(tmp("a10.gguf").c_str(), false)) {
        jepa_context * ec = jepa_context_new(em, jepa_context_default_params());
        const int hw = jepa_ac_tokens_per_frame(em), ad = jepa_ac_action_dim(em);
        const int sd = jepa_ac_state_dim(em), ed = jepa_model_embed_dim(em);
        std::vector<float> cv((size_t) hw * ed, 0.1f), avv((size_t) ad, 0.0f), svv((size_t) sd, 0.0f);
        jepa_output eo = {};
        jepa_error_reset();
        check("ac/three-cond-tokens-refused",
              jepa_ac_predict(ec, cv.data(), 1, 1, avv.data(), svv.data(), &eo) != 0);
        jepa_context_free(ec);
        jepa_model_free(em);
    } else {
        printf("FAIL %-34s a 3-cond-token file should still LOAD\n", "ac/three-cond-tokens-loads");
        g_fail++;
    }

    // ... and the argument guards of the entry points themselves, on a forged AC model that DOES load.
    o = forge_opts{}; o.ac_pred = true;
    forge(tmp("a9.gguf"), o);
    if (jepa_model * am = jepa_model_load(tmp("a9.gguf").c_str(), false)) {
        jepa_context * ac = jepa_context_new(am, jepa_context_default_params());
        const int HW = jepa_ac_tokens_per_frame(am), A = jepa_ac_action_dim(am), S = jepa_ac_state_dim(am);
        const int D = jepa_model_embed_dim(am), F = jepa_ac_max_frames(am);
        std::vector<float> c((size_t) (F + 1) * HW * D, 0.1f), av((size_t) (F + 1) * A, 0.0f),
                           sv((size_t) (F + 1) * S, 0.0f);
        jepa_output o2 = {};
        jepa_error_reset();
        check("ac/predict-null-ctx", jepa_ac_predict(nullptr, c.data(), 1, 1, av.data(), sv.data(), &o2) != 0, false);
        jepa_error_reset();
        check("ac/predict-null-context", jepa_ac_predict(ac, nullptr, 1, 1, av.data(), sv.data(), &o2) != 0, false);
        jepa_error_reset();
        check("ac/predict-zero-frames", jepa_ac_predict(ac, c.data(), 0, 1, av.data(), sv.data(), &o2) != 0);
        jepa_error_reset();
        check("ac/predict-zero-batch", jepa_ac_predict(ac, c.data(), 1, 0, av.data(), sv.data(), &o2) != 0);
        jepa_error_reset();
        check("ac/predict-too-many-frames",
              jepa_ac_predict(ac, c.data(), F + 1, 1, av.data(), sv.data(), &o2) != 0);
        std::vector<float> ro((size_t) HW * D, 0.0f);
        jepa_error_reset();
        check("ac/rollout-zero-candidates",
              jepa_ac_rollout(ac, c.data(), 1, sv.data(), av.data(), nullptr, 0, 1, ro.data()) != 0);
        jepa_error_reset();
        check("ac/rollout-past-frame-slots",
              jepa_ac_rollout(ac, c.data(), 1, sv.data(), av.data(), nullptr, 1, F + 1, ro.data()) != 0);
        // The key/value cache of a rollout changes what is computed, not the result: from one and from
        // two observed frames, up to the last frame slot, with and without flash attention.
        for (int variant = 0; variant < 4; variant++) {
            const int n_seed = 1 + variant % 2, K = 3, H = F + 1 - n_seed;
            auto fill = [](size_t n, int mul, float scale) {
                std::vector<float> x(n);
                for (size_t i = 0; i < n; i++) x[i] = scale * (float) ((i * (size_t) mul) % 31) - 15.0f * scale;
                return x;
            };
            const auto lat = fill((size_t) n_seed * HW * D, 13, 0.05f), poses = fill((size_t) n_seed * S, 7, 0.02f),
                       hist = fill((size_t) n_seed * A, 5, 0.02f), acts = fill((size_t) K * H * A, 11, 0.02f);
            std::vector<float> got[2];
            bool ran = H > 1;
            for (int cached = 0; cached < 2; cached++) {
                errs_setenv("JEPA_AC_KV_CACHE", cached ? "1" : "0");
                jepa_context_params cp = jepa_context_default_params();
                cp.use_flash_attn = variant < 2;
                jepa_context * rc = jepa_context_new(am, cp);
                got[cached].resize((size_t) K * H * HW * D);
                ran = ran && rc && jepa_ac_rollout_ex(rc, lat.data(), n_seed, hist.data(), poses.data(), acts.data(),
                                                      nullptr, K, H, got[cached].data()) == 0;
                jepa_context_free(rc);
            }
            errs_unsetenv("JEPA_AC_KV_CACHE");
            double worst = 0.0;
            for (size_t i = 0; i < got[0].size(); i++) worst = std::max(worst, (double) std::fabs(got[0][i] - got[1][i]));
            const bool ok = ran && worst <= 1e-5;   // NaN fails
            printf("%s ac/rollout-kv-cache (n_seed %d, H %d, %s): max|d| %.1e\n", ok ? "ok  " : "FAIL", n_seed, H,
                   variant < 2 ? "flash" : "naive", worst);
            ok ? g_pass++ : g_fail++;
        }
        // the cached planning context (7.2): null arguments, a handle from another context, and the
        // frame-slot capacity, which is what a receding-horizon planner runs into.
        std::vector<float> lat((size_t) HW * D, 0.1f), st1((size_t) S, 0.0f), a1((size_t) A, 0.0f);
        jepa_error_reset();
        check("ac/context-new-null-ctx", jepa_ac_context_new(nullptr, lat.data(), 1, nullptr, st1.data()) == nullptr, false);
        jepa_error_reset();
        check("ac/context-new-zero-frames", jepa_ac_context_new(ac, lat.data(), 0, nullptr, st1.data()) == nullptr, false);
        jepa_error_reset();
        check("ac/context-new-past-slots",
              jepa_ac_context_new(ac, lat.data(), F + 1, nullptr, st1.data()) == nullptr);
        jepa_ac_context * hh = jepa_ac_context_new(ac, lat.data(), 1, nullptr, st1.data());
        if (!hh) { printf("FAIL %-34s the cached context did not build\n", "ac/context-new"); g_fail++; }
        else {
            jepa_error_reset();
            check("ac/rollout-cached-null-handle",
                  jepa_ac_rollout_cached(ac, nullptr, av.data(), nullptr, 1, 1, ro.data()) != 0, false);
            jepa_error_reset();
            check("ac/context-update-null", jepa_ac_context_update(hh, nullptr, a1.data(), st1.data()) != 0, false);
            // fill it to capacity, then one more
            int rc = 0;
            for (int i = 1; i < F && rc == 0; i++) rc = jepa_ac_context_update(hh, lat.data(), a1.data(), st1.data());
            jepa_error_reset();
            check("ac/context-update-past-capacity",
                  rc != 0 || jepa_ac_context_update(hh, lat.data(), a1.data(), st1.data()) != 0);
            jepa_error_reset();
            check("ac/context-trim-zero", jepa_ac_context_trim(hh, 0) != 0, false);
            jepa_ac_context_free(hh);
        }
        jepa_ac_context_free(nullptr);   // defined, a no-op

        // and the masked / lewm entry points must refuse an AC file by name
        jepa_output menc = {};
        std::vector<float> rows((size_t) HW * D, 0.1f);
        menc.data = rows.data(); menc.n_tokens = HW; menc.dim = D;
        jepa_error_reset();
        check("ac/masked-predict-refuses-ac", jepa_predict(ac, &menc, nullptr, HW, nullptr, HW, &o2) != 0);
        jepa_error_reset();
        check("ac/lewm-predict-refuses-ac",
              jepa_lewm_predict(ac, rows.data(), av.data(), 1, &o2) != 0);
        jepa_context_free(ac);
        jepa_model_free(am);
    } else {
        printf("FAIL %-34s the forged AC model did not load\n", "ac/forged-model-loads");
        g_fail++;
    }
}

// --------------------------------------------------------------------------------------------
// 1a. V-JEPA 2.1 hierarchical outputs: the levels, and the predictor that reads all of them
// --------------------------------------------------------------------------------------------
static void test_v21_hier() {
    forge_opts o = forge_v21(2);
    o.v21_embed_levels = 1;          // the first predictor layer takes one level, the metadata says two
    forge(tmp("v1.gguf"), o); load_case("load/hier-predictor-embed-width", tmp("v1.gguf"));
    o = forge_v21(3);                // more levels than the encoder has
    forge(tmp("v2.gguf"), o); load_case("load/hier-more-levels-than-encoder", tmp("v2.gguf"));
    o = forge_v21(2); o.v21_drop_hier_norm = true;
    forge(tmp("v3.gguf"), o); load_case("load/hier-level-without-norm", tmp("v3.gguf"));
    o = forge_v21(1); o.v21_unsorted_layers = true;
    forge(tmp("v4.gguf"), o); load_case("load/hier-layers-unsorted", tmp("v4.gguf"));

    const int N = 2 * 16;            // 2 frames of 4x4 patches, tubelet 1
    std::vector<float> px((size_t) 3 * 2 * 8 * 8);
    for (size_t i = 0; i < px.size(); i++) px[i] = 0.1f * (float) ((int) (i * 13 % 29) - 14);
    const jepa_input in = { px.data(), 1, 3, 2, 8, 8 };
    for (int hier_in : { 1, 2 }) {
        const std::string tag = "hier" + std::to_string(hier_in) + "/";
        const std::string path = tmp(("v21-" + std::to_string(hier_in) + ".gguf").c_str());
        forge(path, forge_v21(hier_in));
        jepa_model * m = jepa_model_load(path.c_str(), false);
        if (!m) { printf("FAIL %sloads: %s\n", tag.c_str(), jepa_error_text()); g_fail++; continue; }
        jepa_context_params cp = jepa_context_default_params();
        cp.n_threads = 2;
        jepa_context * c = jepa_context_new(m, cp);
        const int D = jepa_model_embed_dim(m);
        check((tag + "metadata").c_str(),
              jepa_model_n_hier(m) == 2 && jepa_model_pred_input_dim(m) == hier_in * D, false);

        jepa_output last = {}, all = {}, out = {};
        const bool ran = jepa_encode(c, &in, &last) == 0 && jepa_encode_hier(c, &in, &all) == 0;
        check((tag + "encode-hier-shape").c_str(),
              ran && last.dim == D && all.dim == 2 * D && last.n_tokens == N && all.n_tokens == N, false);
        if (ran) {
            // The last level goes through enc.hier_norm.1, the plain output through enc.norm; the
            // converter writes the same tensor to both and so does forge(), so they are bit-equal.
            // The first level comes from an earlier block and must not be.
            bool same = true, differ = false;
            for (int64_t r = 0; r < N; r++) {
                same   &= memcmp(all.data + r * 2 * D + D, last.data + r * D, (size_t) D * sizeof(float)) == 0;
                differ |= memcmp(all.data + r * 2 * D,     last.data + r * D, (size_t) D * sizeof(float)) != 0;
            }
            check((tag + "last-level-is-jepa_encode").c_str(), same, false);
            check((tag + "first-level-is-not").c_str(), differ, false);

            const jepa_output & right = hier_in == 1 ? last : all, & wrong = hier_in == 1 ? all : last;
            check((tag + "predict").c_str(),
                  jepa_predict(c, &right, nullptr, N / 2, nullptr, N, &out) == 0 && out.n_tokens == N && out.dim == 12, false);
            jepa_free(out.data);
            out = {};
            jepa_error_reset();
            check((tag + "predict-refuses-other-width").c_str(),
                  jepa_predict(c, &wrong, nullptr, N / 2, nullptr, N, &out) != 0 && jepa_error_text()[0] != 0);
        }
        jepa_free(last.data);
        jepa_free(all.data);
        jepa_error_reset();
        check((tag + "encode-hier-null-ctx").c_str(), jepa_encode_hier(nullptr, &in, &out) != 0, false);
        jepa_context_free(c);
        jepa_model_free(m);
    }
    // an encoder with a single output says so instead of returning it under another name
    const std::string plain = tmp("v21-none.gguf");
    forge(plain, forge_opts{});
    if (jepa_model * m = jepa_model_load(plain.c_str(), false)) {
        jepa_context * c = jepa_context_new(m, jepa_context_default_params());
        const jepa_input one = { px.data(), 1, 3, 1, 8, 8 };
        jepa_output out = {};
        jepa_error_reset();
        check("hier/refused-without-levels",
              jepa_model_n_hier(m) == 0 && jepa_encode_hier(c, &one, &out) != 0 && jepa_error_text()[0] != 0);
        jepa_context_free(c);
        jepa_model_free(m);
    }
}

// --------------------------------------------------------------------------------------------
// 1b. H-JEPA: the per-level metadata and tensors, then the entry points on a forged hierarchy
// --------------------------------------------------------------------------------------------
static void test_hjepa() {
    forge_opts o;
    auto base = [&]() { o = forge_opts{}; o.family = "hjepa"; o.hjepa = true; };

    // every invariant jepa_hjepa_bind checks, broken one at a time: without it the graph builders
    // would matmul a missing tensor or view past the end of a position table
    base(); o.hj_drop_level2 = true;
    forge(tmp("h1.gguf"), o); load_case("load/hjepa-level-without-tensors", tmp("h1.gguf"));
    base(); o.hj_short_array = true;
    forge(tmp("h2.gguf"), o); load_case("load/hjepa-per-level-array-too-short", tmp("h2.gguf"));
    base(); o.hj_window = 2;
    forge(tmp("h3.gguf"), o); load_case("load/hjepa-window-not-1", tmp("h3.gguf"));
    base(); o.hj_bad_qkv_shape = true;
    forge(tmp("h4.gguf"), o); load_case("load/hjepa-predictor-qkv-shape", tmp("h4.gguf"));
    base(); o.hj_stride_past_chunk = true;
    forge(tmp("h5.gguf"), o); load_case("load/hjepa-stride-past-action-chunk", tmp("h5.gguf"));
    o = forge_opts{}; o.family = "hjepa";               // the family with none of its metadata
    forge(tmp("h6.gguf"), o); load_case("load/hjepa-without-levels", tmp("h6.gguf"));

    // the two loadable shapes, run end to end: with and without a proprio stream (the latter is
    // the one whose predictor width differs from its state width)
    for (int proprio = 0; proprio < 2; proprio++) {
        base(); o.hj_proprio = proprio != 0;
        const std::string path = tmp(proprio ? "h8.gguf" : "h7.gguf");
        forge(path, o);
        jepa_error_reset();
        jepa_model * m = jepa_model_load(path.c_str(), false);
        jepa_context * c = m ? jepa_context_new(m, jepa_context_default_params()) : nullptr;
        if (!c) {
            printf("FAIL %-34s the forged H-JEPA model did not load: %s\n", "hjepa/forged-model-loads", jepa_error_text());
            g_fail++;
            jepa_model_free(m);
            continue;
        }
        const int D0 = jepa_model_embed_dim(m), D1 = jepa_hjepa_embed_dim(m, 1), D2 = jepa_hjepa_embed_dim(m, 2);
        const int A1 = jepa_hjepa_action_dim(m, 1), A2 = jepa_hjepa_action_dim(m, 2), P = jepa_hjepa_proprio_dim(m);
        const int T = 5;
        std::vector<float> cls((size_t) T * D0), pr((size_t) T * (P > 0 ? P : 1)), act((size_t) T * A1);
        for (size_t i = 0; i < cls.size(); i++) cls[i] = 0.01f * (float) ((i * 13) % 29) - 0.1f;
        for (size_t i = 0; i < pr.size(); i++)  pr[i]  = 0.02f * (float) ((i * 7) % 17) - 0.15f;
        for (size_t i = 0; i < act.size(); i++) act[i] = 0.03f * (float) ((i * 5) % 11) - 0.12f;
        const char * tag = proprio ? "hjepa/proprio-chain-runs" : "hjepa/chain-runs";
        jepa_output s1 = {}, s2 = {}, e1 = {}, a2 = {}, p1 = {}, p2 = {};
        // each step named, so a failure says which entry point it was
        int step = 0;
        bool ok = true;
        auto must = [&](bool cond) { if (ok) { step++; ok = cond; } };
        must(jepa_hjepa_n_levels(m) == 2 && jepa_hjepa_stride(m, 2) == 2);
        must(jepa_hjepa_embed(c, cls.data(), P > 0 ? pr.data() : nullptr, T, &s1) == 0 && s1.n_tokens == T && s1.dim == D1);
        must(jepa_hjepa_lift(c, 2, s1.data, T, &s2) == 0 && s2.n_tokens == 3 && s2.dim == D2);
        must(jepa_hjepa_action_embed(c, 1, act.data(), T, &e1) == 0 && e1.n_tokens == T);
        // 5 rows at stride 2: two full chunks and a one-step trailing chunk
        must(jepa_hjepa_action_encode(c, 2, e1.data, T, &a2) == 0 && a2.n_tokens == 3 && a2.dim == A2);
        must(jepa_hjepa_predict(c, 1, s1.data, act.data(), 3, &p1) == 0 && p1.n_tokens == 3 && p1.dim == D1);
        must(jepa_hjepa_predict(c, 2, s2.data, a2.data, 3, &p2) == 0 && p2.n_tokens == 3 && p2.dim == D2);
        std::vector<float> ro((size_t) 3 * D2);
        must(jepa_hjepa_rollout(c, 2, s2.data, 1, a2.data, 3, 1, ro.data()) == 0);
        bool finite = true;
        for (size_t i = 0; ok && i < ro.size(); i++) finite = finite && std::isfinite(ro[i]);
        must(finite);
        // rollout step 0 is predict(T = 1), and T = 1 is row 0 of the causal T = 3 run
        bool same = true;
        for (int i = 0; ok && i < D2; i++) same = same && std::fabs(ro[(size_t) i] - p2.data[i]) <= 1e-4f * (1.0f + std::fabs(p2.data[i]));
        must(same);
        if (!ok) printf("     %s stopped at step %d\n", tag, step);
        check_ok(tag, ok);

        if (ok) {
            // The planner, end to end on the forged hierarchy: both levels solve, the result is
            // finite, and it is the same bytes on one thread and on four.
            jepa_hjepa_level_plan lp[2] = { jepa_hjepa_level_plan_default(), jepa_hjepa_level_plan_default() };
            lp[0].horizon = 4; lp[0].n_samples = 6; lp[0].n_steps = 5; lp[0].cost_last_n = 2; lp[0].action_cost_weight = 0.2f;
            lp[1].horizon = 2; lp[1].n_samples = 5; lp[1].n_steps = 5; lp[1].action_noise = 0.01f;
            const float * stp[2] = { s1.data, s2.data };
            const float * glp[2] = { s1.data + (size_t) (T - 1) * D1, s2.data + (size_t) 2 * D2 };
            std::vector<float> pa((size_t) 4 * A1), pb((size_t) 4 * A1, 1.0f);
            jepa_hjepa_plan_info pi;
            jepa_context_params cp4 = jepa_context_default_params();
            cp4.n_threads = 4;
            jepa_context_params cp1 = cp4;
            cp1.n_threads = 1;
            jepa_context * c4 = jepa_context_new(m, cp4), * c1 = jepa_context_new(m, cp1);
            bool pok = c4 && c1 && jepa_hjepa_plan(c4, stp, glp, lp, 2, nullptr, nullptr, pa.data(), &pi) == 0
                    && pi.planned[0] && pi.planned[1] && pi.goal_level[0] == 2 && pi.goal_level[1] == 2
                    && jepa_hjepa_plan(c1, stp, glp, lp, 2, nullptr, nullptr, pb.data(), nullptr) == 0;
            for (size_t i = 0; pok && i < pa.size(); i++) pok = std::isfinite(pa[i]) && pa[i] == pb[i];
            check_ok(proprio ? "hjepa/proprio-plan-runs-thread-invariant" : "hjepa/plan-runs-thread-invariant", pok);
            // a skipped upper level: level 1 is then scored against the goal in level-2 space, densely
            lp[1].horizon = 1; lp[1].horizon_one_goal_upper = 1; lp[0].horizon = 3;
            pok = c4 && jepa_hjepa_plan(c4, stp, glp, lp, 2, nullptr, nullptr, pa.data(), &pi) == 0
               && !pi.planned[1] && pi.planned[0] && pi.goal_level[0] == 2;
            check_ok(proprio ? "hjepa/proprio-plan-skips-horizon-1" : "hjepa/plan-skips-horizon-1", pok);
            if (!proprio && c4) {
                jepa_hjepa_goal g = { glp[1], 1, 2, 0, nullptr };
                std::vector<float> cand((size_t) 2 * 4 * A1, 0.1f), costs(2), grad(cand.size());
                jepa_error_reset();
                check("hjepa/plan-cost-level-out-of-range", jepa_hjepa_plan_cost(c4, 3, s1.data, &g, nullptr, cand.data(), 2, 4, costs.data(), nullptr) != 0);
                g.level = 1; g.states = glp[1];
                jepa_error_reset();
                g.level = 3;
                check("hjepa/plan-cost-goal-level-out-of-range", jepa_hjepa_plan_cost(c4, 1, s1.data, &g, nullptr, cand.data(), 2, 4, costs.data(), nullptr) != 0);
                g.level = 2;
                jepa_error_reset();
                check("hjepa/plan-cost-horizon-zero", jepa_hjepa_plan_cost(c4, 1, s1.data, &g, nullptr, cand.data(), 2, 0, costs.data(), nullptr) != 0);
                jepa_error_reset();   // stride 2: one level-1 step does not reach a level-2 state
                check("hjepa/plan-cost-horizon-below-stride", jepa_hjepa_plan_cost(c4, 1, s1.data, &g, nullptr, cand.data(), 2, 1, costs.data(), nullptr) != 0);
                g.n_states = 3;       // three goals for the single scored state
                jepa_error_reset();
                check("hjepa/plan-cost-goal-count", jepa_hjepa_plan_cost(c4, 1, s1.data, &g, nullptr, cand.data(), 2, 4, costs.data(), nullptr) != 0);
                g.n_states = 1; g.level = 1; g.dense = 1;
                jepa_error_reset();
                check("hjepa/plan-cost-dense-without-upper-goal", jepa_hjepa_plan_cost(c4, 1, s1.data, &g, nullptr, cand.data(), 2, 4, costs.data(), nullptr) != 0);
                g.dense = 0; g.level = 2;
                jepa_error_reset();
                check("hjepa/plan-cost-null-actions", jepa_hjepa_plan_cost(c4, 1, s1.data, &g, nullptr, nullptr, 2, 4, costs.data(), nullptr) != 0, false);
                jepa_error_reset();
                check("hjepa/plan-wrong-level-count", jepa_hjepa_plan(c4, stp, glp, lp, 1, nullptr, nullptr, pa.data(), nullptr) != 0);
                lp[0].n_samples = 0;
                jepa_error_reset();
                check("hjepa/plan-zero-samples", jepa_hjepa_plan(c4, stp, glp, lp, 2, nullptr, nullptr, pa.data(), nullptr) != 0);
                lp[0].n_samples = 6;
                int hz[2];
                jepa_error_reset();
                check("hjepa/horizons-past-budget", jepa_hjepa_horizons(m, lp, 2, 2, 10, 10, hz) != 0);
                jepa_error_reset();
                check("hjepa/horizons-zero-interval", jepa_hjepa_horizons(m, lp, 2, 0, 10, 0, hz) != 0);
                // and the gradient is the derivative of the cost: a central difference on one coordinate
                g = { glp[1], 1, 2, 0, nullptr };
                for (size_t i = 0; i < cand.size(); i++) cand[i] = 0.02f * (float) ((i * 7) % 13) - 0.1f;
                bool fd = jepa_hjepa_plan_cost(c4, 1, s1.data, &g, nullptr, cand.data(), 2, 4, costs.data(), grad.data()) == 0;
                const size_t probe = 5;
                const float eps = 1e-2f, keep = cand[probe];
                float cp_[2], cm_[2];
                cand[probe] = keep + eps;
                fd = fd && jepa_hjepa_plan_cost(c4, 1, s1.data, &g, nullptr, cand.data(), 2, 4, cp_, nullptr) == 0;
                cand[probe] = keep - eps;
                fd = fd && jepa_hjepa_plan_cost(c4, 1, s1.data, &g, nullptr, cand.data(), 2, 4, cm_, nullptr) == 0;
                const float num = (cp_[0] - cm_[0]) / (2.0f * eps);
                fd = fd && std::fabs(num - grad[probe]) <= 2e-2f * (std::fabs(num) + std::fabs(grad[probe])) + 1e-4f;
                check_ok("hjepa/plan-gradient-matches-finite-difference", fd);
            }
            jepa_context_free(c4);
            jepa_context_free(c1);
        }
        if (!proprio && ok) {
            jepa_output x = {};
            std::vector<float> prior(16);
            check_ok("hjepa/action-prior-rows", jepa_hjepa_action_prior(m, 2, prior.data(), 8) == 5
                                                 && jepa_hjepa_action_prior(m, 1, prior.data(), 8) == 0);
            jepa_error_reset();
            check("hjepa/level-out-of-range", jepa_hjepa_predict(c, 3, s2.data, a2.data, 1, &x) != 0);
            jepa_error_reset();
            check("hjepa/level-zero", jepa_hjepa_lift(c, 0, s1.data, T, &x) != 0);
            jepa_error_reset();
            check("hjepa/lift-level-1", jepa_hjepa_lift(c, 1, s1.data, T, &x) != 0);
            jepa_error_reset();
            check("hjepa/action-encode-level-1", jepa_hjepa_action_encode(c, 1, e1.data, T, &x) != 0);
            jepa_error_reset();
            check("hjepa/predict-past-position-slots", jepa_hjepa_predict(c, 1, s1.data, act.data(), 4, &x) != 0);
            jepa_error_reset();
            check("hjepa/rollout-history-past-slots", jepa_hjepa_rollout(c, 2, s2.data, 1, a2.data, 1, 4, ro.data()) != 0);
            jepa_error_reset();
            check("hjepa/rollout-history-zero", jepa_hjepa_rollout(c, 2, s2.data, 1, a2.data, 1, 0, ro.data()) != 0);
            jepa_error_reset();
            check("hjepa/predict-null-states", jepa_hjepa_predict(c, 1, nullptr, act.data(), 1, &x) != 0, false);
            jepa_error_reset();
            check("hjepa/embed-zero-rows", jepa_hjepa_embed(c, cls.data(), nullptr, 0, &x) != 0, false);
            jepa_error_reset();
            check("hjepa/lewm-predict-refuses-hjepa", jepa_lewm_predict(c, s1.data, act.data(), 1, &x) != 0);
            // the rollout's sequence buffer is sized from two caller-supplied ints
            errs_setenv("JEPA_MAX_GRAPH_MIB", "1");
            jepa_context * tight = jepa_context_new(m, jepa_context_default_params());
            jepa_error_reset();
            check_msg("hjepa/absurd-rollout-length",
                      !tight || jepa_hjepa_rollout(tight, 2, s2.data, 1, a2.data, 1 << 24, 1, ro.data()) != 0, "JEPA_MAX_GRAPH_MIB");
            jepa_context_free(tight);
            errs_unsetenv("JEPA_MAX_GRAPH_MIB");
        }
        if (proprio && ok) {
            jepa_output x = {};
            jepa_error_reset();
            check("hjepa/embed-without-proprio", jepa_hjepa_embed(c, cls.data(), nullptr, T, &x) != 0);
        }
        jepa_free(s1.data); jepa_free(s2.data); jepa_free(e1.data); jepa_free(a2.data); jepa_free(p1.data); jepa_free(p2.data);
        jepa_context_free(c);
        jepa_model_free(m);
    }
}

// --------------------------------------------------------------------------------------------
// 2. the API's own guards — NULL handles, empty and impossible shapes
// --------------------------------------------------------------------------------------------
// include/jepa.h: "Passing NULL to any entry point is defined". One line per function that takes a
// handle or a buffer; reaching the end of each block without a crash is the assertion.
static void test_null_arguments(jepa_model * m, jepa_context * ctx) {
    // a null model has no properties
    check_ok("null-model/family", jepa_model_family(nullptr) == nullptr);
    check_ok("null-model/name", jepa_model_name(nullptr) == nullptr);
    check_ok("null-model/label", jepa_model_label(nullptr, 0) == nullptr);
    check_ok("null-model/file-type", jepa_model_file_type(nullptr) == -1);
    check_ok("null-model/file-type-name", jepa_model_file_type_name(nullptr) == nullptr);
    check_ok("null-model/n-bytes", jepa_model_n_bytes(nullptr) == 0);
    check_ok("null-model/device", jepa_model_device(nullptr) == -1 && !jepa_model_is_gpu(nullptr));
    check_ok("null-model/device-name", jepa_model_device_name(nullptr) == nullptr);
    const struct { const char * name; int (*get)(const jepa_model *); } ints[] = {
        { "embed-dim", jepa_model_embed_dim },       { "patch-size", jepa_model_patch_size },
        { "tubelet-size", jepa_model_tubelet_size }, { "img-size", jepa_model_img_size },
        { "n-frames", jepa_model_n_frames },         { "n-layer", jepa_model_n_layer },
        { "n-head", jepa_model_n_head },             { "n-registers", jepa_model_n_registers },
        { "n-prefix", jepa_model_n_prefix_tokens },  { "n-hier", jepa_model_n_hier },
        { "pred-input-dim", jepa_model_pred_input_dim }, { "n-classes", jepa_model_n_classes },
        { "lewm-n-frames", jepa_lewm_n_frames },     { "lewm-action-dim", jepa_lewm_action_dim },
        { "ac-tokens-per-frame", jepa_ac_tokens_per_frame }, { "ac-action-dim", jepa_ac_action_dim },
        { "ac-state-dim", jepa_ac_state_dim },       { "ac-max-frames", jepa_ac_max_frames },
        { "hjepa-n-levels", jepa_hjepa_n_levels },   { "hjepa-proprio-dim", jepa_hjepa_proprio_dim },
        { "hjepa-raw-action-dim", jepa_hjepa_raw_action_dim }, { "hjepa-frameskip", jepa_hjepa_frameskip },
    };
    for (const auto & g : ints) check_ok((std::string("null-model/") + g.name).c_str(), g.get(nullptr) == 0);
    const struct { const char * name; bool (*get)(const jepa_model *); } bools[] = {
        { "has-cls", jepa_model_has_cls },   { "has-predictor", jepa_model_has_predictor },
        { "has-head", jepa_model_has_head }, { "has-projector", jepa_model_has_projector },
        { "ac-normalize-reps", jepa_ac_normalize_reps },
    };
    for (const auto & g : bools) check_ok((std::string("null-model/") + g.name).c_str(), !g.get(nullptr));
    const struct { const char * name; int (*get)(const jepa_model *, int); } levels[] = {
        { "hjepa-embed-dim", jepa_hjepa_embed_dim }, { "hjepa-action-dim", jepa_hjepa_action_dim },
        { "hjepa-action-embed-dim", jepa_hjepa_action_embed_dim }, { "hjepa-stride", jepa_hjepa_stride },
        { "hjepa-n-frames", jepa_hjepa_n_frames },
    };
    for (const auto & g : levels) check_ok((std::string("null-model/") + g.name).c_str(), g.get(nullptr, 1) == 0);

    // a null context, or a null buffer next to a real one
    float buf[16] = {};
    jepa_output out = {}, enc = { buf, 1, 8 };
    check_ok("null-context/getters", jepa_context_n_threads(nullptr) == 0 && jepa_context_last_compute_ms(nullptr) == 0 &&
             jepa_context_max_batch(nullptr) == 0 && jepa_context_last_batch(nullptr) == 0 && !jepa_context_mul_mat_prec_f32(nullptr));
    jepa_context_set_max_batch(nullptr, 1);
    jepa_context_set_mul_mat_prec_f32(nullptr, true);
    for (jepa_context * c : { (jepa_context *) nullptr, ctx }) {
        const float * b = c ? nullptr : buf;   // null handle with real buffers, then the reverse
        jepa_output * o = c ? nullptr : &out;
        const jepa_output * e = c ? nullptr : &enc;
        check("null-args/encode-hier", jepa_encode_hier(c, nullptr, o) != 0, false);
        check("null-args/head-ex", jepa_head_ex(c, e, o, o) != 0, false);
        check("null-args/project", jepa_lewm_project(c, e, o) != 0, false);
        check("null-args/project-rows", jepa_lewm_project_rows(c, b, 1, o) != 0, false);
        check("null-args/predict-mod", jepa_predict_mod(c, e, nullptr, 1, nullptr, 1, 0, JEPA_MODALITY_AUTO, o) != 0, false);
        check("null-args/hjepa-embed", jepa_hjepa_embed(c, b, nullptr, 1, o) != 0, false);
        check("null-args/hjepa-lift", jepa_hjepa_lift(c, 2, b, 1, o) != 0, false);
        check("null-args/hjepa-action-embed", jepa_hjepa_action_embed(c, 1, b, 1, o) != 0, false);
        check("null-args/hjepa-action-encode", jepa_hjepa_action_encode(c, 2, b, 1, o) != 0, false);
        check("null-args/hjepa-predict", jepa_hjepa_predict(c, 1, b, b, 1, o) != 0, false);
        check("null-args/hjepa-rollout", jepa_hjepa_rollout(c, 1, b, 1, b, 1, 1, nullptr) != 0, false);
        check("null-args/hjepa-plan-cost", jepa_hjepa_plan_cost(c, 1, b, nullptr, nullptr, b, 1, 1, nullptr, nullptr) != 0, false);
        check("null-args/hjepa-solve", jepa_hjepa_solve(c, 1, b, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) != 0, false);
        check("null-args/hjepa-plan", jepa_hjepa_plan(c, nullptr, nullptr, nullptr, 1, nullptr, nullptr, nullptr, nullptr) != 0, false);
        check("null-args/ac-predict", jepa_ac_predict(c, b, 1, 1, b, b, o) != 0, false);
        check("null-args/ac-predict-all", jepa_ac_predict_all(c, b, 1, 1, b, b, o) != 0, false);
        check("null-args/ac-rollout", jepa_ac_rollout(c, b, 1, b, b, nullptr, 1, 1, nullptr) != 0, false);
        check("null-args/ac-context-new", jepa_ac_context_new(c, b, 1, nullptr, b) == nullptr, false);
        check("null-args/ac-rollout-cached", jepa_ac_rollout_cached(c, nullptr, b, nullptr, 1, 1, nullptr) != 0, false);
        check("null-args/ac-plan", jepa_ac_plan(c, nullptr, b, nullptr, nullptr, nullptr, nullptr) != 0, false);
    }
    jepa_ac_context_free(nullptr);
    check_ok("null-args/ac-context-getters", jepa_ac_context_n_frames(nullptr) == 0 && jepa_ac_context_capacity(nullptr) == 0);
    check("null-args/ac-context-update", jepa_ac_context_update(nullptr, buf, buf, buf) != 0, false);
    check("null-args/ac-context-trim", jepa_ac_context_trim(nullptr, 1) != 0, false);
    check("null-args/hjepa-horizons", jepa_hjepa_horizons(nullptr, nullptr, 1, 1, 1, 0, nullptr) != 0, false);
    check_ok("null-args/hjepa-tables", jepa_hjepa_norm_stats(m, nullptr, nullptr, nullptr, 0) == 0 &&
             jepa_hjepa_action_prior(nullptr, 1, nullptr, 0) == 0);
    jepa_ac_normalize(nullptr, nullptr, 1, 1);
    jepa_ac_next_state(nullptr, nullptr, nullptr, nullptr);
    jepa_ac_energy(nullptr, nullptr, 1, 1, 1, nullptr);
    jepa_softmax(nullptr, 1, nullptr);
    jepa_device_memory(-1, nullptr, nullptr);
    check_ok("null-args/top-k", jepa_top_k(nullptr, 1, 1, nullptr) == 0);
    check_ok("null-args/token-grid", jepa_token_grid(nullptr, 1, 8, 8, nullptr, nullptr, nullptr) == 0);

    int h = 0, w = 0;
    jepa_error_reset();
    check("null-args/load-image-path", jepa_load_image_rgb(nullptr, &h, &w) == nullptr);
    jepa_error_reset();
    check("null-args/load-image-size", jepa_load_image_rgb("missing.jpg", nullptr, nullptr) == nullptr);
    jepa_error_reset();
    check("null-args/preprocess-file", jepa_preprocess_image_file(m, nullptr, &h, &w) == nullptr);
    check("null-args/preprocess-params", jepa_preprocess_image_rgb_ex(nullptr, nullptr, 1, 1, &h, &w) == nullptr, false);
    check("null-args/preprocess-frames", jepa_preprocess_frames_rgb(m, nullptr, 1, 1, 1, &h, &w) == nullptr, false);
}

static void test_api_guards(jepa_model * m, jepa_context * ctx) {
    // Freeing a null handle is a no-op, twice over. (The other half of the "after close" contract —
    // reusing a handle that WAS freed — is undefined and is not tested; see the file header.)
    jepa_model_free(nullptr);
    jepa_context_free(nullptr);
    jepa_free(nullptr);

    jepa_output out = {};
    jepa_input in = { nullptr, 1, 3, 1, 8, 8 };
    jepa_error_reset();
    check("null-handles/encode-null-ctx", jepa_encode(nullptr, &in, &out) != 0, false);
    check("null-handles/encode-null-in", jepa_encode(ctx, nullptr, &out) != 0, false);
    check("null-handles/encode-null-out", jepa_encode(ctx, &in, nullptr) != 0, false);
    check("null-handles/encode-null-data", jepa_encode(ctx, &in, &out) != 0, false);
    check("null-handles/pool-mean-null", jepa_pool_mean(nullptr, &out, &out) != 0, false);
    check("null-handles/pool-cls-null", jepa_pool_cls(m, nullptr, &out) != 0, false);
    check("null-handles/head-null", jepa_head(nullptr, &out, &out) != 0, false);
    check("null-handles/predict-null", jepa_predict(nullptr, &out, nullptr, 1, nullptr, 1, &out) != 0, false);
    check("null-handles/lewm-predict-null", jepa_lewm_predict(nullptr, nullptr, nullptr, 1, &out) != 0, false);
    check("null-handles/lewm-rollout-null", jepa_lewm_rollout(nullptr, nullptr, 1, nullptr, 1, nullptr) != 0, false);
    check("null-handles/context-new-null", jepa_context_new(nullptr, jepa_context_default_params()) == nullptr, false);

    // shapes with a zero or negative extent
    std::vector<float> px(3 * 8 * 8, 0.1f);
    const int C = jepa_model_embed_dim(m) > 0 ? 3 : 3;
    struct { const char * name; jepa_input in; } bad[] = {
        { "shape/batch-0",    { px.data(), 0, C, 1, 8, 8 } },
        { "shape/batch-neg",  { px.data(), -1, C, 1, 8, 8 } },
        { "shape/frames-0",   { px.data(), 1, C, 0, 8, 8 } },
        { "shape/height-0",   { px.data(), 1, C, 1, 0, 8 } },
        { "shape/width-neg",  { px.data(), 1, C, 1, 8, -8 } },
        { "shape/chans-wrong",{ px.data(), 1, 1, 1, 8, 8 } },
        // the products of these overflow int64 / size_t, which is the whole point of the guard
        { "shape/absurd-hw",  { px.data(), 1, C, 1, 1 << 30, 1 << 30 } },
        { "shape/absurd-batch", { px.data(), 1 << 30, C, 1 << 30, 1 << 20, 1 << 20 } },
    };
    for (auto & b : bad) {
        jepa_error_reset();
        jepa_output o = {};
        check(b.name, jepa_encode(ctx, &b.in, &o) != 0);
        jepa_free(o.data);
    }

    // pooling on an output header that describes nothing
    jepa_output empty = { nullptr, 0, 0 };
    jepa_error_reset();
    check("pool/mean-empty", jepa_pool_mean(m, &empty, &out) != 0, false);
    std::vector<float> rows(16, 1.0f);
    jepa_output negdim = { rows.data(), 4, -8 };
    jepa_error_reset();
    check("pool/mean-negative-dim", jepa_pool_mean(m, &negdim, &out) != 0);
    jepa_error_reset();
    check("pool/cls-negative-dim", jepa_pool_cls(m, &negdim, &out) != 0);

    // device selection
    jepa_model_params mp = jepa_model_default_params();
    mp.device = 99999;
    jepa_error_reset();
    check("device/out-of-range", jepa_model_load_ex("models/gguf/nothing.gguf", &mp) == nullptr);
    jepa_error_reset();
    check("device/name-out-of-range", jepa_device_name(99999) == nullptr, false);
    check_ok("device/cpu-name", jepa_device_name(-1) != nullptr);

    // batch: 0 restores the default rather than building an empty graph
    const int before = jepa_context_max_batch(ctx);
    jepa_context_set_max_batch(ctx, 0);
    check_ok("batch/zero-restores-default", jepa_context_max_batch(ctx) > 0);
    jepa_context_set_max_batch(ctx, -5);
    check_ok("batch/negative-restores-default", jepa_context_max_batch(ctx) > 0);
    jepa_context_set_max_batch(ctx, before);
}

// --------------------------------------------------------------------------------------------
// 3. the graph-memory budget ($JEPA_MAX_GRAPH_MIB)
// --------------------------------------------------------------------------------------------
// The budget is read when the context is created, so each case gets its own context.
static void test_budget(jepa_model * m) {
    if (errs_setenv("JEPA_MAX_GRAPH_MIB", "1") != 0) return;
    jepa_context_params cp = jepa_context_default_params();
    cp.n_threads = 2;
    jepa_context * tight = jepa_context_new(m, cp);
    if (!tight) { printf("FAIL budget: no context\n"); g_fail++; errs_unsetenv("JEPA_MAX_GRAPH_MIB"); return; }

    // The encoder at the model's own crop. A learned-position model accepts exactly one input size,
    // so the way to make the budget bite is a small budget, not a big image; whether 1 MiB is small
    // enough depends on the model, and a model this cannot squeeze is skipped rather than faked.
    const int S = jepa_model_img_size(m);
    const int T = jepa_model_n_frames(m) > 0 ? jepa_model_n_frames(m) : 1;
    if (S > 0 && S <= 1024) {
        std::vector<float> px((size_t) 3 * T * S * S, 0.1f);
        jepa_input in = { px.data(), 1, 3, T, S, S };
        jepa_output out = {};
        jepa_error_reset();
        const int rc = jepa_encode(tight, &in, &out);
        if (rc == 0) skip("budget/oversized-image-refused", "this model fits one item in 1 MiB");
        else         check_msg("budget/oversized-image-refused", true, "JEPA_MAX_GRAPH_MIB");
        jepa_free(out.data);
    }
    // A clip that is absurd rather than merely large. The video families accept any multiple of the
    // tubelet, so n_frames is purely the caller's number and the budget is the only thing between it
    // and the allocator. The pixel buffer here is sized for ONE frame: jepa_encode_video refuses on
    // the budget before it reads a pixel, and if that ever stops being true ASAN says so here.
    if (T > 1 && S > 0) {
        std::vector<float> one((size_t) 3 * S * S, 0.1f);
        jepa_input in = { one.data(), 1, 3, T * 64, S, S };
        jepa_output out = {};
        jepa_error_reset();
        check_msg("budget/absurd-n_frames", jepa_encode(tight, &in, &out) != 0, "JEPA_MAX_GRAPH_MIB");
        jepa_free(out.data);
    }
    // The masked predictor: n_target is the caller's and used to size the graph unchecked.
    if (jepa_model_has_predictor(m)) {
        std::vector<float> rows((size_t) jepa_model_embed_dim(m) * 8, 0.1f);
        jepa_output enc = { rows.data(), 8, jepa_model_embed_dim(m) };
        std::vector<int32_t> ids(1 << 20);
        for (size_t i = 0; i < ids.size(); i++) ids[i] = (int32_t) (i % 8);
        jepa_output out = {};
        jepa_error_reset();
        const bool refused = jepa_predict(tight, &enc, ids.data(), 4, ids.data(), (int) ids.size(), &out) != 0;
        if (strstr(jepa_error_text(), "not the masked predictor")) {
            skip("budget/absurd-target-count", "this model's predictor is not the masked one");
        } else {
            check_msg("budget/absurd-target-count", refused, "JEPA_MAX_GRAPH_MIB");
        }
        jepa_free(out.data);
    }
    // The LeWM rollout: n_seed + n_steps used to be summed in int and then allocated.
    if (jepa_lewm_n_frames(m) > 0) {
        const int D = jepa_model_embed_dim(m), A = jepa_lewm_action_dim(m);
        std::vector<float> embs((size_t) D, 0.1f), acts((size_t) (A > 0 ? A : 1), 0.2f);
        // `out` is sized for one step only. The budget refusal happens before the rollout loop
        // writes anything, so this is safe — and if that ever stops being true, ASAN says so here.
        std::vector<float> out((size_t) D, 0.0f);
        jepa_error_reset();
        check_msg("budget/absurd-rollout-length",
                  jepa_lewm_rollout(tight, embs.data(), 1, acts.data(), 1 << 24, out.data()) != 0,
                  "JEPA_MAX_GRAPH_MIB");
    }
    jepa_context_free(tight);
    errs_unsetenv("JEPA_MAX_GRAPH_MIB");
}

// --------------------------------------------------------------------------------------------
// 4. the image pipeline on bytes nobody validated
// --------------------------------------------------------------------------------------------
static void test_images(jepa_model * m) {
    int h = 0, w = 0;
    // decode failures: a file that is not there, an empty file, a JPEG header over noise, a PNG
    // header over noise, and a PNG whose IHDR says it is 20000x20000
    jepa_error_reset();
    check("image/missing-file", jepa_load_image_rgb(tmp("no-such.jpg").c_str(), &h, &w) == nullptr);
    write_bytes(tmp("empty.jpg"), "", 0);
    jepa_error_reset();
    check("image/empty-file", jepa_load_image_rgb(tmp("empty.jpg").c_str(), &h, &w) == nullptr);

    std::vector<uint8_t> junk(4096);
    for (size_t i = 0; i < junk.size(); i++) junk[i] = (uint8_t) (i * 131 + 7);
    memcpy(junk.data(), "\xff\xd8\xff\xe0", 4);                   // JPEG SOI + APP0
    write_bytes(tmp("corrupt.jpg"), junk.data(), junk.size());
    jepa_error_reset();
    check("image/corrupt-jpeg", jepa_load_image_rgb(tmp("corrupt.jpg").c_str(), &h, &w) == nullptr);
    memcpy(junk.data(), "\x89PNG\r\n\x1a\n", 8);
    write_bytes(tmp("corrupt.png"), junk.data(), junk.size());
    jepa_error_reset();
    check("image/corrupt-png", jepa_load_image_rgb(tmp("corrupt.png").c_str(), &h, &w) == nullptr);

    // Raw-buffer entry points, where the caller states the geometry. 0x0 and a negative extent must
    // be refused; 1x1 must work (it is a legal, if silly, image); a 20000x1 buffer is the aspect
    // ratio that used to make the intermediate resize a 2.5 GiB allocation.
    std::vector<uint8_t> one(3, 200);
    int oh = 0, ow = 0;
    jepa_error_reset();
    check("preprocess/0x0", jepa_preprocess_image_rgb(m, one.data(), 0, 0, &oh, &ow) == nullptr, false);
    jepa_error_reset();
    check("preprocess/negative", jepa_preprocess_image_rgb(m, one.data(), -1, 8, &oh, &ow) == nullptr, false);
    jepa_error_reset();
    check("preprocess/null-buffer", jepa_preprocess_image_rgb(m, nullptr, 8, 8, &oh, &ow) == nullptr, false);
    float * px = jepa_preprocess_image_rgb(m, one.data(), 1, 1, &oh, &ow);
    check_ok("preprocess/1x1", px != nullptr && oh > 0 && ow > 0);
    jepa_free(px);

    {   // 20000x20000, actually allocated: the pipeline has to hold this inside its own bound
        const size_t n = (size_t) 20000 * 20000 * 3;
        std::vector<uint8_t> big;
        bool allocated = true;
        try { big.assign(n, 128); } catch (...) { allocated = false; }
        if (allocated) {
            jepa_error_reset();
            float * out = jepa_preprocess_image_rgb(m, big.data(), 20000, 20000, &oh, &ow);
            check_ok("preprocess/20000x20000", out != nullptr && oh == jepa_model_img_size(m));
            jepa_free(out);
        } else if (g_verbose) {
            printf("skip preprocess/20000x20000 (1.1 GiB would not allocate)\n");
        }
    }
    {   // the pathological aspect ratio, refused rather than resized into gigabytes
        std::vector<uint8_t> strip((size_t) 20000 * 3, 90);
        jepa_error_reset();
        float * out = jepa_preprocess_image_rgb(m, strip.data(), 1, 20000, &oh, &ow);
        // Either it is refused with a message, or the model's own resize_short keeps it small
        // enough to be legal. Both are correct; an unbounded allocation is not.
        if (out) { check_ok("preprocess/1x20000-bounded", oh > 0 && ow > 0); jepa_free(out); }
        else     { check("preprocess/1x20000-refused", true); }
    }

    // The exported resize on shapes it cannot do anything with: no crash, no write.
    std::vector<uint8_t> dst(3, 0);
    jepa_error_reset();
    jepa_resize_antialias_u8(one.data(), 0, 0, 3, dst.data(), 1, 1, JEPA_RESAMPLE_BILINEAR);
    check("resize/zero-input", true);
    jepa_resize_antialias_u8(one.data(), 1, 1, 3, dst.data(), 0, 0, JEPA_RESAMPLE_BILINEAR);
    check("resize/zero-output", true);
    jepa_resize_antialias_u8(nullptr, 1, 1, 3, dst.data(), 1, 1, JEPA_RESAMPLE_BILINEAR);
    check("resize/null-source", true);
}

// --------------------------------------------------------------------------------------------
int main(int argc, char ** argv) {
    std::vector<std::string> models;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) models.push_back(argv[++i]);
        else if (a == "-v" || a == "--verbose") g_verbose = true;
        else { fprintf(stderr, "usage: %s [--model MODEL.gguf ...] [-v]\n", argv[0]); return 2; }
    }

    // A temp directory of our own, so a parallel ctest run cannot collide with us.
    {
        const char * base = getenv("TMPDIR");
        if (!base || !*base) base = getenv("TEMP");
        g_tmpdir = std::string(base && *base ? base : "/tmp") + "/jepa-test-errors-" +
                   std::to_string((long) jepa_getpid());
        if (jepa_mkdir(g_tmpdir.c_str()) != 0) {
            fprintf(stderr, "cannot create %s\n", g_tmpdir.c_str());
            return 2;
        }
    }

    // stderr stays useful, but these cases are supposed to print: silence the expected noise unless
    // -v, and read the text back through jepa_error_text() instead.
    if (!g_verbose) {
        if (!freopen(
#ifdef _WIN32
                "NUL",
#else
                "/dev/null",
#endif
                "w", stderr)) { /* keep going with stderr as it was */ }
    }

    test_loader();
    test_v21_hier();
    test_hjepa();

    // Cases that need a real model. The forged one is fine for most of them and is what runs when
    // no --model was given, so this block runs everywhere; --model is repeatable because the budget
    // cases are per-family (a projector and a rollout on LeWM, a masked predictor on V-JEPA 2).
    if (models.empty()) models.push_back(tmp("good.gguf"));
    for (const std::string & use : models) {
        jepa_error_reset();
        jepa_model * m = jepa_model_load(use.c_str(), false);
        if (!m) {
            printf("FAIL could not load %s for the inference cases: %s\n", use.c_str(), jepa_error_text());
            g_fail++;
            continue;
        }
        jepa_context_params cp = jepa_context_default_params();
        cp.n_threads = 2;
        jepa_context * ctx = jepa_context_new(m, cp);
        if (!ctx) { printf("FAIL no context for %s\n", use.c_str()); g_fail++; }
        else {
            test_api_guards(m, ctx);
            test_null_arguments(m, ctx);
            test_images(m);
            jepa_context_free(ctx);
            test_budget(m);
        }
        jepa_model_free(m);
    }

    // clean up: the forged files, then the directory
    for (const std::string & p : g_written) remove(p.c_str());
#ifdef _WIN32
    _rmdir(g_tmpdir.c_str());
#else
    rmdir(g_tmpdir.c_str());
#endif
    if (!g_verbose) { /* stderr was redirected; stdout still carries the result line */ }
    std::string used;
    for (const std::string & p : models) used += (used.empty() ? "" : ", ") + p;
    printf("test-errors: %d passed, %d failed, %d skipped (models: %s)\n", g_pass, g_fail, g_skip, used.c_str());
    fflush(stdout);
    return g_fail == 0 ? 0 : 1;
}
