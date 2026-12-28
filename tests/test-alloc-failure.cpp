// test-alloc-failure — running out of memory is an error return, never an exception out of a C API.
//
//   test-alloc-failure [--model MODEL.gguf ...] [-v]
//
// Global operator new is replaced by one that fails on request. Each operation below is run with its
// first allocation failing, then its second, and so on until it gets through without meeting the
// failure. Every run has to come back: with an error value, a message and no half-filled output, or
// with a success if the allocation that failed was one the library can do without (the copy of a log
// line, an extra worker thread). Under ASAN the same sweep shows that nothing leaks on the way out.
//
// Only allocations of the calling thread fail, and never one ggml makes for itself: ggml does not
// survive those (ggml_vbuffer_alloc dereferences the null it gets back), which is not something this
// library can turn into an error. Telling the two apart takes a stack trace and ggml in a shared
// library of its own, the default; the test says SKIP where it has neither.
//
// With no --model it forges one tiny file per predictor kind (tests/forge-gguf.h), so it needs no
// weights.
#include "jepa.h"
#include "forge-gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <new>
#include <string>
#include <vector>

// --------------------------------------------------------------------------------------------
// the failing allocator
// --------------------------------------------------------------------------------------------
static thread_local long g_countdown = 0;   // 0 = off; n = the n-th allocation from here fails
static thread_local bool g_fired = false;

#if __has_include(<execinfo.h>) && __has_include(<dlfcn.h>)
#include <dlfcn.h>
#include <execinfo.h>
static bool is_ggml(const void * address) {
    Dl_info info;
    return dladdr(address, &info) && info.dli_fname && strstr(info.dli_fname, "libggml");
}
static bool can_tell_ggml_apart() { return is_ggml((const void *) &ggml_init); }
// ggml never calls back into this library, so any frame of it on the stack makes the request its own.
static bool called_by_ggml() {
    void * frames[32];
    const int n = backtrace(frames, 32);
    return std::any_of(frames, frames + n, is_ggml);
}
#else
static bool can_tell_ggml_apart() { return false; }
static bool called_by_ggml() { return false; }
#endif

static void * counted_malloc(std::size_t n) {
    if (g_countdown > 0 && !called_by_ggml() && --g_countdown == 0) {
        g_fired = true;
        return nullptr;
    }
    return std::malloc(n ? n : 1);
}

static void * checked_malloc(std::size_t n) {
    if (void * p = counted_malloc(n)) return p;
    throw std::bad_alloc();
}

void * operator new(std::size_t n)   { return checked_malloc(n); }
void * operator new[](std::size_t n) { return checked_malloc(n); }
void * operator new(std::size_t n, const std::nothrow_t &) noexcept   { return counted_malloc(n); }
void * operator new[](std::size_t n, const std::nothrow_t &) noexcept { return counted_malloc(n); }
void operator delete(void * p) noexcept { std::free(p); }
void operator delete[](void * p) noexcept { std::free(p); }
void operator delete(void * p, std::size_t) noexcept { std::free(p); }
void operator delete[](void * p, std::size_t) noexcept { std::free(p); }
void operator delete(void * p, const std::nothrow_t &) noexcept { std::free(p); }
void operator delete[](void * p, const std::nothrow_t &) noexcept { std::free(p); }

// --------------------------------------------------------------------------------------------
// the sweep
// --------------------------------------------------------------------------------------------
static int  g_fail = 0;
static bool g_verbose = false;

// `op` returns whether the entry point reported success, having released what it was given.
static void sweep(const std::string & name, const std::function<bool()> & op) {
    int n_refused = 0, n_survived = 0;
    for (long n = 1;; n += 1 + n / 32) {   // every one of the first 32, then ever larger steps
        jepa_error_reset();
        g_fired = false;
        g_countdown = n;
        const bool ok = op();
        g_countdown = 0;
        if (!g_fired) {
            if (!ok) {
                printf("FAIL %-28s fails without an allocation failure: %s\n", name.c_str(), jepa_error_text());
                g_fail++;
            }
            break;
        }
        if (ok) { n_survived++; continue; }
        n_refused++;
        if (!jepa_error_text()[0]) {
            printf("FAIL %-28s allocation %ld failed and nothing says why\n", name.c_str(), n);
            g_fail++;
        }
    }
    if (n_refused == 0) {
        printf("FAIL %-28s no allocation failure was ever reported\n", name.c_str());
        g_fail++;
    }
    if (g_verbose) printf("ok   %-28s %d refused, %d done without\n", name.c_str(), n_refused, n_survived);
}

// For the entry points that fill a jepa_output: an error leaves nothing behind.
static void sweep_output(const std::string & name, const std::function<int(jepa_output *)> & call) {
    sweep(name, [&] {
        jepa_output out = {};
        const bool ok = call(&out) == 0;
        if (!ok && out.data) {
            printf("FAIL %-28s an error came with an output buffer\n", name.c_str());
            g_fail++;
        }
        jepa_free(out.data);
        return ok;
    });
}

static void test_planning(jepa_model * m, jepa_context * ctx) {
    const int D = jepa_hjepa_embed_dim(m, 1), A = jepa_hjepa_action_dim(m, 1), F = jepa_hjepa_proprio_dim(m);
    const std::vector<float> cls((size_t) 4 * jepa_model_embed_dim(m), 0.1f), proprio((size_t) 4 * std::max(F, 1), 0.1f);
    const std::vector<float> s((size_t) 4 * D, 0.1f), a((size_t) 4 * A, 0.1f);
    sweep_output("hjepa-embed", [&](jepa_output * o) { return jepa_hjepa_embed(ctx, cls.data(), F ? proprio.data() : nullptr, 4, o); });
    sweep_output("hjepa-predict", [&](jepa_output * o) { return jepa_hjepa_predict(ctx, 1, s.data(), a.data(), 1, o); });
    std::vector<float> rolled((size_t) 2 * D);
    sweep("hjepa-rollout", [&] { return jepa_hjepa_rollout(ctx, 1, s.data(), 1, a.data(), 2, 1, rolled.data()) == 0; });

    jepa_hjepa_goal goal = {};
    goal.states = s.data();
    goal.n_states = 1;
    jepa_hjepa_level_plan plan = jepa_hjepa_level_plan_default();
    plan.horizon = 2;
    plan.n_samples = 9;
    plan.n_steps = 2;
    std::vector<float> actions((size_t) 2 * A);
    // a fresh context each time, so that reading the planner's weights back is swept as well
    sweep("hjepa-solve", [&] {
        jepa_context_params cp = jepa_context_default_params();
        cp.n_threads = 2;
        jepa_context * c = jepa_context_new(m, cp);
        const bool ok = c && jepa_hjepa_solve(c, 1, s.data(), &goal, &plan, nullptr, nullptr, actions.data(), nullptr, nullptr, nullptr) == 0;
        jepa_context_free(c);
        return ok;
    });
}

static void test_action_conditioned(jepa_model * m, jepa_context * ctx) {
    const int A = jepa_ac_action_dim(m), S = jepa_ac_state_dim(m);
    const size_t frame = (size_t) jepa_ac_tokens_per_frame(m) * (size_t) jepa_model_embed_dim(m);
    const std::vector<float> x(3 * frame, 0.1f), a((size_t) 4 * A, 0.1f), s((size_t) 4 * S, 0.1f);
    std::vector<float> rolled(4 * frame);
    sweep_output("ac-predict", [&](jepa_output * o) { return jepa_ac_predict(ctx, x.data(), 2, 1, a.data(), s.data(), o); });
    sweep("ac-rollout", [&] {
        return jepa_ac_rollout(ctx, x.data(), 1, s.data(), a.data(), s.data(), 2, 2, rolled.data()) == 0;
    });
    sweep("ac-context", [&] {
        jepa_ac_context * h = jepa_ac_context_new(ctx, x.data(), 3, a.data(), s.data());
        const bool ok = h && jepa_ac_context_trim(h, 1) == 0 &&
                        jepa_ac_rollout_cached(ctx, h, a.data(), s.data(), 2, 2, rolled.data()) == 0;
        jepa_ac_context_free(h);
        return ok;
    });
    if (A < 7) return;   // the CEM samples translation and the gripper of a 7-d action
    jepa_ac_context * h = jepa_ac_context_new(ctx, x.data(), 1, nullptr, s.data());
    jepa_ac_cem_params cem = jepa_ac_cem_default_params();
    cem.samples = 2;
    cem.topk = 1;
    cem.cem_steps = 2;
    std::vector<float> plan((size_t) A);
    sweep("ac-plan", [&] { return jepa_ac_plan(ctx, h, x.data(), &cem, nullptr, plan.data(), nullptr) == 0; });
    jepa_ac_context_free(h);
}

static void test_model(const std::string & path) {
    printf("%s\n", path.c_str());
    sweep("model-load", [&] {
        jepa_model * m = jepa_model_load(path.c_str(), false);
        jepa_model_free(m);
        return m != nullptr;
    });
    jepa_model * m = jepa_model_load(path.c_str(), false);
    if (!m) { printf("FAIL cannot load %s: %s\n", path.c_str(), jepa_error_text()); g_fail++; return; }
    jepa_context_params cp = jepa_context_default_params();
    cp.n_threads = 2;
    sweep("context-new", [&] {
        jepa_context * c = jepa_context_new(m, cp);
        jepa_context_free(c);
        return c != nullptr;
    });
    jepa_context * ctx = jepa_context_new(m, cp);

    const std::vector<uint8_t> rgb((size_t) 40 * 30 * 3, 90);
    sweep("preprocess", [&] {
        int h = 0, w = 0;
        float * px = jepa_preprocess_image_rgb(m, rgb.data(), 40, 30, &h, &w);
        jepa_free(px);
        return px != nullptr;
    });
    const float logits[4] = { 0.1f, 0.4f, 0.2f, 0.3f };
    int32_t top[2];
    sweep("top-k", [&] { return jepa_top_k(logits, 4, 2, top) == 2; });

    const int S = jepa_model_img_size(m), T = jepa_model_tubelet_size(m), D = jepa_model_embed_dim(m);
    const std::vector<float> px((size_t) 3 * T * S * S, 0.1f);
    const jepa_input in = { px.data(), 1, 3, T, S, S };
    sweep_output("encode", [&](jepa_output * o) { return jepa_encode(ctx, &in, o); });
    jepa_output enc = {};
    if (jepa_encode(ctx, &in, &enc) == 0) {
        sweep_output("pool-mean", [&](jepa_output * o) { return jepa_pool_mean(m, &enc, o); });
        if (jepa_model_has_projector(m)) sweep_output("project", [&](jepa_output * o) { return jepa_lewm_project(ctx, &enc, o); });
        if (jepa_model_has_head(m))      sweep_output("head", [&](jepa_output * o) { return jepa_head(ctx, &enc, o); });
    }
    jepa_free(enc.data);
    if (const int W = jepa_model_pred_input_dim(m)) {
        const bool hier = W != D;   // this predictor reads the hierarchical levels
        jepa_output rows = {};
        if (hier) sweep_output("encode-hier", [&](jepa_output * o) { return jepa_encode_hier(ctx, &in, o); });
        if ((hier ? jepa_encode_hier(ctx, &in, &rows) : jepa_encode(ctx, &in, &rows)) == 0) {
            sweep_output("predict", [&](jepa_output * o) { return jepa_predict(ctx, &rows, nullptr, 4, nullptr, 4, o); });
        }
        jepa_free(rows.data);
    }
    if (jepa_ac_tokens_per_frame(m) > 0) test_action_conditioned(m, ctx);
    if (jepa_model_has_projector(m) && jepa_lewm_action_dim(m) > 0) {
        const std::vector<float> s((size_t) 4 * D, 0.1f), a((size_t) 4 * jepa_lewm_action_dim(m), 0.1f);
        std::vector<float> rolled((size_t) 3 * D);
        sweep("lewm-rollout", [&] { return jepa_lewm_rollout(ctx, s.data(), 1, a.data(), 3, rolled.data()) == 0; });
    }
    if (jepa_hjepa_n_levels(m) > 0) test_planning(m, ctx);
    jepa_context_free(ctx);
    jepa_model_free(m);
}

int main(int argc, char ** argv) {
    std::vector<std::string> models;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) models.push_back(argv[++i]);
        else if (!strcmp(argv[i], "-v")) g_verbose = true;
        else { fprintf(stderr, "usage: %s [--model MODEL.gguf ...] [-v]\n", argv[0]); return 2; }
    }
    if (!can_tell_ggml_apart()) {
        printf("SKIP test-alloc-failure: ggml's allocations cannot be told from ours in this build\n");
        return 0;
    }
    std::vector<std::string> forged;
    if (models.empty()) {
        forge_opts ac, hjepa;
        ac.ac_pred = true;
        ac.ac_action_dim = ac.ac_state_dim = 7;
        hjepa.family = "hjepa";
        hjepa.hjepa = hjepa.hj_proprio = true;
        const struct { const char * file; forge_opts opts; } files[] = {   // written to the working directory
            { "alloc-failure-hfvit.gguf", forge_opts() }, { "alloc-failure-ac.gguf", ac },
            { "alloc-failure-hjepa.gguf", hjepa },        { "alloc-failure-masked.gguf", forge_v21(2) },
        };
        for (const auto & f : files) {
            forge(f.file, f.opts);
            forged.push_back(f.file);
        }
        models = forged;
    }
    for (const std::string & p : models) test_model(p);
    for (const std::string & p : forged) std::remove(p.c_str());
    printf("test-alloc-failure: %s\n", g_fail ? "FAILED" : "passed");
    return g_fail ? 1 : 0;
}
