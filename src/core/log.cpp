#include "core/log.h"
#include "core/api-guard.h"
#include "jepa.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <exception>
#include <new>
#include <string>

// Diagnostics capture (jepa_error_text). Every jepa_log line is teed into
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
