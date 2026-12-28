// The exception boundary of the C API.
//
// Callers of include/jepa.h may be C, or a language binding with no idea what a C++ exception is, so
// none may cross it: an uncaught std::bad_alloc from a std::vector would end the process. Every
// entry point that can allocate is a function-try-block closed by one of the macros below:
//
//   int jepa_encode(...) try {
//       ...
//   } JEPA_API_CATCH(-1)
//
// Resources on the way out are the job of destructors (core/output.h, core/handles.h), not of the
// handler, which only turns the exception into a log line and the entry point's error value.
#pragma once

// Log the exception being handled, as "jepa: <fn>: <reason>". Only valid inside a catch handler.
void jepa_report_exception(const char * fn) noexcept;

#define JEPA_API_CATCH(error_value)          \
    catch (...) {                            \
        jepa_report_exception(__func__);     \
        return error_value;                  \
    }

#define JEPA_API_CATCH_VOID                  \
    catch (...) {                            \
        jepa_report_exception(__func__);     \
    }
