// Diagnostics: one printf-style line to stderr, kept for jepa_error_text() as well.
#pragma once

// Safe in a catch handler and when out of memory.
void jepa_log(const char * fmt, ...) noexcept;
