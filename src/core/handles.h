// RAII for the C handles of ggml and stdio: std::unique_ptr with the matching free function.
#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdio>
#include <memory>

template <auto Free>
struct jepa_handle_deleter {
    template <typename T>
    void operator()(T * p) const noexcept { Free(p); }
};

using jepa_ggml_context_ptr   = std::unique_ptr<ggml_context,        jepa_handle_deleter<ggml_free>>;
using jepa_gguf_context_ptr   = std::unique_ptr<gguf_context,        jepa_handle_deleter<gguf_free>>;
using jepa_backend_ptr        = std::unique_ptr<ggml_backend,        jepa_handle_deleter<ggml_backend_free>>;
using jepa_backend_buffer_ptr = std::unique_ptr<ggml_backend_buffer, jepa_handle_deleter<ggml_backend_buffer_free>>;
using jepa_gallocr_ptr        = std::unique_ptr<ggml_gallocr,        jepa_handle_deleter<ggml_gallocr_free>>;
using jepa_file_ptr           = std::unique_ptr<FILE,                jepa_handle_deleter<fclose>>;
