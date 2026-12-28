// Ownership of the malloc'd buffers the C API hands out.
//
// The caller frees jepa_output::data with jepa_free(), so it has to come from malloc; until an entry
// point has succeeded it belongs to one of these, and every early return or exception releases it.
#pragma once
#include "jepa.h"

#include <cstdlib>
#include <memory>

struct jepa_malloc_deleter {
    void operator()(void * p) const noexcept { free(p); }
};

template <typename T>
using jepa_malloc_ptr = std::unique_ptr<T, jepa_malloc_deleter>;

// A [n_rows, dim] float matrix on its way to becoming a jepa_output.
class jepa_rows {
public:
    // Reserve the matrix. False, with a log line, when the shape is not positive or does not fit.
    bool alloc(int64_t n_rows, int64_t dim);

    float * data() const { return data_.get(); }
    size_t  size() const { return (size_t) n_rows_ * (size_t) dim_; }   // in floats
    size_t  n_bytes() const { return size() * sizeof(float); }

    // Transfer ownership to the caller's struct.
    void release_to(jepa_output * out) {
        out->n_tokens = n_rows_;
        out->dim      = dim_;
        out->data     = data_.release();
    }

private:
    jepa_malloc_ptr<float> data_;
    int64_t n_rows_ = 0, dim_ = 0;
};

// Copy [n_rows, dim] floats into a new buffer owned by `out`. Returns 0, or -1 with `out` untouched.
int jepa_output_copy(jepa_output * out, const float * data, int64_t n_rows, int64_t dim);

// An output owned by the library itself: what an entry point returned to another entry point.
struct jepa_owned_output : jepa_output {
    jepa_owned_output() : jepa_output{} {}
    ~jepa_owned_output() { free(data); }
    jepa_owned_output(const jepa_owned_output &) = delete;
    jepa_owned_output & operator=(const jepa_owned_output &) = delete;
};
