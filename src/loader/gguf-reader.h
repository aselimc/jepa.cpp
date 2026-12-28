// Typed access to the key/value section of a GGUF nobody here wrote.
#pragma once

#include "gguf.h"

#include <cstdint>
#include <string>
#include <vector>

class jepa_gguf_reader {
public:
    explicit jepa_gguf_reader(const gguf_context * gg) : gg_(gg) {}

    bool has(const char * key) const { return gguf_find_key(gg_, key) >= 0; }

    // The value at `key`, or `fallback` when the key is absent or holds another kind of value.
    // Integers of any width are widened, never narrowed: range checks see what the file says.
    int64_t     get_int(const char * key, int64_t fallback) const;
    float       get_float(const char * key, float fallback) const;
    bool        get_bool(const char * key, bool fallback) const { return get_int(key, fallback) != 0; }
    std::string get_str(const char * key, const std::string & fallback) const;

    // The elements at `key`; empty when it is absent or holds anything else.
    std::vector<int64_t>     get_ints(const char * key) const;
    std::vector<float>       get_floats(const char * key) const;
    std::vector<std::string> get_strs(const char * key) const;

    // Any key as text; arrays are cut after 16 elements.
    std::string render(int64_t id) const;

private:
    // Where the numbers of a key are, a scalar being one element. data is null for anything else.
    struct numbers {
        const void * data = nullptr;
        gguf_type    type = GGUF_TYPE_COUNT;
        size_t       n = 0;
        bool         is_array = false;
    };
    numbers find_numbers(const char * key) const;

    const gguf_context * gg_;
};
