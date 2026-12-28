#include "loader/gguf-reader.h"

#include <sstream>

namespace {

// Element `i` of a run of numbers. False when the type is not an integer (a bool counts as one).
bool as_int(gguf_type type, const void * data, size_t i, int64_t & out) {
    switch (type) {
        case GGUF_TYPE_UINT8:  out = ((const uint8_t *)  data)[i]; return true;
        case GGUF_TYPE_INT8:   out = ((const int8_t *)   data)[i]; return true;
        case GGUF_TYPE_UINT16: out = ((const uint16_t *) data)[i]; return true;
        case GGUF_TYPE_INT16:  out = ((const int16_t *)  data)[i]; return true;
        case GGUF_TYPE_UINT32: out = ((const uint32_t *) data)[i]; return true;
        case GGUF_TYPE_INT32:  out = ((const int32_t *)  data)[i]; return true;
        case GGUF_TYPE_INT64:  out = ((const int64_t *)  data)[i]; return true;
        case GGUF_TYPE_BOOL:   out = ((const int8_t *)   data)[i] != 0; return true;
        case GGUF_TYPE_UINT64: {
            const uint64_t v = ((const uint64_t *) data)[i];
            out = v > (uint64_t) INT64_MAX ? INT64_MAX : (int64_t) v;   // past every range either way
            return true;
        }
        default: return false;
    }
}

bool as_float(gguf_type type, const void * data, size_t i, float & out) {
    int64_t v = 0;
    switch (type) {
        case GGUF_TYPE_FLOAT32: out = ((const float *) data)[i]; return true;
        case GGUF_TYPE_FLOAT64: out = (float) ((const double *) data)[i]; return true;
        default:
            if (!as_int(type, data, i, v)) return false;
            out = (float) v;
            return true;
    }
}

void print(std::ostream & os, gguf_type type, const void * data, size_t i) {
    int64_t v = 0;
    switch (type) {
        case GGUF_TYPE_BOOL:    os << (((const int8_t *) data)[i] ? "true" : "false"); break;
        case GGUF_TYPE_UINT64:  os << ((const uint64_t *) data)[i]; break;
        case GGUF_TYPE_FLOAT32: os << ((const float *) data)[i]; break;
        case GGUF_TYPE_FLOAT64: os << ((const double *) data)[i]; break;
        default:
            if (as_int(type, data, i, v)) os << v;
            else                          os << '?';
    }
}

}  // namespace

jepa_gguf_reader::numbers jepa_gguf_reader::find_numbers(const char * key) const {
    const int64_t id = gguf_find_key(gg_, key);
    if (id < 0) return {};
    const gguf_type type = gguf_get_kv_type(gg_, id);
    if (type == GGUF_TYPE_STRING) return {};
    if (type != GGUF_TYPE_ARRAY) return { gguf_get_val_data(gg_, id), type, 1, false };
    const gguf_type element = gguf_get_arr_type(gg_, id);
    if (element == GGUF_TYPE_STRING) return {};
    return { gguf_get_arr_data(gg_, id), element, gguf_get_arr_n(gg_, id), true };
}

int64_t jepa_gguf_reader::get_int(const char * key, int64_t fallback) const {
    const numbers x = find_numbers(key);
    int64_t v = 0;
    return x.data && !x.is_array && as_int(x.type, x.data, 0, v) ? v : fallback;
}

float jepa_gguf_reader::get_float(const char * key, float fallback) const {
    const numbers x = find_numbers(key);
    float v = 0;
    return x.data && !x.is_array && as_float(x.type, x.data, 0, v) ? v : fallback;
}

std::string jepa_gguf_reader::get_str(const char * key, const std::string & fallback) const {
    const int64_t id = gguf_find_key(gg_, key);
    if (id < 0 || gguf_get_kv_type(gg_, id) != GGUF_TYPE_STRING) return fallback;
    return gguf_get_val_str(gg_, id);
}

std::vector<int64_t> jepa_gguf_reader::get_ints(const char * key) const {
    const numbers x = find_numbers(key);
    if (!x.is_array) return {};
    std::vector<int64_t> v(x.n);
    for (size_t i = 0; i < x.n; i++) {
        if (!as_int(x.type, x.data, i, v[i])) return {};
    }
    return v;
}

std::vector<float> jepa_gguf_reader::get_floats(const char * key) const {
    const numbers x = find_numbers(key);
    if (!x.is_array) return {};
    std::vector<float> v(x.n);
    for (size_t i = 0; i < x.n; i++) {
        if (!as_float(x.type, x.data, i, v[i])) return {};
    }
    return v;
}

std::vector<std::string> jepa_gguf_reader::get_strs(const char * key) const {
    const int64_t id = gguf_find_key(gg_, key);
    if (id < 0 || gguf_get_kv_type(gg_, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(gg_, id) != GGUF_TYPE_STRING) return {};
    std::vector<std::string> v;
    const size_t n = gguf_get_arr_n(gg_, id);
    v.reserve(n);
    for (size_t i = 0; i < n; i++) v.emplace_back(gguf_get_arr_str(gg_, id, i));
    return v;
}

std::string jepa_gguf_reader::render(int64_t id) const {
    std::ostringstream os;
    const gguf_type type = gguf_get_kv_type(gg_, id);
    if (type == GGUF_TYPE_STRING) {
        os << '"' << gguf_get_val_str(gg_, id) << '"';
    } else if (type != GGUF_TYPE_ARRAY) {
        print(os, type, gguf_get_val_data(gg_, id), 0);
    } else {
        const gguf_type element = gguf_get_arr_type(gg_, id);
        const void * data = element == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(gg_, id);
        const size_t n = gguf_get_arr_n(gg_, id), shown = n > 16 ? 16 : n;
        os << '[';
        for (size_t i = 0; i < shown; i++) {
            if (i) os << ", ";
            if (data) print(os, element, data, i);
            else      os << '"' << gguf_get_arr_str(gg_, id, i) << '"';
        }
        if (shown < n) os << ", ... (" << n << " items)";
        os << ']';
    }
    return os.str();
}
