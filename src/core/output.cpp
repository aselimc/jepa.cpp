#include "core/output.h"
#include "core/log.h"

#include <cstring>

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
