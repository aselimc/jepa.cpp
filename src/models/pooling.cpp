#include "core/api-guard.h"
#include "core/log.h"
#include "core/model.h"
#include "core/output.h"
#include "jepa.h"

#include <vector>

int jepa_pool_mean(const jepa_model * model, const jepa_output * enc, jepa_output * out) try {
    if (!model || !enc || !out || !enc->data) return -1;
    const int64_t skip = jepa_model_n_prefix_tokens(model);
    const int64_t D = enc->dim, n = enc->n_tokens - skip;
    // enc is a plain struct the caller fills in: a non-positive dim would become a huge size_t in
    // the calloc below, and a row count under the prefix would walk backwards through the buffer.
    if (D <= 0 || enc->n_tokens <= 0) {
        jepa_log("jepa: jepa_pool_mean: encoder output is [%lld tokens, %lld dims]\n",
                 (long long) enc->n_tokens, (long long) D);
        return -1;
    }
    if (n <= 0) return -1;
    jepa_rows mean;
    if (!mean.alloc(1, D)) return -1;
    std::vector<double> acc((size_t) D, 0.0);
    for (int64_t i = skip; i < enc->n_tokens; i++) {
        const float * row = enc->data + i * D;
        for (int64_t d = 0; d < D; d++) acc[d] += row[d];
    }
    for (int64_t d = 0; d < D; d++) mean.data()[d] = (float) (acc[d] / (double) n);
    mean.release_to(out);
    return 0;
} JEPA_API_CATCH(-1)

int jepa_pool_cls(const jepa_model * model, const jepa_output * enc, jepa_output * out) try {
    if (!model || !enc || !out || !enc->data) return -1;
    if (!model->hp.enc.cls_token) {
        jepa_log("jepa: jepa_pool_cls: model has no CLS token\n");
        return -1;
    }
    if (enc->dim <= 0 || enc->n_tokens < 1) {
        jepa_log("jepa: jepa_pool_cls: encoder output is [%lld tokens, %lld dims]\n",
                 (long long) enc->n_tokens, (long long) enc->dim);
        return -1;
    }
    return jepa_output_copy(out, enc->data, 1, enc->dim);
} JEPA_API_CATCH(-1)
