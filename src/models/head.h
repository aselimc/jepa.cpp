// The attentive-pool classification head of the V-JEPA 2 video classifiers.
#pragma once

#include "core/context.h"

// Attentive pooler + classifier (see scripts/jepa_convert/VJEPA_NOTES.md S2): `inp` [D, N] encoder
// tokens. Returns the logits [n_classes, 1]; *pooled_out receives the pooler output [D, 1]
// (= the classifier input) when non-null.
ggml_tensor * jepa_build_head(jepa_context * ctx, ggml_tensor * inp, ggml_tensor ** pooled_out);
