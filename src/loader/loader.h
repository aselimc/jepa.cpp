// Reading a GGUF somebody else wrote (docs/architecture.md "Robustness").
#pragma once

#include "core/hparams.h"
#include "core/model.h"
#include "gguf.h"

// Parse every general.* / jepa.* key of an opened GGUF into hp. Returns false on a hard error
// (missing mandatory key, unknown family).
bool jepa_hparams_from_gguf(const gguf_context * gg, jepa_hparams & hp);

// Whether the encoder, predictor and head tensors of a bound model are all there, with the dtypes and
// shapes the graph builders rely on. False (and logged) = refuse the file.
bool jepa_validate_tensors(const jepa_model & m);

// hjepa: fill hj_pred_layers / hj_act_enc_layers and check every lvl.* tensor the graph builders
// of src/models/hjepa.cpp touch (presence, shape, dtype). False = refuse the file.
bool jepa_hjepa_bind(jepa_model & m);
