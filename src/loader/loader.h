// Reading a GGUF somebody else wrote (docs/architecture.md "Robustness").
#pragma once

#include "core/hparams.h"
#include "core/model.h"
#include "gguf.h"

// Parse every general.* / jepa.* key of an opened GGUF into hp. Returns false on a hard error
// (missing mandatory key, unknown family).
bool jepa_hparams_from_gguf(const gguf_context * gg, jepa_hparams & hp);

// Log and refuse an integer outside [lo, hi].
bool jepa_kv_range(const char * key, int64_t v, int64_t lo, int64_t hi);

// hjepa: fill hj_pred_layers / hj_act_enc_layers and check every lvl.* tensor the graph builders
// of src/models/hjepa.cpp touch (presence, shape, dtype). False = refuse the file.
bool jepa_hjepa_bind(jepa_model & m);
