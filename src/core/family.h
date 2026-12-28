// The model families this engine knows, and what sets one apart: adding one starts here.
#pragma once

#include "core/hparams.h"

struct jepa_family {
    jepa_family_id id;
    const char *   name;            // jepa.family
    bool           implemented;     // there is an encoder graph for it
    bool           video;           // encodes clips on a T x H x W grid; otherwise every frame on its own
    bool           rope3d;          // positions are 3-D RoPE
    bool           gpu_prec_f32;    // GGML_PREC_F32 on every mul_mat of a GPU context by default
};

// The entry of `id`; an unnamed, unimplemented one for JEPA_FAMILY_UNKNOWN.
const jepa_family & jepa_family_of(jepa_family_id id);
