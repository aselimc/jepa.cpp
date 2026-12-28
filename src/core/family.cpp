#include "core/family.h"

// gpu_prec_f32: whether a GPU context marks every mul_mat GGML_PREC_F32 by default.
//
// Two measurements decide each family, both on docs/performance.md ("Accumulation precision on a
// GPU") and both from committed artifacts. First, the family's GPU parity tier with f16
// accumulation: `tests/results/gpu-prec.json` runs test-parity over every fixture sample of every
// dtype at both settings, and the tiers themselves are unchanged. Second, the speed: f16
// accumulation is a win only where the GEMM is small enough for cuBLAS's F32-output conversion to
// matter, and a loss on long sequences.
//
// Only f16 weights are affected at all. A quantized file takes mmq, which never reaches cuBLAS, and
// ggml's "F32" path is TF32 by way of CUBLAS_GEMM_DEFAULT_TENSOR_OP and cannot be made strict from
// here; the flash-attention accumulator is set separately and is always GGML_PREC_F32.
//
//   ijepa     f32 — f16 accumulation FAILS the image f16 tier (worst token 0.8938 against the 0.90
//                   bar, rel_max 0.2021 against 0.15, on coco_000000039769), for the largest
//                   speed-up in the table: 15.88 -> 8.92 ms. The gate wins.
//   vjepa2    f32 — FAILS the video f16 tier (token-map mean 0.9887 against 0.99, rel_max 0.6953
//                   against 0.5, on bowling). Covers ViT-L, the SSv2 classifier, ViT-g and the
//                   2-AC encoder; 47.54 -> 38.42 ms at 2048 tokens if it had passed.
//   vjepa2_1  f32 — passes every tier, but only its 576-token image shape is faster (4.55 -> 3.53
//                   ms); its 4 608- and 18 432-token clips lose 2-4 %, and clips are the shapes
//                   this family exists for. $JEPA_GPU_PREC=f16 is there for the image case.
//   lewm      f32 — passes every tier with no time to gain: f16 accumulation measures consistently
//                   slower at this size, 0.878-0.881 ms against 0.850-0.853 over four alternating
//                   launches of each, on a 257-token encode that is launch-bound anyway.
//   hfvit     f16 — passes every tier with room (token map 0.999994 -> 0.999988 mean, rel_max
//                   5.8e-03 -> 6.3e-03) and gains 1.11x (1.132 -> 1.018 ms).
//   levjepa   f16 — passes every tier with room (rel_max 4.1e-03 -> 1.6e-02 against a 0.62 bar)
//                   and gains 1.06x (89.85 -> 84.72 ms at 3 137 tokens).
//   vjepa     f32 — no released weights and no fixtures, so nothing is measured: it keeps the
//                   conservative setting.
static const jepa_family FAMILIES[] = {
    // id                   name        implemented  video  rope3d  gpu_prec_f32
    { JEPA_FAMILY_UNKNOWN,  "",         false,       false, false,  true  },
    { JEPA_FAMILY_IJEPA,    "ijepa",    true,        false, false,  true  },
    { JEPA_FAMILY_VJEPA,    "vjepa",    false,       true,  false,  true  },   // V-JEPA 1: loads, cannot run
    { JEPA_FAMILY_VJEPA2,   "vjepa2",   true,        true,  true,   true  },
    { JEPA_FAMILY_VJEPA2_1, "vjepa2_1", true,        true,  true,   true  },
    { JEPA_FAMILY_LEVJEPA,  "levjepa",  true,        true,  true,   false },
    { JEPA_FAMILY_HFVIT,    "hfvit",    true,        false, false,  false },
    { JEPA_FAMILY_LEWM,     "lewm",     true,        false, false,  true  },
    { JEPA_FAMILY_HJEPA,    "hjepa",    true,        false, false,  true  },
};

const jepa_family & jepa_family_of(jepa_family_id id) {
    for (const jepa_family & f : FAMILIES) {
        if (f.id == id) return f;
    }
    return FAMILIES[0];
}

jepa_family_id jepa_family_from_string(const std::string & s) {
    for (const jepa_family & f : FAMILIES) {
        if (f.id != JEPA_FAMILY_UNKNOWN && s == f.name) return f.id;
    }
    return JEPA_FAMILY_UNKNOWN;
}
