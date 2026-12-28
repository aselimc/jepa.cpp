#include "core/hparams.h"
#include "core/log.h"
#include "ggml.h"

jepa_family_id jepa_family_from_string(const std::string & s) {
    if (s == "ijepa")    return JEPA_FAMILY_IJEPA;
    if (s == "vjepa")    return JEPA_FAMILY_VJEPA;
    if (s == "vjepa2")   return JEPA_FAMILY_VJEPA2;
    if (s == "vjepa2_1") return JEPA_FAMILY_VJEPA2_1;
    if (s == "levjepa")  return JEPA_FAMILY_LEVJEPA;
    if (s == "hfvit")    return JEPA_FAMILY_HFVIT;
    if (s == "lewm")     return JEPA_FAMILY_LEWM;
    if (s == "hjepa")    return JEPA_FAMILY_HJEPA;
    return JEPA_FAMILY_UNKNOWN;
}

// An unknown activation used to abort(). It is metadata from an untrusted file, so it is now a
// load failure like any other: *ok is cleared and the caller returns nullptr with the message below.
jepa_act_id jepa_act_from_string(const std::string & s, bool * ok) {
    if (s == "gelu_erf" || s == "gelu")  return JEPA_ACT_GELU_ERF;
    if (s == "gelu_tanh" || s == "gelu_new" || s == "gelu_pytorch_tanh") return JEPA_ACT_GELU_TANH;
    if (s == "silu" || s == "swish")     return JEPA_ACT_SILU;
    if (s == "relu")                     return JEPA_ACT_RELU;
    jepa_log("jepa: unknown activation '%s' (expected gelu_erf | gelu_tanh | silu | relu)\n", s.c_str());
    if (ok) *ok = false;
    return JEPA_ACT_GELU_ERF;
}

const char * jepa_act_name(jepa_act_id a) {
    switch (a) {
        case JEPA_ACT_GELU_ERF:  return "gelu_erf";
        case JEPA_ACT_GELU_TANH: return "gelu_tanh";
        case JEPA_ACT_SILU:      return "silu";
        case JEPA_ACT_RELU:      return "relu";
    }
    return "?";
}

jepa_pos_id jepa_pos_from_string(const std::string & s) {
    if (s == "sincos2d") return JEPA_POS_SINCOS2D;
    if (s == "sincos3d") return JEPA_POS_SINCOS3D;
    if (s == "learned")  return JEPA_POS_LEARNED;
    if (s == "rope3d")   return JEPA_POS_ROPE3D;
    return JEPA_POS_NONE;
}

// general.file_type carries a **GGML_FTYPE_*** value (enum ggml_ftype in ggml/include/ggml.h), the
// same value tools/jepa-quantize.cpp writes from its TYPE_SPECS table -- NOT the llama.cpp
// LLAMA_FTYPE_* numbering (whose 12 is Q3_K_M while GGML_FTYPE_MOSTLY_Q4_K is 12).  Every type the
// quantizer can produce is listed first; the rest of the enum follows so a foreign file still names
// itself correctly.
const char * jepa_file_type_name(uint32_t ftype) {
    switch ((int32_t) ftype) {
        case GGML_FTYPE_ALL_F32:              return "f32";     // 0   jepa-quantize f32
        case GGML_FTYPE_MOSTLY_F16:           return "f16";     // 1   jepa-quantize f16
        case GGML_FTYPE_MOSTLY_Q4_0:          return "q4_0";    // 2   jepa-quantize q4_0
        case GGML_FTYPE_MOSTLY_Q4_1:          return "q4_1";    // 3   jepa-quantize q4_1
        case GGML_FTYPE_MOSTLY_Q4_1_SOME_F16: return "q4_1_some_f16";  // 4
        case GGML_FTYPE_MOSTLY_Q8_0:          return "q8_0";    // 7   jepa-quantize q8_0
        case GGML_FTYPE_MOSTLY_Q5_0:          return "q5_0";    // 8   jepa-quantize q5_0
        case GGML_FTYPE_MOSTLY_Q5_1:          return "q5_1";    // 9   jepa-quantize q5_1
        case GGML_FTYPE_MOSTLY_Q2_K:          return "q2_k";    // 10
        case GGML_FTYPE_MOSTLY_Q3_K:          return "q3_k";    // 11
        case GGML_FTYPE_MOSTLY_Q4_K:          return "q4_k";    // 12  jepa-quantize q4_k
        case GGML_FTYPE_MOSTLY_Q5_K:          return "q5_k";    // 13  jepa-quantize q5_k
        case GGML_FTYPE_MOSTLY_Q6_K:          return "q6_k";    // 14  jepa-quantize q6_k
        case GGML_FTYPE_MOSTLY_IQ2_XXS:       return "iq2_xxs"; // 15
        case GGML_FTYPE_MOSTLY_IQ2_XS:        return "iq2_xs";  // 16
        case GGML_FTYPE_MOSTLY_IQ3_XXS:       return "iq3_xxs"; // 17
        case GGML_FTYPE_MOSTLY_IQ1_S:         return "iq1_s";   // 18
        case GGML_FTYPE_MOSTLY_IQ4_NL:        return "iq4_nl";  // 19
        case GGML_FTYPE_MOSTLY_IQ3_S:         return "iq3_s";   // 20
        case GGML_FTYPE_MOSTLY_IQ2_S:         return "iq2_s";   // 21
        case GGML_FTYPE_MOSTLY_IQ4_XS:        return "iq4_xs";  // 22
        case GGML_FTYPE_MOSTLY_IQ1_M:         return "iq1_m";   // 23
        case GGML_FTYPE_MOSTLY_BF16:          return "bf16";    // 24
        case GGML_FTYPE_MOSTLY_MXFP4:         return "mxfp4";   // 25
        case GGML_FTYPE_MOSTLY_NVFP4:         return "nvfp4";   // 26
        case GGML_FTYPE_MOSTLY_Q1_0:          return "q1_0";    // 27
        case GGML_FTYPE_MOSTLY_Q2_0:          return "q2_0";    // 28
        default: return "unknown";
    }
}
