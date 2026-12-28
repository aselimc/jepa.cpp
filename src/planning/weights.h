// The f32 host copy of an H-JEPA hierarchy's weights that the planner differentiates through.
#pragma once

#include "core/model.h"

#include <memory>
#include <string>
#include <vector>

namespace jepa_plan {

struct lin {
    int in = 0, out = 0;
    std::vector<float> w;    // [out][in]  (the backward pass walks rows of this)
    std::vector<float> wt;   // [in][out]  (the forward pass walks rows of this)
    std::vector<float> b;    // [out] or empty
    explicit operator bool() const { return in > 0; }
};

struct vecp {                // an optional f32 vector (norm weight / bias, position row)
    std::vector<float> v;
    explicit operator bool() const { return !v.empty(); }
};

struct block_w {            // one adaLN predictor block, as the T = 1 graph needs it
    lin adaln, v, out, up, down;
    vecp ln1_w, ln1_b, ln2_w, ln2_b;
};

struct seq_block_w {        // one pre-LN layer of the 'seq' action encoder
    lin qkv, out, up, down;
    vecp ln1_w, ln1_b, ln2_w, ln2_b;
};

struct level_w {
    jepa_hjepa_level hp;
    // predictor
    std::vector<float> pos0;                 // pos_embed row 0
    lin act0, act2;                          // act_embed (absent = identity)
    lin pact0, pact2;                        // adaln_bare: the predictor's own action embedder
    lin in_proj, cond_proj, out_proj, proj0, proj2;
    vecp norm_w, norm_b;
    std::vector<block_w> blocks;
    // state encoder of this level (levels >= 2): latent_mlp or identity
    vecp enc_in_w, enc_in_b, enc_out_w, enc_out_b;
    lin enc_fc1, enc_fc2;
    // action encoder of this level (levels >= 2)
    lin ae_step, ae_head0, ae_head2, ae_fc1, ae_fc2;
    std::vector<float> ae_pos;               // [max_chunk + 1][d]
    std::vector<seq_block_w> ae_blocks;
    vecp ae_headln_w, ae_headln_b, ae_out_w, ae_out_b;
    // prior over the level's actions: rows of latent actions recorded in training
    std::vector<float> queue;                // [n][action_dim]
};

struct plan_model {
    float ln_eps = 1e-5f, adaln_eps = 1e-6f;
    std::vector<level_w> levels;
};

std::shared_ptr<plan_model> build_plan_model(const jepa_model * m);

}  // namespace jepa_plan
