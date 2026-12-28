// Reverse-mode differentiation over row batches: a node is [n rows][d] f32, a row is one sample
// (or one token).
#pragma once

#include "core/hparams.h"
#include "planning/weights.h"

#include <deque>
#include <functional>
#include <vector>

namespace jepa_plan {

struct tape {
    struct node {
        int n = 0, d = 0;
        std::vector<float> v, g;              // g is allocated when a gradient first arrives
        std::function<void(tape &, int)> back; // pushes this node's g into its inputs
    };
    std::deque<node> nodes;
    bool want_grad = true;

    int add(int n, int d) {
        nodes.emplace_back();
        node & x = nodes.back();
        x.n = n; x.d = d;
        x.v.assign((size_t) n * d, 0.0f);
        return (int) nodes.size() - 1;
    }
    float * v(int id) { return nodes[(size_t) id].v.data(); }
    float * g(int id) {
        node & x = nodes[(size_t) id];
        if (x.g.empty()) x.g.assign((size_t) x.n * x.d, 0.0f);
        return x.g.data();
    }
    bool has_g(int id) const { return !nodes[(size_t) id].g.empty(); }
    int n(int id) const { return nodes[(size_t) id].n; }
    int d(int id) const { return nodes[(size_t) id].d; }

    // Nodes are created in topological order, so one reverse sweep is the whole backward pass.
    // A node's gradient is dropped once it has been pushed on, except for the leaves the caller reads.
    void backward() {
        for (int i = (int) nodes.size() - 1; i >= 0; i--) {
            node & x = nodes[(size_t) i];
            if (x.g.empty() || !x.back) continue;
            x.back(*this, i);
            std::vector<float>().swap(x.g);
        }
    }
};

// The operations. Each appends one node and returns its id; weights are held by pointer and have to
// outlive the tape.
int op_input(tape & t, int n, int d, const float * rows);
int op_linear(tape & t, int x, const lin & L);
// y = (x - mean) / sqrt(var + eps) * w + b, over each row; w / b optional
int op_layer_norm(tape & t, int x, const vecp * w, const vecp * b, float eps);
int op_act(tape & t, int x, jepa_act_id act);
int op_add(tape & t, int a, int b);
// y = x + row (the same constant row for every sample: a position embedding)
int op_add_row(tape & t, int x, const float * row);
// The adaLN modulation: y = h * (1 + mod[:, sc]) + mod[:, sh], with sc / sh two D-wide column
// blocks of `mod` (D = width of h).
int op_film(tape & t, int h, int mod, int sc_off, int sh_off);
// y = x + a * mod[:, gate]   (the gated residual of an adaLN block)
int op_gated_add(tape & t, int x, int a, int mod, int gate_off);
// Columns side by side: [n][sum d_i]
int op_concat_cols(tape & t, const std::vector<int> & xs);
// Token sequences for the 'seq' action encoder: sample r becomes the rows r*(L+1) .. of the
// result, a constant CLS row followed by its L step rows (each plus its position row).
int op_tokens(tape & t, const std::vector<int> & steps, const float * pos /* [L+1][d] */);
// Row 0 of every group of `group` rows
int op_first_of_group(tape & t, int x, int group);
// Multi-head self-attention inside each group of `group` token rows. qkv: [rows][3 d] = [q | k | v].
int op_mha(tape & t, int qkv, int group, int n_head);

}  // namespace jepa_plan
