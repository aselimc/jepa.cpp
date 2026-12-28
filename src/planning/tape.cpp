#include "planning/tape.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

namespace jepa_plan {

// y[r] += x[r][i] * wt[i][:] for every row: the weight row is reused across the batch while hot.
// This file is compiled with floating-point contraction off (CMakeLists.txt): with it on, the
// compiler fuses the multiply-add in the vectorised body of this loop and not in its scalar
// remainder, so which elements got an FMA depended on where malloc had put the buffer, and the
// same call returned different last bits from one run to the next.
static void gemm_acc(const float * x, int n, int in, const float * wt, int out, float * y) {
    for (int i = 0; i < in; i++) {
        const float * GGML_RESTRICT wr = wt + (size_t) i * out;
        for (int r = 0; r < n; r++) {
            const float a = x[(size_t) r * in + i];
            float * GGML_RESTRICT yr = y + (size_t) r * out;
            for (int o = 0; o < out; o++) yr[o] += a * wr[o];
        }
    }
}

int op_input(tape & t, int n, int d, const float * rows) {
    const int y = t.add(n, d);
    memcpy(t.v(y), rows, (size_t) n * d * sizeof(float));
    return y;
}

int op_linear(tape & t, int x, const lin & L) {
    const int n = t.n(x);
    GGML_ASSERT(t.d(x) == L.in);
    const int y = t.add(n, L.out);
    float * yv = t.v(y);
    if (!L.b.empty()) {
        for (int r = 0; r < n; r++) memcpy(yv + (size_t) r * L.out, L.b.data(), (size_t) L.out * sizeof(float));
    }
    gemm_acc(t.v(x), n, L.in, L.wt.data(), L.out, yv);
    if (t.want_grad) {
        const lin * Lp = &L;
        t.nodes[(size_t) y].back = [x, Lp](tape & tp, int self) {
            gemm_acc(tp.g(self), tp.n(self), Lp->out, Lp->w.data(), Lp->in, tp.g(x));
        };
    }
    return y;
}

int op_layer_norm(tape & t, int x, const vecp * w, const vecp * b, float eps) {
    const int n = t.n(x), d = t.d(x);
    const int y = t.add(n, d);
    auto xhat = std::make_shared<std::vector<float>>((size_t) n * d);
    auto inv = std::make_shared<std::vector<float>>((size_t) n);
    const float * xv = t.v(x);
    float * yv = t.v(y);
    const float * wv = w && *w ? w->v.data() : nullptr;
    const float * bv = b && *b ? b->v.data() : nullptr;
    for (int r = 0; r < n; r++) {
        const float * xr = xv + (size_t) r * d;
        double mean = 0;
        for (int i = 0; i < d; i++) mean += xr[i];
        mean /= d;
        double var = 0;
        for (int i = 0; i < d; i++) { const double c = xr[i] - mean; var += c * c; }
        var /= d;
        const float is = (float) (1.0 / std::sqrt(var + (double) eps));
        (*inv)[(size_t) r] = is;
        float * hr = xhat->data() + (size_t) r * d;
        float * yr = yv + (size_t) r * d;
        for (int i = 0; i < d; i++) {
            hr[i] = (float) (xr[i] - mean) * is;
            yr[i] = hr[i] * (wv ? wv[i] : 1.0f) + (bv ? bv[i] : 0.0f);
        }
    }
    if (t.want_grad) {
        t.nodes[(size_t) y].back = [x, xhat, inv, wv](tape & tp, int self) {
            const int n = tp.n(self), d = tp.d(self);
            const float * gy = tp.g(self);
            float * gx = tp.g(x);
            std::vector<float> gh((size_t) d);
            for (int r = 0; r < n; r++) {
                const float * hr = xhat->data() + (size_t) r * d;
                double m1 = 0, m2 = 0;
                for (int i = 0; i < d; i++) {
                    gh[(size_t) i] = gy[(size_t) r * d + i] * (wv ? wv[i] : 1.0f);
                    m1 += gh[(size_t) i];
                    m2 += (double) gh[(size_t) i] * hr[i];
                }
                m1 /= d; m2 /= d;
                const float is = (*inv)[(size_t) r];
                for (int i = 0; i < d; i++) {
                    gx[(size_t) r * d + i] += (float) ((gh[(size_t) i] - m1 - hr[i] * m2) * is);
                }
            }
        };
    }
    return y;
}

int op_act(tape & t, int x, jepa_act_id act) {
    const int n = t.n(x), d = t.d(x);
    const int y = t.add(n, d);
    const float * xv = t.v(x);
    float * yv = t.v(y);
    const size_t N = (size_t) n * d;
    switch (act) {
        case JEPA_ACT_SILU: for (size_t i = 0; i < N; i++) yv[i] = xv[i] / (1.0f + std::exp(-xv[i])); break;
        case JEPA_ACT_RELU: for (size_t i = 0; i < N; i++) yv[i] = xv[i] > 0 ? xv[i] : 0.0f; break;
        default:            for (size_t i = 0; i < N; i++) yv[i] = 0.5f * xv[i] * (1.0f + std::erf(xv[i] * 0.70710678118654752f)); break;
    }
    if (t.want_grad) {
        t.nodes[(size_t) y].back = [x, act](tape & tp, int self) {
            const size_t N = (size_t) tp.n(self) * tp.d(self);
            const float * xv = tp.v(x);
            const float * gy = tp.g(self);
            float * gx = tp.g(x);
            for (size_t i = 0; i < N; i++) {
                float dv;
                const float v = xv[i];
                if (act == JEPA_ACT_SILU) {
                    const float s = 1.0f / (1.0f + std::exp(-v));
                    dv = s * (1.0f + v * (1.0f - s));
                } else if (act == JEPA_ACT_RELU) {
                    dv = v > 0 ? 1.0f : 0.0f;
                } else {   // d/dx [x Phi(x)] = Phi(x) + x phi(x)
                    dv = 0.5f * (1.0f + std::erf(v * 0.70710678118654752f)) + v * 0.39894228040143268f * std::exp(-0.5f * v * v);
                }
                gx[i] += gy[i] * dv;
            }
        };
    }
    return y;
}

int op_add(tape & t, int a, int b) {
    const int n = t.n(a), d = t.d(a);
    const int y = t.add(n, d);
    const float * av = t.v(a), * bv = t.v(b);
    float * yv = t.v(y);
    for (size_t i = 0; i < (size_t) n * d; i++) yv[i] = av[i] + bv[i];
    if (t.want_grad) {
        t.nodes[(size_t) y].back = [a, b](tape & tp, int self) {
            const size_t N = (size_t) tp.n(self) * tp.d(self);
            const float * gy = tp.g(self);
            float * ga = tp.g(a);
            for (size_t i = 0; i < N; i++) ga[i] += gy[i];
            float * gb = tp.g(b);
            gy = tp.g(self);
            for (size_t i = 0; i < N; i++) gb[i] += gy[i];
        };
    }
    return y;
}

int op_add_row(tape & t, int x, const float * row) {
    const int n = t.n(x), d = t.d(x);
    const int y = t.add(n, d);
    const float * xv = t.v(x);
    float * yv = t.v(y);
    for (int r = 0; r < n; r++) for (int i = 0; i < d; i++) yv[(size_t) r * d + i] = xv[(size_t) r * d + i] + row[i];
    if (t.want_grad) {
        t.nodes[(size_t) y].back = [x](tape & tp, int self) {
            const size_t N = (size_t) tp.n(self) * tp.d(self);
            const float * gy = tp.g(self);
            float * gx = tp.g(x);
            for (size_t i = 0; i < N; i++) gx[i] += gy[i];
        };
    }
    return y;
}

int op_film(tape & t, int h, int mod, int sc_off, int sh_off) {
    const int n = t.n(h), d = t.d(h), md = t.d(mod);
    const int y = t.add(n, d);
    const float * hv = t.v(h), * mv = t.v(mod);
    float * yv = t.v(y);
    for (int r = 0; r < n; r++) {
        const float * sc = mv + (size_t) r * md + sc_off, * sh = mv + (size_t) r * md + sh_off;
        for (int i = 0; i < d; i++) yv[(size_t) r * d + i] = hv[(size_t) r * d + i] * (1.0f + sc[i]) + sh[i];
    }
    if (t.want_grad) {
        t.nodes[(size_t) y].back = [h, mod, sc_off, sh_off](tape & tp, int self) {
            const int n = tp.n(self), d = tp.d(self), md = tp.d(mod);
            const float * gy = tp.g(self);
            const float * hv = tp.v(h), * mv = tp.v(mod);
            float * gh = tp.g(h);
            float * gm = tp.g(mod);
            for (int r = 0; r < n; r++) {
                for (int i = 0; i < d; i++) {
                    const float gyi = gy[(size_t) r * d + i];
                    gh[(size_t) r * d + i] += gyi * (1.0f + mv[(size_t) r * md + sc_off + i]);
                    gm[(size_t) r * md + sc_off + i] += gyi * hv[(size_t) r * d + i];
                    gm[(size_t) r * md + sh_off + i] += gyi;
                }
            }
        };
    }
    return y;
}

int op_gated_add(tape & t, int x, int a, int mod, int gate_off) {
    const int n = t.n(x), d = t.d(x), md = t.d(mod);
    const int y = t.add(n, d);
    const float * xv = t.v(x), * av = t.v(a), * mv = t.v(mod);
    float * yv = t.v(y);
    for (int r = 0; r < n; r++) {
        for (int i = 0; i < d; i++) {
            yv[(size_t) r * d + i] = xv[(size_t) r * d + i] + av[(size_t) r * d + i] * mv[(size_t) r * md + gate_off + i];
        }
    }
    if (t.want_grad) {
        t.nodes[(size_t) y].back = [x, a, mod, gate_off](tape & tp, int self) {
            const int n = tp.n(self), d = tp.d(self), md = tp.d(mod);
            const float * gy = tp.g(self);
            const float * av = tp.v(a), * mv = tp.v(mod);
            float * gx = tp.g(x);
            float * ga = tp.g(a);
            float * gm = tp.g(mod);
            for (int r = 0; r < n; r++) {
                for (int i = 0; i < d; i++) {
                    const float gyi = gy[(size_t) r * d + i];
                    gx[(size_t) r * d + i] += gyi;
                    ga[(size_t) r * d + i] += gyi * mv[(size_t) r * md + gate_off + i];
                    gm[(size_t) r * md + gate_off + i] += gyi * av[(size_t) r * d + i];
                }
            }
        };
    }
    return y;
}

int op_concat_cols(tape & t, const std::vector<int> & xs) {
    const int n = t.n(xs[0]);
    int d = 0;
    for (int x : xs) d += t.d(x);
    const int y = t.add(n, d);
    float * yv = t.v(y);
    int off = 0;
    for (int x : xs) {
        const int dx = t.d(x);
        const float * xv = t.v(x);
        for (int r = 0; r < n; r++) memcpy(yv + (size_t) r * d + off, xv + (size_t) r * dx, (size_t) dx * sizeof(float));
        off += dx;
    }
    if (t.want_grad) {
        t.nodes[(size_t) y].back = [xs](tape & tp, int self) {
            const int n = tp.n(self), d = tp.d(self);
            int off = 0;
            for (int x : xs) {
                const int dx = tp.d(x);
                float * gx = tp.g(x);
                const float * gy = tp.g(self);
                for (int r = 0; r < n; r++) for (int i = 0; i < dx; i++) gx[(size_t) r * dx + i] += gy[(size_t) r * d + off + i];
                off += dx;
            }
        };
    }
    return y;
}

int op_tokens(tape & t, const std::vector<int> & steps, const float * pos /* [L+1][d] */) {
    const int L = (int) steps.size(), n = t.n(steps[0]), d = t.d(steps[0]);
    const int y = t.add(n * (L + 1), d);
    float * yv = t.v(y);
    for (int r = 0; r < n; r++) {
        memcpy(yv + (size_t) r * (L + 1) * d, pos, (size_t) d * sizeof(float));
        for (int l = 0; l < L; l++) {
            const float * xv = t.v(steps[(size_t) l]) + (size_t) r * d;
            float * row = yv + ((size_t) r * (L + 1) + 1 + l) * d;
            for (int i = 0; i < d; i++) row[i] = xv[i] + pos[(size_t) (l + 1) * d + i];
        }
    }
    if (t.want_grad) {
        t.nodes[(size_t) y].back = [steps](tape & tp, int self) {
            const int L = (int) steps.size(), d = tp.d(self), n = tp.n(self) / (L + 1);
            for (int l = 0; l < L; l++) {
                float * gx = tp.g(steps[(size_t) l]);
                const float * gy = tp.g(self);
                for (int r = 0; r < n; r++) {
                    for (int i = 0; i < d; i++) gx[(size_t) r * d + i] += gy[((size_t) r * (L + 1) + 1 + l) * d + i];
                }
            }
        };
    }
    return y;
}

int op_first_of_group(tape & t, int x, int group) {
    const int n = t.n(x) / group, d = t.d(x);
    const int y = t.add(n, d);
    for (int r = 0; r < n; r++) memcpy(t.v(y) + (size_t) r * d, t.v(x) + (size_t) r * group * d, (size_t) d * sizeof(float));
    if (t.want_grad) {
        t.nodes[(size_t) y].back = [x, group](tape & tp, int self) {
            const int n = tp.n(self), d = tp.d(self);
            float * gx = tp.g(x);
            const float * gy = tp.g(self);
            for (int r = 0; r < n; r++) for (int i = 0; i < d; i++) gx[(size_t) r * group * d + i] += gy[(size_t) r * d + i];
        };
    }
    return y;
}

int op_mha(tape & t, int qkv, int group, int n_head) {
    const int rows = t.n(qkv), d = t.d(qkv) / 3, hd = d / n_head, G = group;
    const int y = t.add(rows, d);
    auto probs = std::make_shared<std::vector<float>>((size_t) rows * n_head * G);   // [row][head][key]
    const float scale = 1.0f / std::sqrt((float) hd);
    const float * x = t.v(qkv);
    float * yv = t.v(y);
    for (int g0 = 0; g0 < rows; g0 += G) {
        for (int h = 0; h < n_head; h++) {
            for (int i = 0; i < G; i++) {
                const float * q = x + (size_t) (g0 + i) * 3 * d + h * hd;
                float * p = probs->data() + ((size_t) (g0 + i) * n_head + h) * G;
                float mx = -INFINITY;
                for (int j = 0; j < G; j++) {
                    const float * k = x + (size_t) (g0 + j) * 3 * d + d + h * hd;
                    float s = 0;
                    for (int c = 0; c < hd; c++) s += q[c] * k[c];
                    p[j] = s * scale;
                    mx = std::max(mx, p[j]);
                }
                float sum = 0;
                for (int j = 0; j < G; j++) { p[j] = std::exp(p[j] - mx); sum += p[j]; }
                float * o = yv + (size_t) (g0 + i) * d + h * hd;
                for (int j = 0; j < G; j++) {
                    p[j] /= sum;
                    const float * v = x + (size_t) (g0 + j) * 3 * d + 2 * d + h * hd;
                    for (int c = 0; c < hd; c++) o[c] += p[j] * v[c];
                }
            }
        }
    }
    if (t.want_grad) {
        t.nodes[(size_t) y].back = [qkv, G, n_head, probs, scale](tape & tp, int self) {
            const int rows = tp.n(self), d = tp.d(self), hd = d / n_head;
            const float * x = tp.v(qkv);
            const float * go = tp.g(self);
            float * gx = tp.g(qkv);
            std::vector<float> gp((size_t) G);
            for (int g0 = 0; g0 < rows; g0 += G) {
                for (int h = 0; h < n_head; h++) {
                    for (int i = 0; i < G; i++) {
                        const float * p = probs->data() + ((size_t) (g0 + i) * n_head + h) * G;
                        const float * goi = go + (size_t) (g0 + i) * d + h * hd;
                        float dotp = 0;
                        for (int j = 0; j < G; j++) {
                            const float * v = x + (size_t) (g0 + j) * 3 * d + 2 * d + h * hd;
                            float * gv = gx + (size_t) (g0 + j) * 3 * d + 2 * d + h * hd;
                            float s = 0;
                            for (int c = 0; c < hd; c++) { s += goi[c] * v[c]; gv[c] += p[j] * goi[c]; }
                            gp[(size_t) j] = s;
                            dotp += s * p[j];
                        }
                        const float * q = x + (size_t) (g0 + i) * 3 * d + h * hd;
                        float * gq = gx + (size_t) (g0 + i) * 3 * d + h * hd;
                        for (int j = 0; j < G; j++) {
                            const float gs = p[j] * (gp[(size_t) j] - dotp) * scale;   // d cost / d score
                            const float * k = x + (size_t) (g0 + j) * 3 * d + d + h * hd;
                            float * gk = gx + (size_t) (g0 + j) * 3 * d + d + h * hd;
                            for (int c = 0; c < hd; c++) { gq[c] += gs * k[c]; gk[c] += gs * q[c]; }
                        }
                    }
                }
            }
        };
    }
    return y;
}

}  // namespace jepa_plan
