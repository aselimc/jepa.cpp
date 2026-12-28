// Host-side arithmetic of the V-JEPA 2-AC loop: latent normalisation, the pose update, the energy.

#include "core/model.h"
#include "jepa.h"

#include <cmath>
#include <cstring>

extern "C" void jepa_ac_normalize(const jepa_model * model, float * rows, int64_t n_rows, int64_t dim) {
    if (!rows || n_rows <= 0 || dim <= 0) return;
    const float eps = model && model->hp.pred.present() ? model->hp.pred.norm_reps_eps : 1e-5f;
    for (int64_t r = 0; r < n_rows; r++) {
        float * v = rows + r * dim;
        double mu = 0;
        for (int64_t i = 0; i < dim; i++) mu += v[i];
        mu /= (double) dim;
        double var = 0;
        for (int64_t i = 0; i < dim; i++) { const double d = v[i] - mu; var += d * d; }
        var /= (double) dim;
        const float inv = 1.0f / sqrtf((float) var + eps);
        for (int64_t i = 0; i < dim; i++) v[i] = (float) ((v[i] - (float) mu) * inv);
    }
}

// Meta's pose update, notebooks/utils/mpc_utils.py::compute_new_pose (:166-190):
//   xyz      += action[0:3]
//   rotation  = R(action[3:6]) @ R(pose[3:6]), both scipy Rotation.from_euler("xyz") (LOWERCASE =
//               EXTRINSIC, i.e. R = Rz(c) Ry(b) Rx(a)), then decomposed back to extrinsic xyz
//   gripper   = clip(pose[6] + action[6], 0, 1)
// The decomposition of R = Rz(c) Ry(b) Rx(a) is b = asin(-R20), a = atan2(R21, R22),
// c = atan2(R10, R00); at |R20| = 1 (gimbal lock) scipy pins the third angle to 0, which is the
// branch below. Verified against scipy on random poses in scripts/parity/dump_reference.py (max |d| is
// recorded in the vjepa2-ac-vitg manifest).
extern "C" void jepa_ac_next_state(const jepa_model * model, const float * state, const float * action,
                                   float * out) {
    const int dim = model ? jepa_ac_state_dim(model) : 7;
    if (!state || !action || !out || dim < 7) {
        if (out && state && dim > 0) memcpy(out, state, (size_t) dim * sizeof(float));
        return;
    }
    auto euler_to_mat = [](const float * e, double R[3][3]) {
        const double ca = cos(e[0]), sa = sin(e[0]);
        const double cb = cos(e[1]), sb = sin(e[1]);
        const double cc = cos(e[2]), sc = sin(e[2]);
        R[0][0] = cb * cc; R[0][1] = sa * sb * cc - ca * sc; R[0][2] = ca * sb * cc + sa * sc;
        R[1][0] = cb * sc; R[1][1] = sa * sb * sc + ca * cc; R[1][2] = ca * sb * sc - sa * cc;
        R[2][0] = -sb;     R[2][1] = sa * cb;                R[2][2] = ca * cb;
    };
    double Rp[3][3], Rd[3][3], R[3][3];
    euler_to_mat(state + 3, Rp);
    euler_to_mat(action + 3, Rd);
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            R[i][j] = Rd[i][0] * Rp[0][j] + Rd[i][1] * Rp[1][j] + Rd[i][2] * Rp[2][j];
        }
    }
    double s = -R[2][0];
    if (s > 1.0) s = 1.0;
    if (s < -1.0) s = -1.0;
    const double beta = asin(s);
    double alpha, gamma;
    if (fabs(s) < 1.0 - 1e-9) {
        alpha = atan2(R[2][1], R[2][2]);
        gamma = atan2(R[1][0], R[0][0]);
    } else {   // gimbal lock: only alpha -/+ gamma is determined; scipy reports gamma = 0
        alpha = atan2(-R[1][2], R[1][1]);
        gamma = 0.0;
    }
    for (int i = 0; i < 3; i++) out[i] = state[i] + action[i];
    out[3] = (float) alpha;
    out[4] = (float) beta;
    out[5] = (float) gamma;
    float grip = state[6] + action[6];
    if (grip < 0.0f) grip = 0.0f;
    if (grip > 1.0f) grip = 1.0f;
    out[6] = grip;
    for (int i = 7; i < dim; i++) out[i] = state[i];
}

extern "C" void jepa_ac_energy(const float * pred, const float * goal, int n_batch,
                               int64_t n_rows, int64_t dim, float * out) {
    if (!pred || !goal || !out || n_batch <= 0 || n_rows <= 0 || dim <= 0) return;
    const int64_t per = n_rows * dim;
    for (int b = 0; b < n_batch; b++) {
        const float * a = pred + (int64_t) b * per;
        double acc = 0;
        for (int64_t i = 0; i < per; i++) acc += std::fabs((double) a[i] - (double) goal[i]);
        out[b] = (float) (acc / (double) per);
    }
}
