#include "models/encoder.h"

#include <cstring>

int64_t jepa_patchify(const float * cthw, int C, int T, int H, int W, int patch, int tubelet,
                      std::vector<float> & rows, int * gt, int * gh, int * gw) {
    const int GT = T / tubelet, GH = H / patch, GW = W / patch;
    const int64_t N = (int64_t) GT * GH * GW;
    const int64_t K = (int64_t) C * tubelet * patch * patch;
    rows.resize((size_t) N * K);
    for (int t = 0; t < GT; t++) {
        for (int h = 0; h < GH; h++) {
            for (int w = 0; w < GW; w++) {
                float * row = rows.data() + ((int64_t) t * GH * GW + (int64_t) h * GW + w) * K;
                int64_t o = 0;
                for (int c = 0; c < C; c++) {
                    for (int tt = 0; tt < tubelet; tt++) {
                        const int64_t plane = ((int64_t) c * T + (int64_t) t * tubelet + tt) * H * W;
                        for (int py = 0; py < patch; py++) {
                            const float * src = cthw + plane + (int64_t) (h * patch + py) * W + (int64_t) w * patch;
                            memcpy(row + o, src, patch * sizeof(float));
                            o += patch;
                        }
                    }
                }
            }
        }
    }
    if (gt) *gt = GT;
    if (gh) *gh = GH;
    if (gw) *gw = GW;
    return N;
}
