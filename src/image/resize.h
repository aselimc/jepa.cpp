#pragma once

#include <cstdint>

// Antialiased uint8 resize, bit-compatible with torchvision's. Every extent has to be positive.
// Throws std::bad_alloc rather than leave `dst` half written.
void jepa_resize_antialias(const uint8_t * src, int h, int w, int c, uint8_t * dst, int out_h, int out_w, int resample);
