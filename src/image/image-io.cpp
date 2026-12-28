// Image files, decoded by stb_image. Its functions are static here: a program that links libjepa.a may
// have an stb_image of its own.
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#define STBI_NO_LINEAR
#include "stb_image.h"

#include "core/log.h"
#include "jepa.h"

uint8_t * jepa_load_image_rgb(const char * path, int * h, int * w) {
    if (!path || !h || !w) {
        jepa_log("jepa: jepa_load_image_rgb: a path and somewhere to put the height and width are required\n");
        return nullptr;
    }
    int x = 0, y = 0, n = 0;
    uint8_t * data = stbi_load(path, &x, &y, &n, 3);
    if (!data) {
        jepa_log("jepa: cannot decode image %s: %s\n", path, stbi_failure_reason());
        return nullptr;
    }
    // stbi uses malloc, so the caller can jepa_free() it
    *h = y; *w = x;
    return data;
}
