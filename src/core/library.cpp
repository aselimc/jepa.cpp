// What belongs to the library as a whole: its version, and the free() of what it hands out.

#include "jepa.h"

#include <cstdio>
#include <cstdlib>
#include <thread>

// The build defines this from the CMake project version (CMakeLists.txt); the fallback is for
// a build that does not come through CMake.
#ifndef JEPA_VERSION
#define JEPA_VERSION "0.0.0-dev"
#endif

const char * jepa_version(void) { return JEPA_VERSION; }
void jepa_print_system_info(void) {
    fprintf(stderr, "jepa.cpp %s | ggml | threads available: %d\n", JEPA_VERSION, (int) std::thread::hardware_concurrency());
}

void jepa_free(void * p) { free(p); }
