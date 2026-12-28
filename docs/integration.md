# Integration

How to use jepa.cpp from another project. The interface is one C header; the
[stability promise](releases.md#c-api-stability) is that it only grows.

| you have | use |
|---|---|
| a C or C++ project that installs its dependencies | [`find_package(jepa)`](#find_package) |
| a CMake project that vendors them | [`FetchContent` or a submodule](#fetchcontent-or-a-submodule) |
| Python | `pip install cpp_jepa` ([bindings](getting-started.md#python-bindings)) |
| another language | bind [`include/jepa.h`](api.md) against [the shared library](#a-shared-library-for-ffi) |
| a ROS 2 workspace | [the `jepa_ros` nodes](ros2.md) |
| several clients, or no wish to link anything | [`jepa-server`](serving.md) over HTTP |

## find_package

```bash
cmake --preset library -DCMAKE_INSTALL_PREFIX=/opt/jepa
cmake --build --preset library
cmake --install build-library
```

This installs `libjepa.a`, `jepa.h`, the ggml libraries it links and a CMake package. In the consumer,
configured with `-DCMAKE_PREFIX_PATH=/opt/jepa`:

```cmake
find_package(jepa 0.5 REQUIRED)
target_link_libraries(app PRIVATE jepa::jepa)
```

The library is C++ behind a C interface, so a pure C executable needs
`set_target_properties(app PROPERTIES LINKER_LANGUAGE CXX)`.

The preset builds with `-march=native`. Add `-DJEPA_NATIVE=OFF` for a library that will run on other CPUs,
and `-DBUILD_SHARED_LIBS=OFF` to get ggml as static archives.

## FetchContent or a submodule

```cmake
include(FetchContent)
FetchContent_Declare(jepa
  GIT_REPOSITORY https://github.com/aselimc/jepa.cpp
  GIT_TAG        v0.6.0          # pin a tag or a commit
  GIT_SUBMODULES_RECURSE ON)
FetchContent_MakeAvailable(jepa)
target_link_libraries(app PRIVATE jepa)
```

`add_subdirectory(third_party/jepa.cpp)` on a recursive clone does the same. From v0.6.0 the tools, tests
and install rules are off by default when jepa.cpp is not the top-level project, and the target is also
available as `jepa::jepa`. With v0.5.0 or older, set `JEPA_BUILD_TOOLS` and `JEPA_BUILD_TESTS` to `OFF`.

If the parent project already builds its own ggml, note that jepa.cpp is developed and measured against
the commit of its submodule. Other versions may not compile, and none of the published parity or timing
numbers apply to them.

## A shared library for FFI

`-DJEPA_SHARED=ON` builds `libjepa.so` instead of `libjepa.a`. It exports the functions of `jepa.h` and
none of its internals, and links the ggml libraries that are installed next to it:

```bash
cmake --preset library -DJEPA_SHARED=ON -DCMAKE_INSTALL_PREFIX=/opt/jepa
cmake --build --preset library
cmake --install build-library
```

`find_package(jepa)` works the same way with it, and a C executable needs no `LINKER_LANGUAGE`.

The Python package builds a single self-contained library with ggml inside it, which any FFI can load too:

```bash
pip install cpp_jepa
python -c "import jepa_cpp._api as a; print(a.lib._name)"
```

## Using the library well

- **Threads.** A `jepa_model` is immutable and can be shared; a `jepa_context` belongs to one thread.
  [Architecture → Robustness](architecture.md#robustness) has the full contract.
- **Errors.** Functions return a status or `NULL` and log the reason. Nothing throws across the C interface.
- **Memory.** Every `jepa_output.data` belongs to the caller; release it with `jepa_free`.
- **Untrusted input.** The loader is written to refuse malformed GGUFs. Report one that crashes it as described in
  [SECURITY.md](https://github.com/aselimc/jepa.cpp/blob/main/SECURITY.md).
- **Reproducibility.** Record `jepa_version()`, the file's sha256 and dtype, and the backend. f32 is the
  reference tier, and [Accuracy](accuracy.md) states what the others cost.

## Citing

[CITATION.cff](https://github.com/aselimc/jepa.cpp/blob/main/CITATION.cff) describes the software. Cite the paper of
the model you ran as well: [Models and papers](papers.md).
