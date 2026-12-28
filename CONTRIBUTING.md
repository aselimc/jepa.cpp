# Contributing

Bug reports, new checkpoints, new families and measurements on other hardware are all welcome.

## Build and test

```bash
git clone --recursive https://github.com/aselimc/jepa.cpp && cd jepa.cpp
cmake --preset release && cmake --build --preset release && ctest --preset release
```

Without weights this runs five suites: `ops`, `attn`, `errors`, `alloc-failure` and `threads`. The parity suites
register once `scripts/download_models.sh` and `scripts/download_fixtures.sh` have run and CMake has
been configured again. `cmake --preset asan` is the sanitizer build CI uses.

Before opening a pull request that touches

| you changed | run |
|---|---|
| `include/jepa.h` | `python scripts/docs/gen_api_md.py`, and bind the entry point in `python/src/jepa_cpp/_api.py` (`python python/tests/test_api_coverage.py` fails otherwise) |
| the graph, the loader or a converter | the parity suites of the affected family, and `scripts/parity/synthetic_parity.py` for V-JEPA 2.1 |
| `tests/results/*.json` | the generators in `scripts/docs/` (`--check` is what CI runs) |
| `docs/` | `mkdocs build --strict` |
| a shell script | `shellcheck -S warning scripts/*.sh scripts/*/*.sh` |

## Rules the project holds itself to

- **The C API and the GGUF schema are append-only** within a minor version; [docs/releases.md](docs/releases.md)
  says what is promised. A new function goes into its section of `include/jepa.h`, marked `JEPA_API`.
- **A loader accepts nothing it cannot run.** A file that passes `jepa_model_load` must not be able to
  trip an assertion later. Every new metadata key gets a check in `src/loader/` and a forged
  bad file in `tests/test-errors.cpp`.
- **Numbers come from artifacts.** A figure in the docs is generated from a file under `tests/results/`,
  or it states the command and the machine that produced it.
- **Say what was verified.** "Matches PyTorch" means a parity run against the released checkpoint. A
  graph checked only on random weights is described that way.

## Adding a checkpoint or a family

A new checkpoint of a known family is a converter run and needs no C++. For a new family:

1. `scripts/jepa_convert/<family>.py`: map every source tensor, or skip it explicitly. An unmapped
   tensor is an error. Record the licence and the source URL.
2. Metadata keys: document them in [docs/gguf-schema.md](docs/gguf-schema.md) and check them in the loader:
   a row in the tables of `src/loader/read-hparams.cpp`, the tensor shapes in `src/loader/validate.cpp`.
3. The engine: a row in `src/core/family.cpp`, and a graph under `src/models/` that reuses `jepa_build_block`
   where the architecture allows.
4. `scripts/parity/dump_reference.py`: a golden dump from the authors' own code.
5. A row in the family matrix, the licence table and [docs/papers.md](docs/papers.md).

[docs/papers.md](docs/papers.md) lists candidates, with what each would need.

## Weights and licences

Never commit weights, datasets or tokens. A checkpoint's licence follows the converted file, and a
checkpoint without a stated licence is not redistributed.
