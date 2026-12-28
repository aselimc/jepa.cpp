# Changelog

Notable changes to jepa.cpp, newest first. The format is
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the version numbers follow
[semantic versioning](https://semver.org/spec/v2.0.0.html) as narrowed by
[docs/releases.md](docs/releases.md), which also states what the C API and the GGUF schema promise
across releases.

## [Unreleased]

### Added

- **ROS 2 packages** under `ros2/`, optional: `jepa_ros` publishes image features and offers the H-JEPA planner as a service that
  returns proposed actions, `jepa_msgs` holds the interfaces ([docs/ros2.md](docs/ros2.md)). `jepa_demo` solves simulated tasks with the planner (a robot arm
  and a walking robot in MuJoCo), with scripts that repeat the measurement and record videos.
- `-DJEPA_SHARED=ON` builds a shared libjepa that exports the functions of `jepa.h`, marked `JEPA_API`, and none of its internals.

### Changed

- The Linux and macOS wheels are published independently, and the `wheels` workflow can publish an existing tag by hand.
- `src/` has one directory per layer (`core`, `loader`, `graph`, `image`, `models`, `planning`) instead of ten files around one
  internal header; [docs/architecture.md](docs/architecture.md) has the map. The move itself changes no output.
- `include/jepa.h` is ordered by topic (library, devices, model, context, preprocessing, encoder, one section per predictor) with the
  conventions stated once at the top. No name, signature or value changed.
- libjepa keeps its copy of stb_image to itself, so a program with its own can link `libjepa.a`.
- Every refusal over `$JEPA_MAX_GRAPH_MIB` has the same wording: the entry point, what was asked for, the estimate and the limit.

- A V-JEPA 2-AC rollout, and so the planner, keeps the keys and values of the frames it has been through instead of recomputing
  them at every step (`src/models/ac-kv-cache.cpp`). Same output, more memory;
  `JEPA_AC_KV_CACHE=0` turns it off ([docs/architecture.md](docs/architecture.md)).
- The erf GELU of a CPU context is vectorised (`src/graph/gelu.cpp`) instead of one `erff` call per element: 6-18 % less encode time
  on 4 AVX-512 cores, at the same accuracy. CPU outputs differ from 0.6.0 in the last bits. GPU contexts are unchanged.

### Fixed

- A NULL `jepa_model` crashed the `jepa_model_*` getters, although the header promises that NULL is defined everywhere. They
  now return 0, false or NULL, and -1 for `jepa_model_file_type`. A NULL path or size pointer in `jepa_load_image_rgb` is refused.
- Running out of memory inside the library is an error return with a message. The C++ exception used to leave the C API and end the
  process, from the planner's worker threads as well. The new `alloc-failure` suite fails every allocation of every operation in turn.
- A GGUF whose weight matrix has a third dimension is refused at load. It used to load and abort the process on the first encode.
- 64-bit integers in GGUF metadata are range-checked as written; they were narrowed to 32 bits first.
- The model cards of V-JEPA 2 ViT-g/16 and V-JEPA 2-AC show their parity figures; every file had a dash. ViT-g/16 is now
  measured at q4_0 too, the f32 figures quote the worst sample, and the AC q8_0 file is no longer labelled below the bar.

## [0.6.0] — 2026-12-27

The larger V-JEPA 2.1 models, LeVLJEPA and VISReg, an installable CMake package, and a reorganized repository. The C API
only grew, and GGUF files made for 0.5.0 load unchanged.

### Added

- **V-JEPA 2.1 ViT-L, ViT-g and ViT-G.** `jepa_encode_hier` returns the four encoder levels the ViT-g/G predictor
  reads, with `jepa_model_n_hier` and `jepa_model_pred_input_dim` to size it; in Python,
  `Model.encode(..., hierarchical=True)`, `n_hier` and `pred_input_dim`. All three match Meta's code on the released weights in f32;
  `scripts/parity/synthetic_parity.py` repeats the check, and runs in CI on random weights.
- **LeVLJEPA** ([arXiv 2607.00784](https://arxiv.org/abs/2607.00784), vision encoder) and **VISReg**
  ([arXiv 2606.02572](https://arxiv.org/abs/2606.02572)) in the `hfvit` converter. LeVJEPA 1.5 runs unchanged.
- `cmake --install` with a `find_package(jepa)` package, the `jepa::jepa` target, `CMakePresets.json`, and
  [docs/integration.md](docs/integration.md).
- [docs/papers.md](docs/papers.md): supported papers, how far each checkpoint was checked, candidates and further reading.
- `scripts/download_models.sh --convert` names for V-JEPA 2.1 ViT-L/g/G, V-JEPA 2 ViT-H and ViT-g @384, LeJEPA ViT-B,
  LeVJEPA 1.5, LeVLJEPA, VISReg and LeWorldModel Cube, Two Rooms and Reacher.
- `.env` support for `HF_TOKEN` in the download and publishing scripts (`.env.example`).
- `CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff`, issue and pull request templates.

### Changed

- New README with a banner, feature maps computed by the engine (`scripts/docs/gen_readme_art.py`) and a redrawn results figure,
  in light and dark.
- **Scripts moved** into `scripts/bench/`, `scripts/parity/`, `scripts/docs/` and `scripts/release/`. `scripts/convert.py`,
  `scripts/jepa_convert/` and `scripts/download_*.sh` stay where they were.
- `JEPA_BUILD_TOOLS`, `JEPA_BUILD_TESTS` and `JEPA_INSTALL` default to `OFF` when jepa.cpp is a subproject.
- The loader checks the V-JEPA 2.1 hierarchy metadata and the predictor's input projection.

### Fixed

- The V-JEPA 2.1 converter read the wrong encoder and wrote the wrong `jepa.pred.out_dim` for ViT-g/G. Files of
  ViT-B are unaffected.
- The macOS CI and wheel jobs use the `macos-15` runner; GitHub no longer serves `macos-14`.
- The LeVJEPA converter recorded the VideoMix URL for every checkpoint of the family.
- `scripts/download_models.sh` rejects unknown names, and no longer saves an HTTP error page as a model file.

### Known limitations

- The new checkpoints were compared with the reference code on a CPU in f32 only. Lower dtypes were not measured, and
  this release was not run on a GPU. V-JEPA 2 ViT-H exceeds the f32 error bound slightly
  ([docs/papers.md](docs/papers.md)).
- None of the new checkpoints is published as a GGUF; convert them with `scripts/convert.py`.

## [0.5.0] — 2026-11-01

### Added

- **H-JEPA** ([arXiv 2610.06805](https://arxiv.org/abs/2610.06805)) as a new `hjepa` family: hierarchies of
  action-conditioned JEPA world models, converted from the authors' released checkpoints
  ([jepa-world-models/h-jepa](https://huggingface.co/jepa-world-models/h-jepa)) — the 2- to 4-level
  H-JEPA runs, the HWM baseline and the flat LeWM runs of Visual AntMaze, FourRoom, OGBench Cube
  and Push-T, and the DROID models with their causal-transformer predictor. New entry points
  `jepa_hjepa_embed`, `_lift`, `_action_embed`, `_action_encode`, `_predict` and `_rollout` work at
  any level, with `jepa_hjepa_norm_stats` and `jepa_hjepa_action_prior` for the training statistics
  the files carry.
- **The H-JEPA planner**, as in the paper: every level optimises a batch of candidate action
  sequences by gradient descent through its own world model (AdamW, prior-based initialisation and
  clipping, early stopping), and the levels run top-down, a level's first predicted states becoming
  the goal of the level below. `jepa_hjepa_plan` is one planner call, `jepa_hjepa_solve` one level's
  solve, `jepa_hjepa_plan_cost` the cost and its gradient, `jepa_hjepa_horizons` the decreasing
  horizon schedule of an episode; `tools/jepa-plan` goes from an observation and a goal image to
  actions. The gradient is a hand-written reverse mode on the host: inside the planner the rollout
  has a context of one state, where causal attention reduces to its value projection. It is checked
  against PyTorch autograd and against the authors' `GradientSolver` / `HierarchicalSolver` replayed
  on their own random draws, and it returns the same bytes for any thread count.
- **`scripts/jepa_convert/torch_object.py`**, a reader for `torch.save(module)` checkpoints that runs
  none of the code the pickle names: it resolves a short fixed list of constructors and replaces
  every other global with a data-only stub, so converting an H-JEPA file needs no PyTorch and no
  checkout of the training code.
- **H-JEPA in the Python bindings**: the 22 `jepa_hjepa_*` entry points in `jepa_cpp._api`, and on
  `Model` the world-model calls (`hjepa_states`, `hjepa_embed`, `hjepa_lift`, `hjepa_predict`,
  `hjepa_rollout`, ...) and the planner (`hjepa_plan`, `hjepa_solve`, `hjepa_plan_cost`,
  `hjepa_horizons`), with `randn` taking any Python callable. `python/tests/test_hjepa.py` holds them
  to the authors' reference dumps and to `jepa-plan`.
- Tagged releases publish the wheels to PyPI as `cpp_jepa`, through Trusted Publishing.
- A `python bindings` CI job that builds the package from source and runs its tests, so an unbound
  header entry point now fails on the push that adds it rather than going unnoticed. The header check
  also covers the fields of named structs, which it used to skip.
- `scripts/hjepa_reference.py` dumps reference activations from the authors' own modules, planner
  included, and `scripts/hjepa_batch.py` converts, verifies, times and publishes the checkpoints in
  bulk; `tests/results/hjepa-parity.json` records the outcome per file and
  `tests/results/hjepa-plan-timing.json` what a planner call costs. `test-predictor --hjepa` is the
  gate, and `test-errors` covers the family, planner included, on a forged hierarchy with no weights.

### Fixed

- The install instructions said `pip install jepa-cpp`, but that name on PyPI belongs to an unrelated
  project. The distribution is now called `cpp_jepa`; the import is still `jepa_cpp`.
- `jepa-plan` is now in the release archive and the CI tool artifact; the packaging list predated it.
- The weights `tests/forge-gguf.h` writes were meant to span [-1, 1] but were computed in `size_t`,
  so most of them were about 1e18. No assertion depended on their size until one looked at whether
  an output was finite.

### Changed

- **README rewritten around the model zoo**, with the hub link, size and licence of every bundle up
  front and the explanations left to the documentation site. The lead figure is redrawn as three
  line panels — latency on a CPU and on one GPU against PyTorch, and accuracy on Imagenette,
  UCF-101 and the full SSv2 validation split — every value still read from `tests/results/*.json`
  by `scripts/gen_hero_figure.py`, which CI keeps checking.

## [0.4.1] — 2026-09-03

### Added

- **`--files-root DIR` for `jepa-server`**: server-local path inputs confined to one directory. It
  implies `--allow-local-files`; every path a request names is resolved against the root rather than
  the process's cwd, canonicalised through `std::filesystem::canonical` (symlinks followed, `..`
  collapsed) and served only when the result is still inside the canonical root — so a `..` escape,
  an absolute path elsewhere, a symlink that lives in the root and points out of it, and a sibling
  directory whose name merely starts with the root's are all 400s. Every refusal carries the same
  sentence whether the path was outside the root, missing, unreadable or not an image, so the flag is
  no longer an oracle for what exists on the server's disk; the real reason goes to the server's
  stderr under `-v`. A root that is missing or is not a directory stops the process at startup.
  `--allow-local-files` on its own keeps its unbounded behaviour and now warns about it on startup.
  The `server` ctest covers the accepted and the refused shapes, symlink included;
  [docs/serving.md](docs/serving.md#security) states the contract.

- **GPU parity in `ctest` for the two families whose GPU `mul_mat` accumulation defaults to f16.**
  v0.3.0 made f16 accumulation the default for `hfvit` (LeJEPA) and `levjepa` — measured, but not
  gated by any registered test. `parity-lejepa-vits16-gpu` and `parity-levjepa-vitl16-gpu` now
  replay the golden dumps through `test-parity --gpu` on the f16 files with **no** precision flag
  and no `$JEPA_GPU_PREC`, so what `ctest` judges on a CUDA build is the setting a caller gets.
  Measured against the GPU threshold column: LeJEPA (8 samples, 197 tokens) `cos_mean` 0.999988,
  `cos_min` 0.999804, `rel_max` 6.25e-03 against 0.15; LeVJEPA (`archery_f16`, 3137 tokens)
  `cos_mean` 0.999985, `cos_min` 0.993309, `rel_max` 1.24e-02 against 0.62 — 24× and 50× of margin.
  `test-parity --gpu` now exits 0 with a `SKIP` line when the build has no GPU backend or the
  device is absent, the same contract `test-backend` already had, so both entries register whenever
  the assets are present and cost a CPU-only checkout one process start each. No threshold moved:
  the suite is 19 tests with every asset present, 19/19 on a CPU build and on a CUDA one.

## [0.4.0] — 2026-09-02

### Added

- **`jepa-server`, an HTTP front end over the C API**, with a dynamic batcher in front of it.
  `POST /v1/embeddings` is OpenAI-shaped (float or base64 vectors), `POST /classify` returns top-k
  labels, `POST /rollout` runs a V-JEPA 2-AC or LeWM rollout and the CEM planner, and `GET /health`,
  `GET /metrics` (Prometheus: request counts, latency and batch-size histograms, queue depth) and
  `GET /v1/models` describe the process. One immutable model shared by `--workers` threads, one
  `jepa_context` each, exactly as the header's thread contract prescribes; requests of the same
  shape are folded into one encoder graph up to `--max-batch` (default 8, capped at the engine's
  32-slice limit) after waiting at most `--max-wait-ms` (default 5). Grouping changes scheduling and
  not arithmetic — the ctest entry `server` gates a four-item request against four one-item requests
  and against `jepa-embed --pool cls`, bit pattern for bit pattern. Binds `127.0.0.1` unless
  `--host` says otherwise; every malformed request is a JSON error carrying `jepa_error_text`.
  cpp-httplib v0.54.1 is vendored under `third_party/cpp-httplib/`.
- **`jepa_cpp.client`**, a `urllib`-only client for it — `Client.embed / classify / rollout /
  health / models / metrics` plus `clip()` for the frames of one clip — and `python/tests/
  test_client.py`, which starts a real server and asserts the vectors are bit-identical to
  `jepa-embed` in both encodings. No new wheel dependency.
- **`docker/Dockerfile.cpu` and `docker/Dockerfile.cuda`**, multi-stage, weights mounted rather than
  baked in. Both were built and run: the CPU image is 124 MB and its vector is bit-identical to a
  `JEPA_NATIVE=OFF` host build (and cosine 0.999999958 from the `-march=native` one — the AVX-512
  `mul_mat` path, measured, not assumed); the 4.31 GB CUDA image reports the card from
  `jepa-info --devices` and answers with `"backend": "CUDA0"`.
- **A serving load test**, `scripts/bench_server.py` into `tests/results/server-bench.json`, and the
  [Serving](docs/serving.md) page it renders into (`scripts/render_serving_md.py --check` gates the
  tables). With one worker, the default `--max-batch 8` takes 32 concurrent clients from 75.3 to
  106.0 req/s (1.41×) on LeJEPA-S f16 at 32 CPU threads and from 61.0 to 87.2 (1.43×) on I-JEPA
  ViT-H f16 on one GPU, and cuts p50 from 424 to 297 ms and 523 to 364 ms with it. `--max-batch 32` buys nothing over 8 on
  either. At one client the same setting *costs* 5 ms of p50 on both — `--max-wait-ms` spent waiting
  for company that never arrives. Each concurrent V-JEPA 2-AC planner (K=16) costs a flat 347 MiB of
  device memory beyond the 2519 MiB of shared weights and adds no throughput past the first: 1.98,
  2.20 and 2.16 rollouts/s at 1, 2 and 4, with p50 doubling each time. The artifact carries the mean
  batch size actually formed and a `GET /health` control row per cell, so a reader can tell the
  server's limit from the harness's.


## [0.3.0] — 2026-09-02

### Changed

- **The GPU accumulation precision is now a per-family default instead of `GGML_PREC_F32`
  everywhere.** `hfvit` (LeJEPA) and `levjepa` accumulate f16 `mul_mat`s in f16, which is 1.11× and
  1.06× faster and clears the same GPU parity tiers with room; `ijepa`, `vjepa2`, `vjepa2_1`, `lewm`
  and `vjepa` keep `GGML_PREC_F32`. Both halves of every family's decision are measured:
  `scripts/gpu_prec_sweep.sh` runs `test-parity` over every fixture sample of every dtype at both
  settings into `tests/results/gpu-prec.json`, and `scripts/bench_gpu.grid` pairs each family's
  default encoder row with the setting it does not default to. **The tiers are unchanged.** f16
  accumulation is worth 1.78× on I-JEPA and 1.24× on V-JEPA 2 ViT-L and fails their tiers — I-JEPA's
  worst token drops to 0.8938 against a 0.90 floor — so those two keep the slower, accurate setting.
  `$JEPA_GPU_PREC=f16|f32` and `jepa_context_set_mul_mat_prec_f32()` override it for a process;
  `jepa-bench` prints which one a row used and records it in its JSON.

### Added

- **Batched GPU throughput on the encoder's batch axis**, `--batch 1/8/32` for the four image shapes
  and clips-per-batch for two video models, with a PyTorch counterpart at the same batch sizes in
  eager and `torch.compile` form. LeWM gains 4.3× per item and LeJEPA 2.4×; V-JEPA 2.1 at 384² and
  every clip shape are flat, because one item already fills the card. `scripts/torch_gpu_baseline.py`
  gains `--batch`, `--compile` and `--max-batch-tokens` (and now calls `torch.cuda.set_device`,
  without which a `--device 1` run synchronised device 0 and timed nothing).
- **A CUDA profile of the encoder graph**, `scripts/profile_gpu.py` into
  `tests/results/gpu-profile.json`: kernels grouped by (name, launch grid), attributed to graph ops
  by launch count, with device-to-device memcpys counted as GPU time. 3-D RoPE and its `cont` are
  10.4 % of the V-JEPA 2 ViT-L 16-frame encode, 13.9 % at 64 frames and 10.6 % of LeVJEPA's; an
  off-stride token count costs nothing against a `FATTN_KQ_STRIDE`-aligned one (0.0646–0.0651 ns per
  score element per layer across 1 792–2 304 tokens, with no step at the boundary); and four
  concurrent encoders reach 1.39× of one on LeJEPA but 0.95× on I-JEPA, which `--batch` already beats
  in a single process.
- **A TensorRT fp16 baseline**, `scripts/tensorrt_baseline.py` into `tests/results/tensorrt.json`,
  labelled throughout as not jepa.cpp: I-JEPA ViT-H at 4.98 ms fp16 and 11.71 ms fp32 on the same
  card, with the engine's own cosine against the reference beside each. V-JEPA 2 ViT-L has an fp32
  engine (100.0 ms) and no fp16 one, and the artifact records why.
- `scripts/gen_benchmarks_md.py --merge-json-gpu` and `scripts/bench_gpu.sh --merge`, so a sweep of
  part of the GPU grid adds its rows to `tests/results/benchmarks-gpu.json` instead of dropping every
  configuration it did not measure. The grid gains a batch column, and `shape` now carries the item
  count so two batch sizes cannot share a key.

## [0.2.0] — 2026-09-02

### Added

- **V-JEPA 2-AC, the action-conditioned world model** (`jepa.pred.kind = "ac"`). One GGUF bundle
  carries the frozen ViT-g/16 encoder of Meta's `vjepa2-ac-vitg.pt` and its 24-layer, 1024-dim
  predictor, which takes a 7-d end-effector action and a 7-d pose per frame and predicts the next
  frame's encoder latents. Attention is block-causal over whole frames, so one call with *T* frames
  also answers every shorter prefix. New entry points, all append-only:
  `jepa_ac_predict` / `jepa_ac_predict_all`, `jepa_ac_rollout` (K candidate action sequences over H
  steps, batched on the graph's batch axis — one graph per step, not per candidate),
  `jepa_ac_next_state` (Meta's `compute_new_pose`), `jepa_ac_energy` (the L1 planning energy a CEM
  planner minimises), `jepa_ac_normalize` and the `jepa_ac_*` accessors. `jepa-worldmodel --ac`
  encodes a frame, rolls candidates out and prints their per-step energy against a `--goal` frame;
  `jepa-bench` gains `--mode ac` and `--mode ac-rollout`.
  Against Meta's own modules on their Franka demo trajectory, f32 on the CPU: every prediction and
  every rollout step at cosine **1.0000000**, the energy to 7.5e-07, the same candidate ranking, and
  **K batched == K sequential, bit-identical**. On CUDA at f32/f16 the worst rollout row is 0.997.
  `docs/parity.md` "V-JEPA 2-AC" has the full dtype × backend matrix — including the finding that a
  q4_k rollout on a GPU **misranks the candidates**, so plan with f16.
- **V-JEPA 2 ViT-g/16** (`facebook/vjepa2-vitg-fpc64-256`), the first 1.03 B-parameter, 22-head,
  ffn-48/11 encoder here. The converter and the graph were already metadata-driven and needed no
  change; what is new is the golden dumps, the parity fixtures and the honest record of where a
  40-layer model sits against bars fitted on ViT-L (`docs/parity.md` "V-JEPA 2 ViT-g/16"). The numpy
  spec run on the GGUF's own weights matches HF at cosine **1.0000000**, rel 2.893e-05.
- **A planning API for V-JEPA 2-AC** — the point of an action-conditioned world model.
  `jepa_ac_context` holds the observed frames' latents on the compute device and the AC graph takes
  its context as a shared prefix plus a per-candidate tail, so the observed frames are neither
  replicated across the K candidates nor re-uploaded per step (`jepa_ac_context_new` / `_update` /
  `_trim` / `_free`, `jepa_ac_rollout_cached`). Measured back-to-back in one session, it is worth
  **nothing** in time — cached against explicit is ±0.2 % and straddles zero across K = 16…256 and
  H = 2…4 — and everything in shape: one object across CEM iterations and receding-horizon steps. `jepa_ac_plan` is Meta's own `mpc_utils.py::cem` over
  it, and replaying the random draws their loop made it returns the same plan to **2.98e-08**.
  `jepa-worldmodel --plan` and `jepa-bench --mode ac-plan` expose both.
- `jepa_ac_rollout_ex`, which takes the actions between the observed frames — the thing
  `jepa_ac_rollout` had to guess when `n_seed > 1`, and which nothing exercised. Validated against a
  two-observed-frame reference built by running Meta's predictor: cosine **1.0000000** on both steps.
- `scripts/jepa_convert/vjepa2_ac.py`, `scripts/jepa_convert/selftest.py::ac_predictor_forward` (the
  executable spec), `scripts/torch_ac_baseline.py` (the PyTorch-on-the-same-card timing baseline) and
  `dump_reference.py --model vjepa2-ac-vitg | vjepa2-vitg-fpc64-256`.

### Changed

- `jepa_rope3d_apply` accepts a batched input (`ne[3] > 1`); the cos/sin tables broadcast over it.
  Nothing changes for the existing single-sequence callers.
- `scripts/gen_benchmarks_md.py --merge-json` seeds the CPU rows from the committed artifact and
  overlays a sweep on top, so re-measuring part of the grid adds rows instead of dropping every other
  model's — the CPU half now has the artifact fallback the GPU half always had. Session provenance is
  concatenated, not replaced. The artifact also stores raw `weight_bytes` / `peak_rss_bytes` /
  `ms_mean_raw` / `load_ms_raw` so a future rebuild is exact; rows written before this change carry
  only the rounded fields, and rebuilding those moved **26 numeric cells of `docs/benchmarks.md`, each
  by at most one unit in its last printed digit**, and `tokens_per_s` in
  `tests/results/benchmarks.json` **by up to 1.5** at its 0.1 resolution — the "one unit in the last
  printed digit" bound describes the rendered document, not the JSON. Nothing was re-measured.
- Eight new loader checks for the AC keys and nine new `jepa_ac_*` argument guards in `test-errors`
  (126 cases, up from 101), forged from a complete tiny AC model.

## [0.1.1] — 2026-09-01

### Added

- **Hardening of the untrusted-input paths** — a GGUF is a download and an image is bytes off a
  network, and both are now range-checked before anything is allocated. The loader validates every
  `jepa.*` integer and float against a documented bound, refuses an unknown activation or attention
  mode, checks that each tensor's bytes are actually inside the file, that its dtype is one the
  engine can compute with, and that every weight, bias and vector of every block has the shape and
  the f32-ness the graph will assume — so a file that promises a predictor or a head it does not
  carry is refused at load rather than aborting on first use. Call-time guards cover non-positive
  and overflowing shapes, ids off the predictor's grid, and the `$JEPA_MAX_GRAPH_MIB` ceiling, which
  now also applies to the masked predictor and the LeWM rollout. The image pipeline caps the
  intermediate of the shortest-edge resize at 64 megapixels. Nothing is clamped silently: every
  refusal names the key or tensor, on `stderr` and in `jepa_error_text()`.
  [docs/architecture.md "Robustness"](docs/architecture.md#robustness).
- **Thread-safety contract**, stated in `include/jepa.h` and checked by the new `threads` ctest
  suite: a `jepa_model` is immutable after load and shareable across threads, a `jepa_context`
  belongs to one thread, `jepa_error_text()` is thread-local, preprocessing is re-entrant, and
  concurrent encodes through per-thread contexts are bit-identical to the same work run serially.
- **`errors` and `threads` ctest suites** (`tests/test-errors.cpp`, `tests/test-threads.cpp`), and a
  **GGUF loader fuzz target** (`tests/fuzz/fuzz-gguf-load.cpp`, `-DJEPA_FUZZ=ON`, off by default)
  with a corpus generator (`scripts/make_fuzz_corpus.py`). The first two need no weights, so the
  ASAN+UBSAN CI job runs them; the fuzz target is build-only in CI.

### Fixed

- Fourteen input classes that crashed, hung or over-allocated the loader or a tool now return an
  error: a zero head count (SIGFPE), an integer-typed matmul weight (a null kernel pointer),
  block vectors of the wrong length, an f16 table in the f32 graph, tensor bytes beyond the end of
  the file, an unknown activation, a promised predictor or head with no tensors, an odd head width
  on a 3-D RoPE family, mask or frame counts past their tables, RoPE interpolation without a
  reference grid, signed overflow in the rollout and batch size arithmetic, a degenerate image
  aspect ratio, and a 32-bit seek that made GGUFs over 2 GB unloadable on Windows. Every case has a
  regression test in `tests/test-errors.cpp`.
- A data race on the engine's one-shot warning flags (now atomic).

## [0.1.0] — 2026-09-01

First release. A single C/C++ engine on [ggml](https://github.com/ggml-org/ggml) that runs seven
JEPA checkpoints from six families on a CPU, from one GGUF file per model, with no Python at
inference time.

### Added

- **Encoder engine** — one shared pre-LayerNorm ViT graph parameterised entirely from GGUF metadata:
  2-D patch and 3-D tubelet tokenizers, sincos position tables (bicubic/trilinear-interpolated off
  the training grid) and 3-D RoPE including V-JEPA 2's tiled frequency layout, optional CLS token
  and registers, fused or split QKV, layer scale, flash attention (`ggml_flash_attn_ext`) with a
  naive fallback, and full or block-causal attention masks. A new checkpoint of a known family needs
  no C++ change.
- **Model families** — I-JEPA (ViT-H/14), LeJEPA (ViT-S/16), LeWorldModel (Push-T), V-JEPA 2
  (ViT-L/16 fpc64 and the ViT-L SSv2 classifier), V-JEPA 2.1 (ViT-B/16 @384, image *and* video),
  and LeVJEPA (ViT-L/16, block-causal, CLS-pooled).
- **Heads and predictors** — the V-JEPA 2 / 2.1 masked predictor (`jepa_predict`, `jepa_predict_ex`,
  `jepa_predict_mod`), the LeWorldModel action-conditioned world model (`jepa_lewm_project`,
  `jepa_lewm_predict`, `jepa_lewm_rollout`) and the attentive-pool classifier with its 174
  Something-Something-v2 labels carried inside the file (`jepa_head`, `jepa_head_ex`).
- **Preprocessing** — a bit-exact port of torchvision's antialiased uint8 resize plus centre crop and
  per-model normalisation, so the tensor entering the network is byte-identical to the reference
  pipeline's.
- **C API** — one header, `include/jepa.h`: opaque handles, plain structs, no C++ types.
  `jepa_version()` reports the release version. The generated reference is
  [docs/api.md](docs/api.md).
- **Tools** — `jepa-embed` (images, clips and batches to feature vectors, `--batch`, `--frames-npy`,
  `--frames-list`), `jepa-classify`, `jepa-worldmodel`, `jepa-quantize`, `jepa-bench` and
  `jepa-info`.
- **Quantization** — `f16`, `q8_0`, `q6_k`, `q5_k`, `q5_1`, `q5_0`, `q4_1`, `q4_k`, `q4_0`, written
  in two passes so peak memory is one tensor rather than the whole model, with per-type accuracy
  measured on real datasets rather than assumed.
- **Batched image encoding** — up to 32 image items through one ggml graph, bit-identical to the
  per-item path on the CPU, worth 1.7–2.1× of encoder time.
- **GPU backend (optional)** — `-DJEPA_CUDA=ON` adds `--gpu [N]` to the tools and `$JEPA_DEVICE`;
  every graph is validated against the backend's own `supports_op` before it runs, and
  `GGML_PREC_F32` accumulation is the default on a device.
- **Memory guards** — `$JEPA_MAX_GRAPH_MIB` refuses a clip whose attention mask would not fit,
  instead of allocating it.
- **Converter** — `scripts/convert.py` writes schema v1 GGUF for all six families from Hugging Face
  and Meta checkpoints, carrying dimensions, positional scheme, preprocessing recipe, class labels
  and the checkpoint's licence into the file.
- **Tests** — ten `ctest` suites: five PyTorch-golden-dump replays (`parity-*`, `predictor-*`),
  `batch` (batched vs per-item bit-exactness), `ops` (3-D RoPE vectors and the block-causal mask),
  `attn` (flash vs naive against a double-precision reference) and `backend` (GPU graph validation
  and CPU/GPU agreement). The suites that need weights register themselves only when the files are
  present, so a bare checkout still runs `ops` and `attn`.
- **Measured results** — every number in the documentation traces to a committed artifact under
  `tests/results/`: encoder latency and memory (CPU and CUDA), Imagenette and UCF-101 k-NN accuracy,
  the full 24 777-clip Something-Something-v2 validation split (72.39 % top-1, the same as PyTorch),
  and per-dtype quantization accuracy.
- **Documentation** — the [MkDocs site](https://aselimc.github.io/jepa.cpp/) with getting started,
  architecture, the GGUF schema, performance, accuracy, the generated C API page and the raw
  measurement reports.
- **CI** — `.github/workflows/ci.yml` builds and tests on Ubuntu 22.04 and 24.04, builds and tests
  on macOS arm64 (with a Metal build), builds on Windows/MSVC, runs an ASAN+UBSAN build, and gates
  the generated documentation artifacts. `.github/workflows/release.yml` publishes the Linux
  x86-64 CPU archive from a `v*` tag.


- **Python bindings** — `pip install jepa-cpp` (import `jepa_cpp`), a thin wrapper over
  `include/jepa.h` with numpy on both ends: `Model.encode` / `pool` / `classify` / `predict` /
  `lewm_rollout`, the file's metadata as properties, and `jepa_cpp._api` as the unwrapped header.
  Preprocessing and every floating-point operation stay in C, so on a CPU the bindings reproduce
  `jepa-embed` bit for bit — `python/tests/test_parity.py` gates that alongside the golden dumps.
  The wheel bundles one self-contained shared library; `.github/workflows/wheels.yml` builds
  manylinux x86-64 and macOS arm64.
- **`jepa_error_reset()` / `jepa_error_text()`** — the text the library logs for a failed call,
  readable by a caller with no stderr to read. Append-only; nothing else changes.
- **Native video ingest** — `jepa-embed --video clip.mp4` (repeatable, plus `--video-list`) and
  `jepa-classify --video clip.mp4` decode a container by running `ffmpeg` and sample `--frames`
  frames (default: the model's own `jepa.enc.n_frames`) uniformly over the whole clip, so a clip no
  longer has to be turned into a `.npy` by `scripts/video_frames.py` first. The sampler and the
  decode match that script's, and the frames are byte-identical to the ones PyAV hands it — checked
  by the new `video` ctest suite. `ffmpeg` is a run-time dependency of those two tools only: nothing
  links against it and the build never looks for it. Both tools also gained `--dump-frames`, which
  writes the sampled frames as a THWC uint8 `.npy`.

### Known limitations

- Batching is images only; V-JEPA 2 / 2.1 and LeVJEPA run one clip per graph.
- V-JEPA 2 ViT-L scatters individual tokens under f16 rounding — a property of that checkpoint's
  activation range, reproduced in numpy — so dense per-token work on it wants f32.
- There is no f32 parity tier on a GPU: ggml's CUDA "F32" matmul is TF32 and its flash attention
  accumulates in F16. Use f16 or q8_0 there, and the CPU when f32 exactness matters.
- Not converted yet: V-JEPA 1, V-JEPA 2-AC, the larger V-JEPA 2 / 2.1 and I-JEPA sizes, audio and
  vision-language variants.

[Unreleased]: https://github.com/aselimc/jepa.cpp/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/aselimc/jepa.cpp/compare/v0.5.0...v0.6.0
[0.1.0]: https://github.com/aselimc/jepa.cpp/releases/tag/v0.1.0
