# ctest suites (-DJEPA_BUILD_TESTS=ON, the default at top level).
#
# `ops`, `attn`, `errors`, `alloc-failure` and `threads` need no weights and always register. Every other suite is
# registered when the git-ignored GGUFs and reference dumps it reads exist at configure time
# (scripts/download_models.sh, scripts/download_fixtures.sh), so re-run cmake after fetching them.
# Binaries land in the root of the build tree (build/jepa-embed), which is where the docs, the
# Dockerfiles and the scripts look for them.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

if(EXISTS ${PROJECT_SOURCE_DIR}/tests/test-parity.cpp)
  add_executable(test-parity test-parity.cpp)
  target_link_libraries(test-parity PRIVATE jepa)
  target_include_directories(test-parity PRIVATE ${PROJECT_SOURCE_DIR}/third_party ${PROJECT_SOURCE_DIR}/src)
  # fast parity checks on the small f32 models; registered only when the (git-ignored) GGUFs and
  # reference dumps are present (scripts/convert.py + scripts/parity/dump_reference.py generate them)
  foreach(pair
      "lejepa-vits16-pretrain-in1k-f32.gguf;lejepa-vits16"
      "lewm-pusht-f32.gguf;lewm-pusht")
    list(GET pair 0 _gguf)
    list(GET pair 1 _ref)
    if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/${_gguf} AND EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/${_ref}/manifest.json)
      add_test(NAME parity-${_ref}
               COMMAND test-parity ${PROJECT_SOURCE_DIR}/models/gguf/${_gguf}
                       ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/${_ref} --threads 8 --quiet)
    endif()
  endforeach()
  # one fast video-family check: the two V-JEPA 2.1 image samples (576 tokens each, ~1 s at 8
  # threads) cover the tubelet-1 image tokenizer, the modality vector and interpolated 3-D RoPE.
  # The clip samples (2048-8192 tokens, ~1-7 s each) are run by hand, see docs/parity.md.
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/vjepa2_1-vitb-384-f16.gguf AND
     EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/vjepa2_1-vitb-384/manifest.json)
    add_test(NAME parity-vjepa2_1-vitb-384-images
             COMMAND test-parity ${PROJECT_SOURCE_DIR}/models/gguf/vjepa2_1-vitb-384-f16.gguf
                     ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/vjepa2_1-vitb-384 --threads 8 --quiet
                     --samples coco_000000000139,coco_000000000285)
  endif()
  # V-JEPA 2-AC: the bundle's own ViT-g encoder on the two Franka frames (256 tokens each, one
  # tubelet, ~0.5 s per pass). It is a DIFFERENT ViT-g from facebook/vjepa2-vitg-fpc64-256 (the
  # AC checkpoint carries its own frozen copy), so it needs its own encoder gate.
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/vjepa2-ac-vitg-f16.gguf AND
     EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/vjepa2-ac-vitg/manifest.json)
    add_test(NAME parity-vjepa2-ac-vitg-encoder
             COMMAND test-parity ${PROJECT_SOURCE_DIR}/models/gguf/vjepa2-ac-vitg-f16.gguf
                     ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/vjepa2-ac-vitg --threads 8 --quiet
                     --samples frame0,goalframe)
  endif()
  # V-JEPA 2 ViT-g/16 (the first 22-head, ffn-48/11 model here): the two 16-frame clips, 2048
  # tokens each. The 64-frame samples (8192 tokens, ~18 s each at 8 threads) are run by hand, and
  # so is the f32 tier, whose rel_max sits above a bound calibrated on ViT-L — docs/parity.md,
  # "V-JEPA 2 ViT-g/16".
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/vjepa2-vitg-fpc64-256-f16.gguf AND
     EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/vjepa2-vitg-fpc64-256/manifest.json)
    add_test(NAME parity-vjepa2-vitg-fpc64-256-clips
             COMMAND test-parity ${PROJECT_SOURCE_DIR}/models/gguf/vjepa2-vitg-fpc64-256-f16.gguf
                     ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/vjepa2-vitg-fpc64-256 --threads 8 --quiet
                     --samples archery_f16,bowling_f16)
  endif()
  # LeVJEPA: one 3137-token clip covers everything this family adds — the CLS row, its identity
  # RoPE entry and the block-causal mask on the flash path. ~26 s at 8 threads for the two passes,
  # the rest of the fixture set (the second clip and the two still-image samples) is run by hand,
  # see docs/parity.md.
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/levjepa-vitl16-f16.gguf AND
     EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/levjepa-vitl16/manifest.json)
    add_test(NAME parity-levjepa-vitl16-clip
             COMMAND test-parity ${PROJECT_SOURCE_DIR}/models/gguf/levjepa-vitl16-f16.gguf
                     ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/levjepa-vitl16 --threads 8 --quiet
                     --samples archery_f16)
  endif()
  # --- GPU parity on the two families whose GPU mul_mat accumulation defaults to f16 -----------
  # `hfvit` (LeJEPA) and `levjepa` are the two families jepa_family::gpu_prec_f32 answers false
  # for (src/core/family.cpp; docs/performance.md "Accumulation precision on a GPU"), so they are the two
  # whose shipped GPU default is NOT the conservative GGML_PREC_F32 one. These entries run the
  # default — no --gpu-prec, no $JEPA_GPU_PREC — against the same golden dumps and the GPU
  # threshold column, which is what makes the flipped default a tested claim rather than a
  # measured one. f16 files on purpose: accumulation precision only reaches an f16 weight (a
  # quantized one takes mmq, an f32 one is TF32 either way). Like `backend`, both are registered
  # whenever the assets are there and exit 0 with a SKIP line on a build with no GPU backend or a
  # box with no card, so a CPU-only checkout pays one process start each.
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/lejepa-vits16-pretrain-in1k-f16.gguf AND
     EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/lejepa-vits16/manifest.json)
    add_test(NAME parity-lejepa-vits16-gpu
             COMMAND test-parity ${PROJECT_SOURCE_DIR}/models/gguf/lejepa-vits16-pretrain-in1k-f16.gguf
                     ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/lejepa-vits16 --gpu --threads 8 --quiet)
  endif()
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/levjepa-vitl16-f16.gguf AND
     EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/levjepa-vitl16/manifest.json)
    add_test(NAME parity-levjepa-vitl16-gpu
             COMMAND test-parity ${PROJECT_SOURCE_DIR}/models/gguf/levjepa-vitl16-f16.gguf
                     ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/levjepa-vitl16 --gpu --threads 8 --quiet
                     --samples archery_f16)
  endif()
endif()
if(EXISTS ${PROJECT_SOURCE_DIR}/tests/test-predictor.cpp)
  add_executable(test-predictor test-predictor.cpp)
  target_link_libraries(test-predictor PRIVATE jepa)
  target_include_directories(test-predictor PRIVATE ${PROJECT_SOURCE_DIR}/third_party ${PROJECT_SOURCE_DIR}/src)
  # LeWM predictor parity (f32) — registered only when the git-ignored GGUF and reference dump exist
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/lewm-pusht-f32.gguf AND
     EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/lewm-pusht/manifest.json)
    add_test(NAME predictor-lewm
             COMMAND test-predictor --lewm ${PROJECT_SOURCE_DIR}/models/gguf/lewm-pusht-f32.gguf
                     --ref ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/lewm-pusht --threads 8)
  endif()
  # H-JEPA parity (f32) against the authors' modules, one run per architecture variant: the
  # 3-level proprio-fusion hierarchy, the plain 2-level one, the HWM baseline (identity upper
  # encoder) and the DROID causal-transformer predictor. Each is registered only when its
  # git-ignored GGUF and reference dump exist (scripts/parity/hjepa_reference.py).
  foreach(_h ant_hjepa_l3-seed42 pusht_hjepa_l2-seed42 ant_hwm_l2-seed42 droid_hjepa_l2-seed1)
    if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/${_h}-f32.gguf AND
       EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/${_h}/manifest.json)
      add_test(NAME predictor-hjepa-${_h}
               COMMAND test-predictor --hjepa ${PROJECT_SOURCE_DIR}/models/gguf/${_h}-f32.gguf
                       --ref ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/${_h} --threads 8)
    endif()
  endforeach()
  # V-JEPA 2 masked predictor parity (f16) on the 16-frame archery sample
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/vjepa2-vitl-fpc64-256-f16.gguf AND
     EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/vjepa2-vitl-fpc64-256/manifest.json)
    add_test(NAME predictor-vjepa2
             COMMAND test-predictor --vjepa2 ${PROJECT_SOURCE_DIR}/models/gguf/vjepa2-vitl-fpc64-256-f16.gguf
                     --ref ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/vjepa2-vitl-fpc64-256
                     --samples archery_f16 --threads 8)
  endif()
  # V-JEPA 2-AC predictor parity (f16) against the Meta world-model dump: the single-step and
  # two-frame predictions, block-causality, the K x H rollout, jepa_ac_next_state, the planning
  # energy and its ranking, and batched-K == sequential-K. f32 passes the same suite (bit-exact
  # everywhere); q4_0 and q4_k do not clear the AC bars on the CPU and q8_0 misses one bar on CUDA; those are run by hand — see
  # docs/parity.md, "V-JEPA 2-AC".
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/vjepa2-ac-vitg-f16.gguf AND
     EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/vjepa2-ac-vitg/manifest.json)
    add_test(NAME predictor-vjepa2-ac
             COMMAND test-predictor --ac ${PROJECT_SOURCE_DIR}/models/gguf/vjepa2-ac-vitg-f16.gguf
                     --ref ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/vjepa2-ac-vitg --threads 8)
  endif()
endif()
if(EXISTS ${PROJECT_SOURCE_DIR}/tests/test-batch.cpp)
  add_executable(test-batch test-batch.cpp)
  target_link_libraries(test-batch PRIVATE jepa)
  target_include_directories(test-batch PRIVATE ${PROJECT_SOURCE_DIR}/third_party ${PROJECT_SOURCE_DIR}/src)
  # batched encoder graph == per-item path, bit for bit at f32. Registered only with the
  # (git-ignored) small GGUFs present; the fixture JPEGs are in the repo. ~11 s at 8 threads.
  set(_batch_args "")
  foreach(_g lejepa-vits16-pretrain-in1k-f32.gguf lewm-pusht-f32.gguf)
    if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/${_g})
      list(APPEND _batch_args --image ${PROJECT_SOURCE_DIR}/models/gguf/${_g})
    endif()
  endforeach()
  # ViT-H at f16 covers the quantized-weight mul_mat path; 4 images keep it inside the time budget
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/ijepa_vith14_1k-f16.gguf)
    list(APPEND _batch_args --images 4 --image ${PROJECT_SOURCE_DIR}/models/gguf/ijepa_vith14_1k-f16.gguf)
  endif()
  # V-JEPA 2.1 clip path: two clips as n_batch=2 against two single calls (4 frames = 1152 tokens)
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/vjepa2_1-vitb-384-f16.gguf AND
     EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/vjepa2_1-vitb-384/bowling_f16.frames_u8.npy)
    list(APPEND _batch_args --video ${PROJECT_SOURCE_DIR}/models/gguf/vjepa2_1-vitb-384-f16.gguf
                            --clip-frames 4
                            --clip ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/vjepa2_1-vitb-384/archery_f16.frames_u8.npy
                            --clip ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/vjepa2_1-vitb-384/bowling_f16.frames_u8.npy)
  endif()
  if(_batch_args)
    add_test(NAME batch COMMAND test-batch --media ${PROJECT_SOURCE_DIR}/tests/fixtures/media
                                --threads 8 --images 8 ${_batch_args})
  endif()
endif()
if(EXISTS ${PROJECT_SOURCE_DIR}/tests/test-ops.cpp)
  add_executable(test-ops test-ops.cpp)
  target_link_libraries(test-ops PRIVATE jepa_internal)
  target_include_directories(test-ops PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/third_party)
  # --budget-model needs a block-causal video file to check the video path's $JEPA_MAX_GRAPH_MIB
  # guard on; without one the rope3d and mask cases still run.
  set(_ops_args "")
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/levjepa-vitl16-f16.gguf)
    set(_ops_args --budget-model ${PROJECT_SOURCE_DIR}/models/gguf/levjepa-vitl16-f16.gguf)
  endif()
  add_test(NAME ops COMMAND test-ops ${PROJECT_SOURCE_DIR}/tests/vectors/rope3d ${_ops_args})
endif()
# GPU backend checks: the supports_op graph walk (which must REFUSE a strided ggml_roll) and a
# GPU-vs-CPU encoder comparison. The binary always builds; the test registers like the other
# asset-gated ones (it needs a GGUF) and exits 0 with a SKIP line when the build has no GPU
# backend or no GPU is present, so it costs a CPU-only checkout nothing.
if(EXISTS ${PROJECT_SOURCE_DIR}/tests/test-backend.cpp)
  add_executable(test-backend test-backend.cpp)
  target_link_libraries(test-backend PRIVATE jepa_internal)
  target_include_directories(test-backend PRIVATE ${PROJECT_SOURCE_DIR}/src)
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/lejepa-vits16-pretrain-in1k-f16.gguf)
    add_test(NAME backend COMMAND test-backend
             ${PROJECT_SOURCE_DIR}/models/gguf/lejepa-vits16-pretrain-in1k-f16.gguf --threads 8)
  endif()
endif()
# The tools' ffmpeg ingest against the frame tensors PyAV produced for the reference dumps: same
# count, same indices, same pixels. Registered when the (git-ignored) reference dumps and their
# source clips are present; the binary itself exits 0 with a "skipped" line when ffmpeg is absent,
# so a checkout without it costs nothing. ~2 s.
if(EXISTS ${PROJECT_SOURCE_DIR}/tests/test-video.cpp)
  add_executable(test-video test-video.cpp ${PROJECT_SOURCE_DIR}/tools/video-decode.cpp)
  target_include_directories(test-video PRIVATE ${PROJECT_SOURCE_DIR}/third_party
                                                ${PROJECT_SOURCE_DIR}/src
                                                ${PROJECT_SOURCE_DIR}/tools)
  set(_video_refs "")
  foreach(_ref vjepa2_1-vitb-384 vjepa2-vitl-fpc64-256 vjepa2-vitl-fpc16-256-ssv2 levjepa-vitl16)
    if(EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/${_ref}/manifest.json)
      list(APPEND _video_refs --ref ${PROJECT_SOURCE_DIR}/tests/fixtures/ref/${_ref})
    endif()
  endforeach()
  if(_video_refs AND EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/media/archery.mp4)
    add_test(NAME video COMMAND test-video --media ${PROJECT_SOURCE_DIR}/tests/fixtures/media
                                ${_video_refs})
  endif()
endif()
if(EXISTS ${PROJECT_SOURCE_DIR}/tests/test-attn.cpp)
  add_executable(test-attn test-attn.cpp)
  target_link_libraries(test-attn PRIVATE ggml)
  add_test(NAME attn COMMAND test-attn --n 256,2048 --max-s 60)
endif()
# Error paths and the thread contract: both self-contained (they forge their own GGUFs and images
# in a temp directory), so they register unconditionally and run in every CI job. Passing a model
# adds the cases that need real weights.
if(EXISTS ${PROJECT_SOURCE_DIR}/tests/test-errors.cpp)
  add_executable(test-errors test-errors.cpp)
  target_link_libraries(test-errors PRIVATE jepa)
  target_include_directories(test-errors PRIVATE ${PROJECT_SOURCE_DIR}/src)
  # --model is repeatable: the budget cases are per-family (an image encoder, a LeWM rollout, a
  # masked predictor), so every small model that happens to be present adds one.
  set(_err_args "")
  foreach(_g lejepa-vits16-pretrain-in1k-f32.gguf lewm-pusht-f32.gguf vjepa2_1-vitb-384-f16.gguf)
    if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/${_g})
      list(APPEND _err_args --model ${PROJECT_SOURCE_DIR}/models/gguf/${_g})
    endif()
  endforeach()
  add_test(NAME errors COMMAND test-errors ${_err_args})
endif()
# Every allocation of every operation failing in turn, on forged files: no weights, ~1 s.
add_executable(test-alloc-failure test-alloc-failure.cpp)
target_link_libraries(test-alloc-failure PRIVATE jepa ${CMAKE_DL_LIBS})
add_test(NAME alloc-failure COMMAND test-alloc-failure)
# jepa-server end to end: a real server on a loopback port the server picks, HTTP in, the
# embeddings compared bit for bit against the jepa-embed binary of the same build. Registered only
# when the tool, the small model and the fixture images are all there; the binary itself prints a
# skip line and exits 0 otherwise, so a checkout without weights costs nothing. ~5 s.
if(EXISTS ${PROJECT_SOURCE_DIR}/tests/test-server.cpp AND TARGET jepa-server)
  add_executable(test-server test-server.cpp)
  target_link_libraries(test-server PRIVATE jepa)
  target_include_directories(test-server PRIVATE ${PROJECT_SOURCE_DIR}/third_party
                                                 ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib
                                                 ${PROJECT_SOURCE_DIR}/src)
  find_package(Threads REQUIRED)
  target_link_libraries(test-server PRIVATE Threads::Threads)
  if(WIN32)
    target_link_libraries(test-server PRIVATE ws2_32)
  endif()
  set(_srv_images "")
  foreach(_img coco_000000000139.jpg coco_000000000285.jpg coco_000000000632.jpg coco_000000000724.jpg)
    if(EXISTS ${PROJECT_SOURCE_DIR}/tests/fixtures/media/${_img})
      list(APPEND _srv_images --image ${PROJECT_SOURCE_DIR}/tests/fixtures/media/${_img})
    endif()
  endforeach()
  if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/lejepa-vits16-pretrain-in1k-f16.gguf AND _srv_images)
    add_test(NAME server COMMAND test-server
             --server $<TARGET_FILE:jepa-server> --embed $<TARGET_FILE:jepa-embed>
             --model ${PROJECT_SOURCE_DIR}/models/gguf/lejepa-vits16-pretrain-in1k-f16.gguf
             ${_srv_images})
    set_tests_properties(server PROPERTIES TIMEOUT 120)
  endif()
endif()
if(EXISTS ${PROJECT_SOURCE_DIR}/tests/test-threads.cpp)
  add_executable(test-threads test-threads.cpp)
  target_link_libraries(test-threads PRIVATE jepa)
  target_include_directories(test-threads PRIVATE ${PROJECT_SOURCE_DIR}/src)
  # With no --model the suite forges its own, so it is a real check on a runner with no weights;
  # the small models add a projector, a predictor and a head on top.
  set(_thr_args "")
  foreach(_g lejepa-vits16-pretrain-in1k-f32.gguf lewm-pusht-f32.gguf)
    if(EXISTS ${PROJECT_SOURCE_DIR}/models/gguf/${_g})
      list(APPEND _thr_args --model ${PROJECT_SOURCE_DIR}/models/gguf/${_g})
    endif()
  endforeach()
  add_test(NAME threads COMMAND test-threads ${_thr_args} --threads 4)
endif()
