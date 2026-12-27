<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <img src="docs/assets/banner.svg" width="100%" alt="jepa.cpp: see, predict and plan with JEPA models, in plain C/C++. Beside it, a photo of a cat and the features V-JEPA 2.1 computes for it">
</picture>

<div align="center">

[![ci](https://github.com/aselimc/jepa.cpp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/aselimc/jepa.cpp/actions/workflows/ci.yml)
[![release](https://img.shields.io/github/v/release/aselimc/jepa.cpp?label=release&color=2f5fa3)](https://github.com/aselimc/jepa.cpp/releases/latest)
[![models](https://img.shields.io/badge/🤗%20models-jepacpp-ffcc4d)](https://huggingface.co/jepacpp)
[![docs](https://img.shields.io/badge/docs-aselimc.github.io%2Fjepa.cpp-2f5fa3)](https://aselimc.github.io/jepa.cpp/)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**[Quickstart](#quickstart)** · **[Models](#models)** · **[Docs](https://aselimc.github.io/jepa.cpp/)** · **[Papers](https://aselimc.github.io/jepa.cpp/papers/)** · **[Python](python/README.md)**

</div>

jepa.cpp runs JEPA vision encoders and world models on [ggml](https://github.com/ggml-org/ggml), the engine behind
llama.cpp. Download one file, run one binary: there is no Python or PyTorch at inference time.

| | |
|---|---|
| 🔍 **Embed** | images and video into feature vectors, for search, clustering or your own classifier |
| 🎬 **Classify** | video into 174 actions, with V-JEPA 2's Something-Something-v2 head |
| 🔮 **Predict** | the features of hidden patches and frames, with the V-JEPA 2 and 2.1 predictors |
| 🤖 **Plan** | actions towards a goal image with V-JEPA 2-AC and H-JEPA, or roll out a future with LeWorldModel |
| 🌐 **Serve** | embeddings, classification and rollouts over HTTP, or call the library from C or Python |

## What the model sees

<img src="docs/assets/feature-maps.jpg" width="100%" alt="A coffee cup and a rocket on its launch pad, each beside its feature map: cup, saucer and table, and rocket, towers and sky, separate into distinct colours">

V-JEPA 2.1 was trained without labels, yet its features separate cup from saucer and rocket from sky. Each square is one image
patch, and similar colours mean similar features. jepa.cpp computed these on a CPU;
[`gen_readme_art.py`](scripts/docs/gen_readme_art.py) redraws them.

## Fast, and faithful to PyTorch

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img src="docs/assets/hero.svg" width="100%" alt="Speed-up of jepa.cpp over PyTorch on a 32-thread CPU, 1.1 to 1.8 times; speed-up of jepa.cpp f16 and PyTorch fp16 over PyTorch fp32 on one GPU; and task accuracy of jepa.cpp beside PyTorch on six benchmarks">
</picture>

On a GPU, jepa.cpp is faster than PyTorch in fp32 but slower than PyTorch in fp16. Measured on a Threadripper 7995WX and an
RTX 4500 Ada; full tables are under [performance](https://aselimc.github.io/jepa.cpp/performance/) and
[accuracy](https://aselimc.github.io/jepa.cpp/accuracy/). Every published model is also compared with its PyTorch original,
[token by token](https://aselimc.github.io/jepa.cpp/parity/).

## Quickstart

**Python**

```bash
pip install cpp_jepa
```

**From source** (CMake 3.16 or newer, Ninja, a C++17 compiler). Linux x86-64 binaries are on the
[releases page](https://github.com/aselimc/jepa.cpp/releases).

```bash
git clone --recursive https://github.com/aselimc/jepa.cpp && cd jepa.cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
scripts/download_models.sh small      # three small models, 290 MB
scripts/download_fixtures.sh          # sample images and videos
```

**Turn an image into a feature vector:**

```bash
build/jepa-embed -m models/gguf/lejepa-vits16-pretrain-in1k-f16.gguf -i tests/fixtures/media/coco_000000000139.jpg --pool cls
```

<details>
<summary><b>More examples:</b> video, action classification, planning, HTTP server, GPU, quantization</summary>

```bash
# video -> feature vector (needs ffmpeg)
build/jepa-embed -m models/gguf/vjepa2_1-vitb-384-f16.gguf --video tests/fixtures/media/archery.mp4 --frames 16 --pool mean

# video -> "what is happening?" (model from: scripts/download_models.sh all)
build/jepa-classify -m models/gguf/vjepa2-vitl-fpc16-256-ssv2-f16.gguf --video tests/fixtures/media/archery.mp4 -k 5

# image + actions -> predicted future, in feature space
build/jepa-worldmodel -m models/gguf/lewm-pusht-f16.gguf --image tests/fixtures/media/coco_000000000139.jpg --random-actions 8

# current image + goal image -> actions (H-JEPA; your own two images)
build/jepa-plan -m models/gguf/ant_hjepa_l3-seed42-f16.gguf --obs now.png --goal goal.png

# HTTP server: POST /v1/embeddings (OpenAI-shaped), /classify, /rollout, /metrics
build/jepa-server -m models/gguf/lejepa-vits16-pretrain-in1k-f16.gguf --workers 4

# NVIDIA GPU: build with CUDA, then add --gpu to any tool
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DJEPA_CUDA=ON && cmake --build build-cuda -j

# half the size again
build/jepa-quantize in-f16.gguf out-q8_0.gguf q8_0
```

</details>

**In your own project:** one C header, [`include/jepa.h`](include/jepa.h), and `find_package(jepa)` after `cmake --install`. See the
[integration guide](https://aselimc.github.io/jepa.cpp/integration/).

<p align="center">
  <a href="docs/ros2.md#demo-solving-tasks-in-simulation"><img src="docs/assets/ros2-demo.webp" width="800" alt="A four-legged robot walks through a maze to the place shown in a goal picture, then a robot arm lifts a cube to match another one"></a><br>
  <sub>H-JEPA reaching goals shown in a picture, in simulation through the ROS 2 planner node. The maze robot also gets its joint state, now and at the goal. Solved examples; planning pauses are cut.</sub>
</p>

**On a robot:** optional [ROS 2 packages](ros2/README.md) publish image features and answer planning requests with proposed actions.

## Models

Ready to download from [**huggingface.co/jepacpp**](https://huggingface.co/jepacpp). Start with **f16**; **q8_0** is about half
the size and safe for pooled features, retrieval and rollouts.

| model | from | params | does | f16 / q8_0 | GGUF | licence |
|---|---|---|---|---|---|---|
| LeJEPA ViT-S/16 | [OK-AI](https://huggingface.co/OK-AI/lejepa-vits16-pretrain-in1k) | 22 M | image features, fast | 42 / 23 MB | [↓](https://huggingface.co/jepacpp/lejepa-vits16-pretrain-in1k-GGUF) | Apache-2.0 |
| LeWorldModel Push-T | [le-wm](https://huggingface.co/quentinll/lewm-pusht) | 18 M | image features + action-conditioned world model | 38 / 23 MB | [↓](https://huggingface.co/jepacpp/lewm-pusht-GGUF) | MIT |
| H-JEPA (31 checkpoints) | [H-JEPA](https://huggingface.co/jepa-world-models/h-jepa) | 11 – 86 M | hierarchical world models with the paper's top-down planner, 1 – 4 levels: AntMaze, FourRoom, Cube, Push-T, DROID | 25 – 217 / 16 – 157 MB | [↓](https://huggingface.co/jepacpp/h-jepa-GGUF) | MIT |
| V-JEPA 2.1 ViT-B/16 @384 | [Meta FAIR](https://github.com/facebookresearch/vjepa2) | 110 M | image *and* video features + predictor | 210 / 113 MB | [↓](https://huggingface.co/jepacpp/vjepa2_1-vitb-384-GGUF) | MIT |
| LeVJEPA ViT-L/16 | [galilai](https://huggingface.co/galilai-group/LeVJEPA-VideoMix-Large) | 303 M | video features, block-causal attention | 579 / 310 MB | [↓](https://huggingface.co/jepacpp/levjepa-vitl16-GGUF) | CC-BY-NC-4.0 |
| V-JEPA 2 ViT-L/16 | [Meta FAIR](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) | 326 M | video features (16–64 frames) + masked predictor | 623 / 333 MB | [↓](https://huggingface.co/jepacpp/vjepa2-vitl-fpc64-256-GGUF) | MIT |
| V-JEPA 2 ViT-L SSv2 | [Meta FAIR](https://huggingface.co/facebook/vjepa2-vitl-fpc16-256-ssv2) | 375 M | video action classification, 174 classes | 717 / 383 MB | [↓](https://huggingface.co/jepacpp/vjepa2-vitl-fpc16-256-ssv2-GGUF) | MIT |
| I-JEPA ViT-H/14 | [Meta FAIR](https://huggingface.co/facebook/ijepa_vith14_1k) | 631 M | image features | 1.2 / 0.64 GB | [↓](https://huggingface.co/jepacpp/ijepa_vith14_1k-GGUF) | CC-BY-NC-4.0 |
| V-JEPA 2 ViT-g/16 | [Meta FAIR](https://huggingface.co/facebook/vjepa2-vitg-fpc64-256) | 1.03 B | video features (16–64 frames) + masked predictor | 2.0 / 1.1 GB | [↓](https://huggingface.co/jepacpp/vjepa2-vitg-fpc64-256-GGUF) | Apache-2.0 |
| V-JEPA 2-AC ViT-g | [Meta FAIR](https://github.com/facebookresearch/vjepa2) | 1.32 B | action-conditioned world model + CEM planner | 2.5 / 1.3 GB | [↓](https://huggingface.co/jepacpp/vjepa2-ac-vitg-GGUF) | MIT |

The converter also reads V-JEPA 2.1 ViT-L / g / G, V-JEPA 2 ViT-H and ViT-g @384, LeVJEPA 1.5, LeVLJEPA, VISReg, LeJEPA ViT-B and
more LeWorldModel environments. [Models and papers](https://aselimc.github.io/jepa.cpp/papers/) lists how each was checked and its
licence. A new checkpoint of a known family usually needs no C++ change.

## Learn more

| | |
|---|---|
| [Getting started](https://aselimc.github.io/jepa.cpp/getting-started/) | build, download or convert, one worked example per tool, licences |
| [Performance](https://aselimc.github.io/jepa.cpp/performance/) · [Accuracy](https://aselimc.github.io/jepa.cpp/accuracy/) | every measured number: CPU, GPU, batching, quantization, real-task accuracy |
| [Integration](https://aselimc.github.io/jepa.cpp/integration/) · [Models and papers](https://aselimc.github.io/jepa.cpp/papers/) | using the library from another project; supported models, candidates, further reading |
| [Architecture](https://aselimc.github.io/jepa.cpp/architecture/) | the shared ViT graph, 3-D RoPE, preprocessing, the family matrix, GPU notes |
| [C API](https://aselimc.github.io/jepa.cpp/api/) · [Serving](https://aselimc.github.io/jepa.cpp/serving/) · [GGUF schema](https://aselimc.github.io/jepa.cpp/gguf-schema/) | the header, the HTTP server, what a file carries |
| [Parity](https://aselimc.github.io/jepa.cpp/parity/) | how correctness is tested: golden dumps, per-token thresholds, 19 ctest suites |

## Contributing and citing

[CONTRIBUTING.md](CONTRIBUTING.md) covers building, testing and adding a model; [SECURITY.md](SECURITY.md) how to
report a vulnerability. To cite jepa.cpp use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository"), together with
the paper of the model you ran.

## Credits and licence

Built on [ggml](https://github.com/ggml-org/ggml). Models by **Meta FAIR** (I-JEPA, V-JEPA 2 / 2.1 / 2-AC),
**Balestriero & LeCun / OK-AI** (LeJEPA), **galilai** (LeVJEPA) and **le-wm** (LeWorldModel).

Code is **MIT**. Converted GGUFs keep their checkpoint's licence, carried inside the file; note that
I-JEPA and LeVJEPA are **CC-BY-NC-4.0, non-commercial**.
