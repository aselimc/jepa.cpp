# scripts

Run everything from the repository root. Each script's `--help` is its reference.

| path | what is in it |
|---|---|
| `convert.py`, `jepa_convert/` | checkpoint to GGUF, one module per family ([README](jepa_convert/README.md)) |
| `download_models.sh`, `download_fixtures.sh`, `download_datasets.sh` | published GGUFs or source checkpoints, golden dumps and media, benchmark datasets |
| `parity/` | golden dumps from the reference code, array comparison, V-JEPA 2.1 parity on random weights, the fuzz corpus |
| `bench/` | latency, serving and task-accuracy sweeps, the PyTorch and TensorRT baselines, profiling |
| `docs/` | the generators behind `docs/api.md`, the benchmark and accuracy tables and the figures; `--check` is the CI gate |
| `release/` | binary packaging and the Hugging Face publisher |

`HF_TOKEN` is read from the environment or from `.env` (copy `.env.example`). Only uploading needs one.
