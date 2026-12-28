#!/usr/bin/env python3
"""Time two builds of jepa-bench against each other on the CPU and write tests/results/speedups.json.

    python scripts/bench/bench_compare.py --before OLD_BUILD_DIR --before-commit SHA \\
                                          --after build --after-commit SHA --threads 32

The two builds alternate, and swap who goes first every round, so a machine that slows down or speeds up
during the run does not favour either. Run it on an idle machine. scripts/docs/gen_speedup_figure.py
draws the result.
"""
import argparse
import datetime
import json
import os
import pathlib
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
# label, GGUF, jepa-bench arguments, rounds, measured runs per round, warmup runs per round
CASES = [
    ("LeJEPA ViT-S/16, image", "lejepa-vits16-pretrain-in1k-f16", [], 15, 10, 1),
    ("LeWM ViT-Ti/14, image", "lewm-pusht-f16", [], 15, 10, 1),
    ("V-JEPA 2.1 ViT-B/384, image", "vjepa2_1-vitb-384-f16", ["--frames", "1"], 15, 3, 1),
    ("V-JEPA 2 ViT-L, 16 frames", "vjepa2-vitl-fpc64-256-f16", ["--frames", "16"], 7, 1, 0),
    ("LeVJEPA ViT-L/16, 16 frames", "levjepa-vitl16-f16", ["--frames", "16"], 7, 1, 0),
    ("V-JEPA 2-AC rollout, 2 steps", "vjepa2-ac-vitg-f16", ["--mode", "ac-rollout", "--batch", "4", "--steps", "2"], 5, 1, 0),
    ("V-JEPA 2-AC rollout, 4 steps", "vjepa2-ac-vitg-f16", ["--mode", "ac-rollout", "--batch", "4", "--steps", "4"], 5, 1, 0),
]


def run(build: pathlib.Path, gguf: pathlib.Path, args: list, threads: int, repeat: int, warmup: int) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "run.json"
        subprocess.run([build / "jepa-bench", "-m", gguf, *args, "--threads", str(threads), "--repeat", str(repeat),
                        "--warmup", str(warmup), "--json", out], check=True, capture_output=True)
        return json.loads(out.read_text())["runs"][0]["ms_min"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--before", type=pathlib.Path, required=True, help="build directory of the old version")
    ap.add_argument("--after", type=pathlib.Path, required=True, help="build directory of the new version")
    ap.add_argument("--before-commit", required=True)
    ap.add_argument("--after-commit", required=True)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--models", type=pathlib.Path, default=ROOT / "models" / "gguf")
    ap.add_argument("-o", "--out", type=pathlib.Path, default=ROOT / "tests" / "results" / "speedups.json")
    a = ap.parse_args()

    rows = []
    for label, name, args, rounds, repeat, warmup in CASES:
        gguf = a.models / f"{name}.gguf"
        if not gguf.exists():
            print(f"skip {label}: no {gguf}")
            continue
        ms = {"before": [], "after": []}
        for i in range(rounds):
            for side in ("before", "after") if i % 2 == 0 else ("after", "before"):
                ms[side].append(run(getattr(a, side), gguf, args, a.threads, repeat, warmup))
        rows.append({"label": label, "model": name, "args": args, "before_ms": ms["before"], "after_ms": ms["after"]})
        print(label, ms, flush=True)

    cpu = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name"))
    doc = {"task": "CPU time of two versions of jepa.cpp, scripts/bench/bench_compare.py; ms is per item, or per rollout step",
           "date": datetime.date.today().isoformat(), "cpu": cpu, "threads": a.threads,
           "before_commit": a.before_commit, "after_commit": a.after_commit, "rows": rows}
    a.out.write_text(json.dumps(doc, indent=1) + "\n")


if __name__ == "__main__":
    main()
