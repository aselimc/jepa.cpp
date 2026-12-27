#!/usr/bin/env python3
"""Write jepa_demo/data/*.npz from the evaluation tasks of the H-JEPA release (300 MB of downloads).

The packages ship the result. Needs torch and scikit-learn: the release stores its tasks as Python pickles, which run
code when loaded. So the download is pinned to one revision and checked against its hash first.

    python make_tasks.py            # write the files
    python make_tasks.py --check    # compare with the files that are there
"""
import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://huggingface.co/datasets/jepa-world-models/h-jepa/resolve/cc05cb8d2aaf9aec0d5364d073c6369ff760b60b/eval_trajs/"
FILES = {
    "cube": ("ogbench/goal_offset_20_pickup_val.pt", "8880d7d72f0d044dcc3df0deab162f2488ff603a4cb01d472c5272d80a01a5e7"),
    "ant": ("ant/expert_grid_d3_n50.pt", "72325de082844e0fb85459ae970c2197dd9030edb1bab3891be9a18d465f4362"),
}
DATA = Path(__file__).resolve().parent.parent / "jepa_demo" / "data"


def fetch(name, cache):
    path, digest = FILES[name]
    file = cache / Path(path).name
    if not file.exists():
        print("get", path, flush=True)
        part = file.with_suffix(".part")
        urllib.request.urlretrieve(URL + path, part)
        part.rename(file)
    with file.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise SystemExit(f"{file} is not the expected file")
    return file


def load(name, cache):
    import torch
    return torch.load(fetch(name, cache), weights_only=False, map_location="cpu")["data"]


def column(episodes, key, at):
    return np.stack([np.asarray(e[key][at]) for e in episodes])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "jepa_demo")
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    cube, ant = load("cube", a.cache), load("ant", a.cache)
    made = {
        "cube": dict(qpos=column(cube, "qpos", 0), qvel=column(cube, "qvel", 0), goal_qpos=column(cube, "qpos", -1),
                     target_pos=column(cube, "privileged_block_0_pos", -1)),
        "ant": dict(start_xy=column(ant, "xy", 0), goal_xy=column(ant, "goal_xy", -1)),
    }
    for name, arrays in made.items():
        file = DATA / f"{name}.npz"
        if a.check:
            old = np.load(file)
            if set(old) != set(arrays) or any(not np.array_equal(old[k], v) for k, v in arrays.items()):
                raise SystemExit(f"{file} differs")
            print("same:", file)
        else:
            np.savez_compressed(file, **arrays)
            print("wrote", file)


if __name__ == "__main__":
    main()
