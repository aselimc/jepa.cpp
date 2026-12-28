#!/usr/bin/env python3
"""Generate docs/assets/speedups.svg: how much faster one version of jepa.cpp is than another.

    python scripts/docs/gen_speedup_figure.py            # from tests/results/speedups.json
    python scripts/docs/gen_speedup_figure.py --check    # exit 1 if the committed file is stale

scripts/bench/bench_compare.py writes the artifact. It times the two builds in alternation, so a speed-up is
computed per round, from two runs next to each other in time: the bar is the median over the rounds, the
line through its end the smallest and largest. A row with a `left_out` field, added by hand with the reason
its numbers cannot be trusted, is not drawn. Needs the matplotlib that gen_results_figure.py pins.
"""
import argparse
import json
import pathlib
import statistics
import sys
import tempfile

import gen_results_figure as R
import matplotlib
import matplotlib.pyplot as plt

ARTIFACT = R.ROOT / "tests" / "results" / "speedups.json"
OUT_SVG = R.ROOT / "docs" / "assets" / "speedups.svg"


def build_figure(doc: dict):
    rows = [r for r in doc["rows"] if "left_out" not in r]
    fig = plt.figure(figsize=(8.6, 0.46 * len(rows) + 1.45), dpi=100)
    fig.patch.set_facecolor(R.PAGE)
    ax = fig.add_axes((0.245, 0.27, 0.735, 0.56))
    R.style_axes(ax, xgrid=True)
    top = 0.0
    for y, row in enumerate(rows):
        ratios = [b / a for b, a in zip(row["before_ms"], row["after_ms"])]
        mid = statistics.median(ratios)
        ax.barh(y, mid, height=0.5, color=R.C_CPP_CPU, zorder=2)
        ax.plot([min(ratios), max(ratios)], [y, y], color=R.INK, lw=1.2, zorder=3, solid_capstyle="butt")
        ax.annotate(f"{mid:.2f}×", (max(ratios), y), xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=9.5, fontweight="bold", color=R.INK)
        top = max(top, max(ratios))
    ax.axvline(1.0, color=R.INK, lw=1.0, zorder=4)
    ax.set_yticks(range(len(rows)), [r["label"] for r in rows], fontsize=9)
    ax.tick_params(axis="y", length=0, labelcolor=R.INK)
    ax.invert_yaxis()
    ax.set_xlim(0, top * 1.12)
    ax.set_xlabel("speed-up over the version before (1 = as fast as before)", fontsize=8.6, color=R.MUTED)
    fig.text(0.008, 0.93, "CPU time before and after the vectorised GELU and the rollout's key/value cache",
             fontsize=10.5, fontweight="bold", color=R.INK, va="center")
    fig.text(0.008, 0.02, f"{doc['cpu']}, {doc['threads']} threads, f16  ·  {doc['before_commit']} → {doc['after_commit']}"
             f"  ·  {doc['date']}", fontsize=7.2, color=R.MUTED, va="bottom")
    return fig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--png", type=pathlib.Path, help="also write a PNG here, to look at")
    ap.add_argument("--check", action="store_true", help="exit 1 if the committed file differs from a fresh one")
    a = ap.parse_args()
    matplotlib.rcdefaults()
    matplotlib.rcParams.update({"svg.hashsalt": "jepa.cpp-speedups", "svg.fonttype": "path",
                                "font.family": "DejaVu Sans", "text.color": R.INK})
    fig = build_figure(json.loads(ARTIFACT.read_text()))
    if a.png:
        fig.savefig(a.png, dpi=200, facecolor=R.PAGE)
    with tempfile.TemporaryDirectory() as tmp:
        fresh = pathlib.Path(tmp) / "speedups.svg"
        fig.savefig(fresh, format="svg", facecolor=R.PAGE, metadata={"Date": None, "Creator": "scripts/docs/gen_speedup_figure.py"})
        new = fresh.read_bytes()
    if a.check:
        if not OUT_SVG.exists() or OUT_SVG.read_bytes() != new:
            print(f"stale: {OUT_SVG} — run scripts/docs/gen_speedup_figure.py", file=sys.stderr)
            return 1
        print(f"{OUT_SVG} is up to date")
        return 0
    OUT_SVG.write_bytes(new)
    print(f"wrote {OUT_SVG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
