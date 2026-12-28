#!/usr/bin/env python3
"""Generate docs/assets/hero.svg and hero-dark.svg — the results figure README.md leads with.

Three panels, one claim each, every value read from a committed artifact:

    speed on a CPU      jepa.cpp f16 against PyTorch f32, both at 32 threads, per image or clip
                        (tests/results/benchmarks.json; only the rows whose PyTorch baseline
                        measures the same work, `pytorch_comparable`)
    speed on a GPU      jepa.cpp CUDA f16 and PyTorch fp16 against PyTorch fp32 on one card
                        (tests/results/benchmarks-gpu.json, rows + pytorch_gpu)
    accuracy            jepa.cpp f16 against PyTorch f32 on real tasks: Imagenette k-NN,
                        UCF-101 k-NN and the full Something-Something-v2 validation split
                        (tests/results/accuracy-{image,video,ssv2}.json)

    python scripts/docs/gen_hero_figure.py            # writes both files
    python scripts/docs/gen_hero_figure.py --check    # exit 1 if either is stale

The SVG is written directly, with the reader's system font, so the output does not depend on a plotting
library's version. A missing artifact drops the panel it feeds, with a warning on stderr.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from xml.sax.saxutils import escape

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_results_figure as R  # noqa: E402  pretty names and the warn() helper live there

ROOT = R.ROOT
RESULTS = ROOT / "tests" / "results"
ASSETS = ROOT / "docs" / "assets"
CPU_THREADS = 32
W = 1200
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"
# jepa.cpp is the one coloured series, PyTorch is neutral; both are also named where they are drawn
THEMES = {
    "hero.svg": dict(page="#ffffff", card="#f6f8fa", line="#d1d9e0", ink="#1f2328", muted="#59636e", cpp="#257de0", torch="#a3acb7"),
    "hero-dark.svg": dict(page="#0d1117", card="#151b23", line="#3d444d", ink="#f0f6fc", muted="#9198a1", cpp="#338ced", torch="#6e7681"),
}

# The workloads the CPU panel walks, left to right.  Display names only: the numbers come from the
# artifact, and a workload whose rows are missing is dropped from the axis.
CPU_WORK = [
    ("lewm-pusht",                  1,  "LeWM · image"),
    ("lejepa-vits16-pretrain-in1k", 1,  "LeJEPA S · image"),
    ("vjepa2_1-vitb-384",           1,  "V-JEPA 2.1 B · image"),
    ("ijepa_vith14_1k",             1,  "I-JEPA H · image"),
    ("vjepa2_1-vitb-384",           16, "V-JEPA 2.1 B · 16 frames"),
    ("levjepa-vitl16",              16, "LeVJEPA L · 16 frames"),
]
GPU_WORK = [
    ("ijepa_vith14_1k",      1,  "I-JEPA H · image"),
    ("vjepa2-vitl-fpc64-256", 16, "V-JEPA 2 L · 16 frames"),
    ("levjepa-vitl16",       16, "LeVJEPA L · 16 frames"),
    ("vjepa2-vitl-fpc64-256", 64, "V-JEPA 2 L · 64 frames"),
]


def load(name: str):
    path = RESULTS / name
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as e:
        R.warn(f"{path.relative_to(ROOT)}: {e} — its panel is dropped")
        return None


# --- CPU ------------------------------------------------------------------------------------------
def cpu_series(bench: dict) -> list[tuple[str, float, float]]:
    """(label, jepa.cpp f16 ms, PyTorch f32 ms) per workload, both at CPU_THREADS threads."""
    out = []
    for model, frames, label in CPU_WORK:
        rows = [r for r in bench["rows"]
                if r["model"] == model and r["frames"] == frames and r["ftype"] == "f16"
                and r["threads"] == CPU_THREADS and r["batch"] == 1 and r["mode"] == "encoder"]
        if not rows:
            R.warn(f"benchmarks.json: no f16 {CPU_THREADS}-thread row for {model} {frames}f")
            continue
        r = min(rows, key=lambda x: x["ms_mean"])
        if not r.get("pytorch_comparable") or not r.get("pytorch_ms"):
            R.warn(f"benchmarks.json: {model} {frames}f has no comparable PyTorch baseline")
            continue
        out.append((label, r["ms_mean"], r["pytorch_ms"]))
    return out


# --- GPU ------------------------------------------------------------------------------------------
def gpu_series(bench_gpu: dict) -> list[tuple[str, float, float | None, float | None]]:
    """(label, jepa.cpp CUDA f16 ms, PyTorch fp16 ms, PyTorch fp32 ms) per workload, batch 1."""
    torch = {}
    for r in bench_gpu.get("pytorch_gpu", {}).get("rows", []):
        torch[(r["model"], r["frames"], r["precision"])] = r["ms_mean"]
    out = []
    for model, frames, label in GPU_WORK:
        rows = [r for r in bench_gpu["rows"]
                if r["model"] == model and r["frames"] == frames and r["ftype"] == "f16"
                and r["batch"] == 1 and r["mode"] == "encoder" and r.get("gpu")]
        if not rows:
            R.warn(f"benchmarks-gpu.json: no f16 row for {model} {frames}f")
            continue
        # The row at the family's shipped accumulation precision — f16 for hfvit (LeJEPA) and
        # levjepa, f32 for the rest (jepa_gpu_prec_f32_default in src/core/context.cpp) — so the panel
        # shows what a caller gets with no flag; the best session wins where several were measured.
        prec = "f16" if rows[0]["family"] in ("hfvit", "levjepa") else "f32"
        at_default = [r for r in rows if r.get("gpu_prec") == prec] or rows
        r = min(at_default, key=lambda x: x["ms_mean"])
        out.append((label, r["ms_mean"], torch.get((model, frames, "fp16")),
                    torch.get((model, frames, "fp32"))))
    return out


# --- accuracy -------------------------------------------------------------------------------------
def accuracy_series(acc_img, acc_vid, acc_ssv2) -> list[tuple[str, str, float, float]]:
    """(model, task, PyTorch %, jepa.cpp f16 %) — one row per real-task check that has both sides."""
    out = []
    if acc_img:
        best = {}   # (model) -> best PyTorch row by feature, and its jepa.cpp f16 twin
        for r in acc_img["rows"]:
            key = (r["model"], r["feature"], r["gallery"])
            best.setdefault(key, {})[(r["backend"], r["dtype"])] = r["knn_top1"]
        per_model = {}   # the protocol with the strongest PyTorch baseline speaks for the model
        for (model, feature, gallery), by in sorted(best.items()):
            pt, cpp = by.get(("pytorch", "f32")), by.get(("jepa.cpp", "f16"))
            if pt is None or cpp is None or pt < R.MIN_BASELINE_TOP1:
                continue
            if model not in per_model or pt > per_model[model][0]:
                per_model[model] = (pt, cpp)
        for model, (pt, cpp) in per_model.items():
            out.append((R.pretty(model), "Imagenette k-NN", 100 * pt, 100 * cpp))
    if acc_vid:
        for model, m in acc_vid["models"].items():
            b = m["backends"]
            if "torch" not in b or "f16" not in b:
                continue
            split = "val+test"
            out.append((R.pretty(model), "UCF-101 k-NN",
                        100 * b["torch"]["splits"][split]["knn_top1"],
                        100 * b["f16"]["splits"][split]["knn_top1"]))
    if acc_ssv2:
        runs = {r["tag"]: r for r in acc_ssv2["runs"]}
        pt = next((r for t, r in runs.items() if t.startswith("torch") and r["scope"] == "full"), None)
        cpp = next((r for t, r in runs.items()
                    if t.startswith("cpp") and r["dtype"] == "f16" and r["scope"] == "full"), None)
        if pt and cpp:
            out.append(("V-JEPA 2 ViT-L SSv2", f"SSv2 top-1",
                        100 * pt["top1"], 100 * cpp["top1"]))
    return out


# --- drawing --------------------------------------------------------------------------------------
class Svg:
    def __init__(self, theme: dict) -> None:
        self.t, self.out = theme, []

    def text(self, x, y, s, size=17, fill="ink", weight=400, anchor="start") -> None:
        self.out.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" fill="{self.t[fill]}" '
                        f'text-anchor="{anchor}">{escape(s)}</text>')

    def card(self, x, y, w, h) -> None:
        self.out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{self.t["card"]}"/>')

    def bar(self, x, y, w, h, fill) -> None:   # square on the baseline, rounded at the data end
        r = min(4, w / 2)
        self.out.append(f'<path d="M{x:g} {y:g}h{w - r:.1f}q{r:g} 0 {r:g} {r:g}v{h - 2 * r:g}q0 {r:g} {-r:g} {r:g}h{-(w - r):.1f}z" '
                        f'fill="{self.t[fill]}"/>')

    def vline(self, x, y1, y2) -> None:
        self.out.append(f'<path d="M{x:.1f} {y1:g}V{y2:g}" stroke="{self.t["muted"]}" stroke-width="1.5" stroke-dasharray="4 4"/>')

    def document(self, h: int, title: str) -> str:
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" role="img" '
                f'font-family="{FONT}">\n<title>{escape(title)}</title>\n'
                f'<rect width="{W}" height="{h}" fill="{self.t["page"]}"/>\n' + "\n".join(self.out) + "\n</svg>\n")


def fmt_ms(v: float) -> str:
    return f"{v / 1000:.2f} s" if v >= 1000 else f"{v:.0f} ms" if v >= 100 else f"{v:.1f} ms"


def cpu_card(s: Svg, rows, x, y, w, h) -> None:
    s.card(x, y, w, h)
    s.text(x + 28, y + 44, "Faster than PyTorch on a CPU", 24, weight=700)
    s.text(x + 28, y + 71, f"Speed-up per image or clip · f16 vs PyTorch f32 · {CPU_THREADS} threads", 16, "muted")
    x0, top, step = x + 222, y + 118, (h - 140) / len(rows)
    scale = (w - 222 - 226) / max(pt / cpp for _, cpp, pt in rows)
    for i, (label, cpp, pt) in enumerate(rows):
        yy, sp = top + i * step, pt / cpp
        s.text(x0 - 14, yy + 20, label, 16, anchor="end")
        s.bar(x0, yy, sp * scale, 28, "cpp")
        s.text(x0 + sp * scale + 10, yy + 21, f"{sp:.1f}×", 19, weight=700)
        s.text(x + w - 24, yy + 20, f"{fmt_ms(pt)} → {fmt_ms(cpp)}", 15, "muted", anchor="end")
    s.vline(x0 + scale, top - 8, y + h - 20)
    s.text(x0 + scale, top - 14, "PyTorch = 1×", 14, "muted", anchor="middle")


def gpu_card(s: Svg, rows, x, y, w, h) -> None:
    rows = [r for r in rows if r[2] and r[3]]
    s.card(x, y, w, h)
    s.text(x + 28, y + 44, "On a GPU", 24, weight=700)
    s.text(x + 28, y + 71, "Speed-up over PyTorch fp32 · RTX 4500 Ada", 16, "muted")
    ly = y + 98
    for lx, fill, name in ((x + 28, "cpp", "jepa.cpp f16"), (x + 168, "torch", "PyTorch fp16")):
        s.out.append(f'<rect x="{lx}" y="{ly - 11}" width="12" height="12" rx="3" fill="{s.t[fill]}"/>')
        s.text(lx + 19, ly, name, 15, "muted")
    x0, top, step = x + 28, y + 124, (h - 140) / len(rows)
    scale = (w - 56 - 60) / max(p32 / min(cpp, p16) for _, cpp, p16, p32 in rows)
    for i, (label, cpp, p16, p32) in enumerate(rows):
        yy = top + i * step
        s.text(x0, yy + 12, label, 15)
        for k, (v, fill) in enumerate(((cpp, "cpp"), (p16, "torch"))):
            s.bar(x0, yy + 20 + k * 18, p32 / v * scale, 16, fill)
            s.text(x0 + p32 / v * scale + 8, yy + 33 + k * 18, f"{p32 / v:.1f}×", 15, weight=700 if k == 0 else 400)


def accuracy_card(s: Svg, rows, x, y, w, h) -> None:
    s.card(x, y, w, h)
    s.text(x + 28, y + 44, "Accuracy holds on real tasks", 24, weight=700)
    s.text(x + 28, y + 71, "jepa.cpp f16, with PyTorch f32 below it", 16, "muted")
    step = (w - 56) / len(rows)
    for i, (model, task, pt, cpp) in enumerate(rows):
        xx = x + 28 + i * step
        s.text(xx, y + 126, f"{cpp:.1f}%", 34, weight=700)
        s.text(xx, y + 151, f"PyTorch {pt:.1f}%", 16, "muted")
        s.text(xx, y + 184, model, 15, weight=600)
        s.text(xx, y + 205, task, 15, "muted")


def render(theme: dict, cpu, gpu, acc) -> str:
    s, y, said = Svg(theme), 0, []
    if cpu or gpu:
        h = 420
        if cpu:
            cpu_card(s, cpu, 0, y, 760 if gpu else W, h)
            said.append("CPU speed-up over PyTorch: " + ", ".join(f"{n} {p / c:.1f}x" for n, c, p in cpu))
        if gpu:
            gpu_card(s, gpu, 780 if cpu else 0, y, 420 if cpu else W, h)
        y += h + 20
    if acc:
        accuracy_card(s, acc, 0, y, W, 230)
        said.append("Accuracy, PyTorch to jepa.cpp: " + ", ".join(f"{m} {t} {p:.1f}% to {c:.1f}%" for m, t, p, c in acc))
        y += 250
    return s.document(y - 20, ". ".join(said))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if a committed file differs from a fresh one")
    a = ap.parse_args()
    bench, bench_gpu = load("benchmarks.json"), load("benchmarks-gpu.json")
    cpu = cpu_series(bench) if bench else []
    gpu = gpu_series(bench_gpu) if bench_gpu else []
    acc = accuracy_series(load("accuracy-image.json"), load("accuracy-video.json"), load("accuracy-ssv2.json"))
    if not (cpu or gpu or acc):
        sys.exit("no artifact could be read; nothing to draw")
    stale = False
    for name, theme in THEMES.items():
        path, new = ASSETS / name, render(theme, cpu, gpu, acc)
        if not a.check:
            path.write_text(new, encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT)}")
        elif not path.exists() or path.read_text(encoding="utf-8") != new:
            print(f"{path.relative_to(ROOT)} is stale: run scripts/docs/gen_hero_figure.py", file=sys.stderr)
            stale = True
        else:
            print(f"{path.relative_to(ROOT)} is up to date")
    return int(stale)


if __name__ == "__main__":
    sys.exit(main())
