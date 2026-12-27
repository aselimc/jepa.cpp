#!/usr/bin/env python3
"""Draw the README banner and the feature-map strip from what the engine computes.

The colours are the first three principal components of V-JEPA 2.1 ViT-B's patch tokens, run by jepa.cpp
(f16, CPU) at 768x768, so 48x48 tokens. Each photo has its own components: a colour groups similar tokens
within one picture and means nothing across pictures.

    pip install ./python pillow scikit-image pooch
    python scripts/docs/gen_readme_art.py --model models/gguf/vjepa2_1-vitb-384-f16.gguf

Writes docs/assets/banner.svg, banner-dark.svg and feature-maps.jpg. The photos come from scikit-image's data
module: chelsea (CC0, Stefan van der Walt), coffee (CC0, Rachel Michetti), rocket (public domain, SpaceX). Needs a
model, so CI does not check the output.
"""
from __future__ import annotations

import argparse
import base64
import io
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_hero_figure import ASSETS, FONT, THEMES  # noqa: E402

RUN, TILE = 768, 420


def photo_and_map(model, name: str):
    from PIL import Image
    from skimage import data

    im = Image.fromarray(getattr(data, name)()).convert("RGB")
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((RUN, RUN), Image.BICUBIC)
    x = (np.asarray(im, np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    f = model.encode(x.transpose(2, 0, 1)[:, None].astype(np.float32))
    f = f - f.mean(0)
    _, _, v = np.linalg.svd(f, full_matrices=False)
    p = f @ v[:3].T
    p *= np.sign((p ** 3).sum(0))   # the sign of a component is arbitrary; fix it
    p = 1 / (1 + np.exp(-1.6 * p / p.std(0)))
    g = round(len(p) ** 0.5)
    m = Image.fromarray((p.reshape(g, g, 3) * 255).astype(np.uint8))
    return im.resize((TILE, TILE), Image.LANCZOS), m.resize((TILE, TILE), Image.NEAREST)


def data_uri(im) -> str:
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=86, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def banner(t: dict, photo: str, fmap: str) -> str:
    def text(x, y, s, size, fill, weight=400):
        return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{t[fill]}">{s}</text>'

    pills, x = [], 56
    for label, w in (("CPU + CUDA", 136), ("C API", 82), ("Python", 90), ("HTTP", 76), ("GGUF", 80)):
        pills.append(f'<rect x="{x}" y="276" width="{w}" height="38" rx="19" fill="none" stroke="{t["line"]}" stroke-width="1.5"/>'
                     f'<text x="{x + w / 2:g}" y="301" font-size="17" text-anchor="middle" fill="{t["muted"]}">{label}</text>')
        x += w + 10
    return f'''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 1200 380" width="1200" height="380" role="img" font-family="{FONT}">
<title>jepa.cpp: JEPA vision and world models in plain C/C++. Right: a photo of a cat, and the features V-JEPA 2.1 computes for it.</title>
<defs><clipPath id="c"><rect x="616" y="38" width="560" height="280" rx="16"/></clipPath></defs>
<rect width="1200" height="380" rx="20" fill="{t["card"]}"/>
{text(54, 128, f'jepa<tspan fill="{t["cpp"]}">.cpp</tspan>', 82, "ink", 800)}
{text(56, 188, "See, predict and plan with JEPA models.", 27, "ink", 600)}
{text(56, 226, "Plain C/C++. One binary, one model file.", 22, "muted")}
{"".join(pills)}
<g clip-path="url(#c)"><image x="616" y="38" width="280" height="280" xlink:href="{photo}"/><image x="896" y="38" width="280" height="280" xlink:href="{fmap}"/></g>
<text x="756" y="347" font-size="16" text-anchor="middle" fill="{t["muted"]}">what you give it</text>
<text x="1036" y="347" font-size="16" text-anchor="middle" fill="{t["muted"]}">what the model sees</text>
</svg>
'''


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="a V-JEPA 2.1 GGUF")
    a = ap.parse_args()
    import jepa_cpp
    from PIL import Image

    with jepa_cpp.Model(a.model) as model:
        cat, *rest = [photo_and_map(model, n) for n in ("chelsea", "coffee", "rocket")]
    for name, theme in (("banner.svg", "hero.svg"), ("banner-dark.svg", "hero-dark.svg")):
        (ASSETS / name).write_text(banner(THEMES[theme], *map(data_uri, cat)), encoding="utf-8")
    tiles = [t for pair in rest for t in pair]
    strip = Image.new("RGB", (len(tiles) * TILE, TILE))
    for i, tile in enumerate(tiles):
        strip.paste(tile, (i * TILE, 0))
    strip.save(ASSETS / "feature-maps.jpg", quality=86, optimize=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
