#!/usr/bin/env python3
r"""Parity of the V-JEPA 2.1 graph against Meta's own code, without downloading a checkpoint.

The released ViT-L, ViT-g and ViT-G are 5 to 30 GB downloads, which no hosted CI runner should fetch
to find out that a graph is wired correctly. This script instantiates Meta's model classes at a
small width with random weights, saves them in the layout of the released pickles, converts that
file with the real converter, and compares the engine with PyTorch on the same input. Everything
that distinguishes the sizes structurally is kept: the depths (which select the hierarchical
layers), the number of levels the predictor reads, its depth, and the state-dict names.

With `--checkpoint FILE --variants SIZE` the same comparison runs on a released .pt, at full width. That is
the check to run on a machine with the disk and memory for it (ViT-G: 30 GB and about 12 GB).

What the default mode cannot show is anything about the trained weights: precision at their magnitudes, or the
published files' own metadata. docs/parity.md keeps the two kinds of evidence apart.

    git clone https://github.com/facebookresearch/vjepa2 tmp/vjepa2-src
    pip install ./python torch gguf timm einops
    python scripts/parity/synthetic_parity.py --vjepa2-src tmp/vjepa2-src
    python scripts/parity/synthetic_parity.py --vjepa2-src tmp/vjepa2-src \
        --variants vitl --checkpoint models/vjepa2_1/vjepa2_1_vitl_dist_vitG_384.pt
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

# depth, predictor depth and the number of levels the predictor reads, as src/hub/backbones.py
# builds them; width and image size are reduced. head_dim stays 64 (encoder) and 32 (predictor).
VARIANTS = {
    "vitb": dict(depth=12, pred_depth=12, n_levels=1, teacher_dim=96, encoder_key="ema_encoder"),
    "vitl": dict(depth=24, pred_depth=12, n_levels=1, teacher_dim=96, encoder_key="ema_encoder"),
    "vitg": dict(depth=40, pred_depth=24, n_levels=4, teacher_dim=None, encoder_key="target_encoder"),
    "vitG": dict(depth=48, pred_depth=24, n_levels=4, teacher_dim=None, encoder_key="target_encoder"),
}
WIDTH, HEADS = 128, 2
IMG, PATCH, FRAMES = 96, 16, 4
MIN_COS, MAX_REL = 0.9999, 2e-3  # the f32 bars of docs/parity.md


def build(cfg: dict, seed: int):
    """Meta's encoder and predictor with every parameter drawn at random."""
    import torch
    from app.vjepa_2_1.models.predictor import vit_predictor
    from app.vjepa_2_1.models.vision_transformer import VisionTransformer

    torch.manual_seed(seed)
    common = dict(img_size=(IMG, IMG), patch_size=PATCH, num_frames=FRAMES, tubelet_size=2, use_rope=True,
                  img_temporal_dim_size=1)
    enc = VisionTransformer(embed_dim=WIDTH, depth=cfg["depth"], num_heads=HEADS, mlp_ratio=4, qkv_bias=True,
                            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), interpolate_rope=True, **common)
    pred = vit_predictor(embed_dim=WIDTH, predictor_embed_dim=384, depth=cfg["pred_depth"], num_heads=12,
                         use_mask_tokens=True, num_mask_tokens=8, return_all_tokens=True,
                         teacher_embed_dim=cfg["teacher_dim"], n_output_distillation=cfg["n_levels"], **common)
    with torch.no_grad():
        # Meta initialises these to zero, one or 1e-6, where swapping two of them would go unnoticed
        for name, p in [*enc.named_parameters(), *pred.named_parameters()]:
            if "mod_embed" in name or "mask_tokens" in name:
                p.normal_(std=0.5)
            elif "norm" in name:
                p.add_(torch.randn_like(p) * 0.2)
    return enc.eval(), pred.eval()


def save(enc, pred, encoder_key: str, path: Path) -> None:
    """The released pickles' layout, with a decoy student encoder the converter must not pick."""
    import torch

    def prefixed(sd, prefix):
        return {prefix + k: v.clone() for k, v in sd.items()}

    decoy = {k: torch.zeros_like(v) for k, v in prefixed(enc.state_dict(), "module.backbone.").items()}
    torch.save({"encoder": decoy, encoder_key: prefixed(enc.state_dict(), "module.backbone."),
                "predictor": prefixed(pred.state_dict(), "module.backbone."), "epoch": 0}, path)


def compare(name: str, got: np.ndarray, want: np.ndarray) -> bool:
    if got.shape != want.shape:
        print(f"  FAIL {name}: shape {got.shape}, reference {want.shape}")
        return False
    cos = (got * want).sum(-1) / (np.linalg.norm(got, axis=-1) * np.linalg.norm(want, axis=-1) + 1e-30)
    rel = np.abs(got - want).max() / np.abs(want).max()
    ok = bool(cos.min() >= MIN_COS and rel <= MAX_REL)
    print(f"  {'ok  ' if ok else 'FAIL'} {name:34s} {got.shape!s:14s} cos_min={cos.min():.7f} rel_max={rel:.2e}")
    return ok


def references(enc, pred, clips: dict, seed: int) -> list:
    """Meta's outputs on every input: (kind, x, last level, all levels, predictor rows, context, target, prediction)."""
    import torch

    out = []
    rng = np.random.default_rng(seed)
    n_levels = 1 if isinstance(pred.predictor_embed, torch.nn.Linear) else len(enc.hierarchical_layers)
    with torch.inference_mode():
        for kind, x in clips.items():
            tx = torch.from_numpy(x)[None]
            last = enc(tx)
            enc.return_hierarchical = True
            levels = enc(tx)
            enc.return_hierarchical = False
            rows = levels if n_levels > 1 else last
            n = rows.shape[1]
            perm = rng.permutation(n)   # an unsorted split: the engine skips Meta's sort by token id
            c, t = perm[: n // 2], perm[n // 2 :]
            want, _ = pred(rows[:, torch.from_numpy(c)], torch.from_numpy(c)[None], torch.from_numpy(t)[None], mod=kind)
            out.append((kind, x, *(v[0].float().numpy() for v in (last, levels, rows)), c, t, want[0].float().numpy()))
    return out


def check(gguf: Path, refs: list, width: int, n_levels: int) -> bool:
    import jepa_cpp

    model = jepa_cpp.Model(gguf)
    ok = model.pred_input_dim == n_levels * width and model.n_hier == 4
    if not ok:
        print(f"  FAIL metadata: n_hier={model.n_hier} pred_input_dim={model.pred_input_dim}")
    for kind, x, last, levels, rows, c, t, want in refs:
        ok &= compare(f"{kind} encode", model.encode(x), last)
        ok &= compare(f"{kind} encode, all levels", model.encode(x, hierarchical=True), levels)
        ok &= compare(f"{kind} predict {len(c)} -> {len(t)}", model.predict(rows, target=t, context=c, modality=kind), want)
    return bool(ok)


def run(variant: str, seed: int, tmp: Path) -> bool:
    from jepa_convert.vjepa2_1 import convert

    cfg = VARIANTS[variant]
    print(f"{variant}: depth {cfg['depth']}, predictor depth {cfg['pred_depth']} reading {cfg['n_levels']} level(s)")
    enc, pred = build(cfg, seed)
    pt, gguf = tmp / f"{variant}.pt", tmp / f"{variant}.gguf"
    save(enc, pred, cfg["encoder_key"], pt)
    convert(str(pt), str(gguf), "f32", img_size=IMG, n_frames=FRAMES, quiet=True)
    rng = np.random.default_rng(seed)
    clips = {kind: rng.standard_normal((3, n, IMG, IMG)).astype(np.float32) for kind, n in (("video", FRAMES), ("image", 1))}
    return check(gguf, references(enc, pred, clips, seed), WIDTH, cfg["n_levels"])


def run_checkpoint(variant: str, ckpt: Path, image: Path, seed: int, tmp: Path) -> bool:
    """The same comparison on a released file, on one photo and on a 2-frame clip of it (576 tokens each)."""
    import gc
    import torch
    from PIL import Image
    from src.hub import backbones
    from jepa_convert.vjepa2_1 import convert

    cfg = VARIANTS[variant]
    size = {"vitb": "base", "vitl": "large", "vitg": "giant", "vitG": "gigantic"}[variant]
    enc, pred = getattr(backbones, f"vjepa2_1_vit_{size}_384")(pretrained=False)
    sd = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    for module, key in ((enc, cfg["encoder_key"]), (pred, "predictor")):
        clean = {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd[key].items()}
        module.load_state_dict(clean, strict=True, assign=True)
        module.float().eval()
    width = enc.embed_dim
    print(f"{variant}: {ckpt.name}, width {width}, depth {len(enc.blocks)}, predictor depth {len(pred.predictor_blocks)}")

    im = Image.open(image).convert("RGB")
    side = min(im.size)
    im = im.crop((0, 0, side, side)).resize((384, 384), Image.BICUBIC)
    x = (np.asarray(im, np.float32) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = x.transpose(2, 0, 1)[:, None].astype(np.float32)
    clips = {"image": x, "video": np.concatenate([x, x[..., ::-1]], 1).copy()}
    refs = references(enc, pred, clips, seed)
    del enc, pred, sd   # ViT-G is 8 GB in f32: PyTorch's copy goes before the engine's arrives
    gc.collect()

    gguf = tmp / f"{variant}.gguf"
    convert(str(ckpt), str(gguf), "f32", quiet=True)
    return check(gguf, refs, width, cfg["n_levels"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vjepa2-src", type=Path, default=ROOT / "tmp" / "vjepa2-src", help="clone of facebookresearch/vjepa2")
    ap.add_argument("--variants", default=",".join(VARIANTS), help=f"comma-separated subset of {','.join(VARIANTS)}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", type=Path, help="compare a released .pt instead; name its size with --variants")
    ap.add_argument("--image", type=Path, default=ROOT / "tests" / "fixtures" / "media" / "coco_000000000139.jpg",
                    help="photo for --checkpoint")
    args = ap.parse_args()
    if args.checkpoint and args.variants not in VARIANTS:
        ap.error(f"--checkpoint needs --variants set to one of {', '.join(VARIANTS)}")
    if not (args.vjepa2_src / "app" / "vjepa_2_1").is_dir():
        ap.error(f"{args.vjepa2_src} is not a checkout of facebookresearch/vjepa2")
    sys.path.insert(0, str(args.vjepa2_src))
    with tempfile.TemporaryDirectory() as tmp:
        if args.checkpoint:
            ok = run_checkpoint(args.variants, args.checkpoint, args.image, args.seed, Path(tmp))
            print("matches" if ok else "FAILED")
            return 0 if ok else 1
        failed = [v for v in args.variants.split(",") if not run(v, args.seed, Path(tmp))]
    print("all variants match" if not failed else f"FAILED: {', '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
