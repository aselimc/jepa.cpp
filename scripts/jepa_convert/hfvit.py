"""DINOv2 / timm-style ViT checkpoints (OK-AI LeJEPA "ViTv2", LeVLJEPA, VISReg) -> jepa.cpp GGUF, family "hfvit".

Two *source* layouts are understood, both written to the same `enc.*` GGUF layout:

  timm / DINOv2 (`map_timm_vit`)                 HF ViTModel (`map_hf_vit`, used by lewm.py)
  ------------------------------                 -------------------------------------------
  patch_embed.proj.{weight,bias}                 embeddings.patch_embeddings.projection.*
  cls_token [1,1,D]                              embeddings.cls_token
  pos_embed [1,1+N,D]                            embeddings.position_embeddings [1,1+N,D]
  register_tokens [1,R,D]                        -
  blocks.i.norm1 / norm2                         encoder.layer.i.layernorm_before / _after
  blocks.i.attn.qkv (fused) / attn.proj          encoder.layer.i.attention.attention.{query,key,value} / attention.output.dense
  blocks.i.mlp.fc1 / fc2                         encoder.layer.i.intermediate.dense / output.dense
                                                 (transformers >= 5: layers.i.attention.{q,k,v,o}_proj, layers.i.mlp.fc1 / fc2)
  blocks.i.ls1.gamma / ls2.gamma                 -
  norm                                           layernorm

OK-AI/lejepa-vits16-pretrain-in1k facts (verified against lite_ssl/model/image/vitv2 + layers):
  LayerNorm eps 1e-6 (hard-coded `partial(nn.LayerNorm, eps=1e-6)`), nn.GELU (erf) MLP,
  qkv_bias=proj_bias=ffn_bias=True, learned pos_embed with a CLS slot at row 0, no registers,
  init_values=None -> no LayerScale.  `backbone.cva_module_proj.*` is the DINOHead used by the
  SIGReg/CVA loss; it is not part of the encoder and is skipped.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import (JepaWriter, SourceTensors, check_unmapped, flatten_patch_conv, fuse_qkv, log,
                     preproc_from_hf, read_json)


def map_timm_vit(st: SourceTensors, w: JepaWriter, prefix: str, *, n_layer: int, embed_dim: int,
                 ffn_dim: int, n_registers: int, layer_scale: bool) -> None:
    """Emit enc.* from a timm/DINOv2-style state dict rooted at `prefix`."""
    D = embed_dim
    pw = st.take(prefix + "patch_embed.proj.weight")
    if pw.ndim != 4 or pw.shape[0] != D:
        raise SystemExit(f"patch_embed.proj.weight has shape {pw.shape}")
    w.add_tensor("enc.patch_embed.weight", flatten_patch_conv(pw), False)
    w.add_tensor("enc.patch_embed.bias", st.take(prefix + "patch_embed.proj.bias"), False)

    cls = st.take(prefix + "cls_token").reshape(-1)
    if cls.shape != (D,):
        raise SystemExit(f"cls_token has shape {cls.shape}")
    w.add_tensor("enc.cls_token", cls, False)

    pos = st.take(prefix + "pos_embed")
    pos = pos.reshape(-1, D)
    w.add_tensor("enc.pos_embed", pos, False)  # row 0 = CLS slot

    reg = st.take_opt(prefix + "register_tokens")
    if (reg is not None) != (n_registers > 0):
        raise SystemExit(f"config says {n_registers} registers but register_tokens {'present' if reg is not None else 'absent'}")
    if reg is not None:
        reg = reg.reshape(-1, D)
        if reg.shape[0] != n_registers:
            raise SystemExit(f"register_tokens has {reg.shape[0]} rows, config says {n_registers}")
        w.add_tensor("enc.reg_tokens", reg, False)

    for i in range(n_layer):
        s = f"{prefix}blocks.{i}."
        b = f"enc.blk.{i}."
        w.add_norm(b + "ln1", st.take(s + "norm1.weight"), st.take(s + "norm1.bias"))
        qkv_w = st.take(s + "attn.qkv.weight")
        if qkv_w.shape != (3 * D, D):
            raise SystemExit(f"block {i}: attn.qkv.weight shape {qkv_w.shape} != {(3 * D, D)}")
        w.add_linear(b + "attn_qkv", qkv_w, st.take_opt(s + "attn.qkv.bias"), True)
        w.add_linear(b + "attn_out", st.take(s + "attn.proj.weight"), st.take_opt(s + "attn.proj.bias"), True)
        w.add_norm(b + "ln2", st.take(s + "norm2.weight"), st.take(s + "norm2.bias"))
        fc1 = st.take(s + "mlp.fc1.weight")
        if fc1.shape != (ffn_dim, D):
            raise SystemExit(f"block {i}: mlp.fc1.weight shape {fc1.shape} != {(ffn_dim, D)}")
        w.add_linear(b + "ffn_up", fc1, st.take_opt(s + "mlp.fc1.bias"), True)
        w.add_linear(b + "ffn_down", st.take(s + "mlp.fc2.weight"), st.take_opt(s + "mlp.fc2.bias"), True)
        ls1 = st.take_opt(s + "ls1.gamma")
        ls2 = st.take_opt(s + "ls2.gamma")
        if (ls1 is not None) != layer_scale or (ls2 is not None) != layer_scale:
            raise SystemExit(f"block {i}: layer-scale tensors {'present' if ls1 is not None else 'absent'} "
                             f"but config layer_scale={layer_scale}")
        if layer_scale:
            w.add_tensor(b + "ls1", ls1, False)
            w.add_tensor(b + "ls2", ls2, False)

    w.add_norm("enc.norm", st.take(prefix + "norm.weight"), st.take(prefix + "norm.bias"))


def map_hf_vit(st: SourceTensors, w: JepaWriter, prefix: str, *, n_layer: int, embed_dim: int,
               ffn_dim: int) -> None:
    """Emit enc.* from a HF ViTModel state dict rooted at `prefix`: either the transformers <= 4.x
    names (`encoder.layer.i.attention.attention.query`, ...) or the >= 5 ones (`layers.i.attention.q_proj`, ...)."""
    D = embed_dim
    pw = st.take(prefix + "embeddings.patch_embeddings.projection.weight")
    if pw.ndim != 4 or pw.shape[0] != D:
        raise SystemExit(f"patch embed weight has shape {pw.shape}")
    w.add_tensor("enc.patch_embed.weight", flatten_patch_conv(pw), False)
    w.add_tensor("enc.patch_embed.bias", st.take(prefix + "embeddings.patch_embeddings.projection.bias"), False)
    w.add_tensor("enc.cls_token", st.take(prefix + "embeddings.cls_token").reshape(-1), False)
    w.add_tensor("enc.pos_embed", st.take(prefix + "embeddings.position_embeddings").reshape(-1, D), False)
    st.drop(prefix + "embeddings.mask_token")  # iBOT-style mask token, unused at inference

    # transformers >= 5 renamed the block modules; the math is unchanged
    v5 = prefix + "layers.0.attention.q_proj.weight" in st
    for i in range(n_layer):
        s = f"{prefix}layers.{i}." if v5 else f"{prefix}encoder.layer.{i}."
        b = f"enc.blk.{i}."
        if v5:
            a = s + "attention."
            q, k, v, o = a + "q_proj", a + "k_proj", a + "v_proj", a + "o_proj"
            up, down = s + "mlp.fc1", s + "mlp.fc2"
        else:
            a = s + "attention.attention."
            q, k, v, o = a + "query", a + "key", a + "value", s + "attention.output.dense"
            up, down = s + "intermediate.dense", s + "output.dense"
        w.add_norm(b + "ln1", st.take(s + "layernorm_before.weight"), st.take(s + "layernorm_before.bias"))
        w.add_linear(b + "attn_qkv",
                     fuse_qkv(st.take(q + ".weight"), st.take(k + ".weight"), st.take(v + ".weight")),
                     fuse_qkv(st.take(q + ".bias"), st.take(k + ".bias"), st.take(v + ".bias")),
                     True)
        w.add_linear(b + "attn_out", st.take(o + ".weight"), st.take(o + ".bias"), True)
        w.add_norm(b + "ln2", st.take(s + "layernorm_after.weight"), st.take(s + "layernorm_after.bias"))
        fc1 = st.take(up + ".weight")
        if fc1.shape != (ffn_dim, D):
            raise SystemExit(f"layer {i}: {up}.weight shape {fc1.shape} != {(ffn_dim, D)}")
        w.add_linear(b + "ffn_up", fc1, st.take(up + ".bias"), True)
        w.add_linear(b + "ffn_down", st.take(down + ".weight"), st.take(down + ".bias"), True)

    w.add_norm("enc.norm", st.take(prefix + "layernorm.weight"), st.take(prefix + "layernorm.bias"))


TORCHVISION_EVAL = {"do_center_crop": True, "crop_size": 224, "resample": 2, "do_normalize": True,  # 2 = bilinear
                    "image_mean": [0.485, 0.456, 0.406], "image_std": [0.229, 0.224, 0.225]}


def _timm_source(src: Path) -> dict | None:
    """Published stock timm ViTs with a config of their own instead of the OK-AI one, or None.

    LeVLJEPA (arXiv 2607.00784): a repository directory; only the vision encoder is converted.
    VISReg (arXiv 2606.02572): one repository holds several models, so `src` is the .safetensors file.
    The preprocessing of both is the torchvision transform of their model cards (PIL bilinear).
    """
    repo = src if src.is_dir() else src.parent
    cfg = read_json(repo / "config.json") if (repo / "config.json").exists() else {}
    if cfg.get("model_type") == "levljepa":
        v = cfg["vision_encoder"]
        return dict(file=repo / "vision_encoder.safetensors", prefix="encoder.", heads=int(v["num_heads"]),
                    pre={**TORCHVISION_EVAL, "size": {"shortest_edge": 224}}, skip=("pre_proj.", "projector."),
                    license="cc-by-nc-4.0", url=f"https://huggingface.co/lukaskuhn/{repo.name}",
                    description="LeVLJEPA vision encoder (timm ViT); the text encoder is not included")
    if cfg.get("model_type") == "visreg":
        known = {c["safetensors"]: c for c in cfg["checkpoints"].values()}
        if src.name not in known:
            raise SystemExit(f"--src must be one of the files in {repo}: {', '.join(known)}")
        heads = {"vit_base_patch16_224": 12, "vit_large_patch14_224": 16}[known[src.name]["timm_model"]]
        return dict(file=src, prefix="", heads=heads, pre={**TORCHVISION_EVAL, "size": {"shortest_edge": 256}},
                    skip=("proj.",), license="altos-academic-research-license (non-commercial)",
                    url="https://huggingface.co/altoslabs/visreg", description="VISReg ViT encoder (timm ViT)")
    return None


def convert(src: str | Path, out: str | Path, ftype: str, *, name: str | None = None,
            allow_unmapped: bool = False) -> Path:
    src = Path(src)
    timm = _timm_source(src)
    if timm:
        st = SourceTensors.from_safetensors(timm["file"])
        pw = st.peek(timm["prefix"] + "patch_embed.proj.weight")
        cfg = {"embed_dim": pw.shape[0], "patch_size": pw.shape[2], "num_heads": timm["heads"],
               "depth": st.layer_count(timm["prefix"] + "blocks.{i}.norm1.weight")}
        pre = preproc_from_hf(timm["pre"])
        return _write(st, cfg, pre, timm["prefix"], out, ftype, name=name or src.name.removesuffix(".safetensors"),
                      license=timm["license"], source_url=timm["url"], description=timm["description"],
                      skip=timm["skip"], allow_unmapped=allow_unmapped)
    cfg = read_json(src / "config.json")
    if cfg.get("model_type") not in ("vitv2", "vitv3", None):
        raise SystemExit(f"{src}/config.json model_type={cfg.get('model_type')!r}; hfvit expects the OK-AI ViTv2 config")
    st = SourceTensors.from_safetensors(src / "model.safetensors")
    pre = preproc_from_hf(src / "preprocessor_config.json")

    prefix = "backbone." if "backbone.patch_embed.proj.weight" in st else ""
    return _write(st, cfg, pre, prefix, out, ftype, name=name or src.name, license="apache-2.0",
                  source_url=f"https://huggingface.co/OK-AI/{src.name}",
                  description="LeJEPA ViT (DINOv2-style ViTv2) encoder from Open-Knowledge-AI lite_ssl",
                  skip=("cva_module_proj.", "head.", "projection_head.", "mask_token"), allow_unmapped=allow_unmapped)


def _write(st: SourceTensors, cfg: dict, pre: dict, prefix: str, out: str | Path, ftype: str, *, name: str,
           license: str, source_url: str, description: str, skip: tuple[str, ...], allow_unmapped: bool) -> Path:
    """Write the GGUF. `skip` names the training-only modules, with or without `prefix`."""
    D = int(cfg["embed_dim"])
    L = int(cfg["depth"])
    H = int(cfg["num_heads"])
    F = int(round(D * float(cfg.get("mlp_ratio", 4))))
    P = int(cfg["patch_size"])
    img = int(cfg.get("img_size", cfg.get("image_size", 224)))
    R = int(cfg.get("num_register_tokens", 0))
    init_values = cfg.get("init_values")
    layer_scale = bool(init_values)  # ViTv2: `LayerScale(...) if init_values else nn.Identity()`
    eps = 1e-6                       # ViTv2: norm_layer = partial(nn.LayerNorm, eps=1e-6)
    act = "gelu_erf"                 # ViTv2: act_layer=nn.GELU

    n_found = st.layer_count(prefix + "blocks.{i}.norm1.weight")
    if n_found != L:
        raise SystemExit(f"config depth={L} but checkpoint has {n_found} blocks")
    pw = st.peek(prefix + "patch_embed.proj.weight")
    C = int(pw.shape[1])
    if pw.shape[2:] != (P, P):
        raise SystemExit(f"patch conv kernel {pw.shape[2:]} != patch_size {P}")
    n_pos = st.peek(prefix + "pos_embed").shape[1]
    if n_pos != 1 + (img // P) ** 2:
        raise SystemExit(f"pos_embed has {n_pos} rows, expected 1 + ({img}/{P})^2 = {1 + (img // P) ** 2}")

    w = JepaWriter(out, ftype, name=name, family="hfvit", modality="image",
                   license=license, source_url=source_url, description=description)
    hp = {
        "jepa.enc.embed_dim": D,
        "jepa.enc.n_layer": L,
        "jepa.enc.n_head": H,
        "jepa.enc.ffn_dim": F,
        "jepa.enc.patch_size": P,
        "jepa.enc.tubelet_size": 1,
        "jepa.enc.img_size": img,
        "jepa.enc.n_frames": 1,
        "jepa.enc.in_chans": C,
        "jepa.enc.ln_eps": eps,
        "jepa.enc.act": act,
        "jepa.enc.pos_type": "learned",
        "jepa.enc.cls_token": True,
        "jepa.enc.n_registers": R,
        "jepa.enc.qkv_fused": True,
        "jepa.enc.layer_scale": layer_scale,
        "jepa.head.kind": "none",
    }
    hp.update(pre)
    w.add_hparams(hp)
    log(f"hfvit: D={D} L={L} H={H} F={F} P={P} img={img} registers={R} layer_scale={layer_scale} "
        f"eps={eps} act={act} pre={pre['jepa.pre.resize_short']}->{pre['jepa.pre.crop']}/{pre['jepa.pre.resample']}")

    map_timm_vit(st, w, prefix, n_layer=L, embed_dim=D, ffn_dim=F, n_registers=R, layer_scale=layer_scale)
    check_unmapped(st, tuple(prefix + s for s in skip) + skip, allow_unmapped)
    return w.write()
