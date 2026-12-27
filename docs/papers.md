# Models and papers

What jepa.cpp runs, which released checkpoints it could run next, and the wider JEPA literature as of
December 2026. To cite the engine, use
[CITATION.cff](https://github.com/aselimc/jepa.cpp/blob/main/CITATION.cff), and cite the paper of the model you ran.

## Supported

| paper | family | what runs |
|---|---|---|
| [I-JEPA](https://arxiv.org/abs/2301.08243) (2023) | `ijepa` | image encoder |
| [V-JEPA 2](https://arxiv.org/abs/2506.09985) (2025), with V-JEPA 2-AC | `vjepa2` | video encoder, masked predictor, SSv2 classifier, action-conditioned world model with its CEM planner |
| [LeJEPA](https://arxiv.org/abs/2511.08544) (2025) | `hfvit` | image encoder |
| [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) (2026) | `vjepa2_1` | image and video encoder with hierarchical features, masked predictor |
| [LeWorldModel](https://arxiv.org/abs/2603.19312) (2026) | `lewm` | image encoder, action-conditioned world model |
| [LeVJEPA](https://arxiv.org/abs/2608.27395) (2026) | `levjepa` | video encoder with block-causal attention |
| [VISReg](https://arxiv.org/abs/2606.02572) (2026) | `hfvit` | image encoder |
| [LeVLJEPA](https://arxiv.org/abs/2607.00784) (2026) | `hfvit` | the vision encoder; the text encoder is not converted |
| [H-JEPA](https://arxiv.org/abs/2610.06805) (2026) | `hjepa` | hierarchical world models with the top-down gradient planner |

### How far each checkpoint has been checked

**Published GGUFs.** The files in the [model table](getting-started.md#get-the-models) are compared with PyTorch at every
published dtype, with task accuracy for most. The results are in [Parity](parity.md).

**Other released checkpoints.** The converter reads these too. Each was converted in **f32** and compared with the authors' own
code on a CPU, on the released weights; lower dtypes and GPUs were not measured. `cos_min` is the worst token.

| checkpoint | `--convert` name | compared | cos_min | rel_max | licence |
|---|---|---|---:|---:|---|
| V-JEPA 2.1 ViT-L/16 @384 | `vjepa21-vitl` | encoder, all levels, predictor | 0.9999998 | 1.8e-5 | MIT |
| V-JEPA 2.1 ViT-g/16 @384 | `vjepa21-vitg` | encoder, all levels, predictor | 0.9999998 | 3.5e-5 | MIT |
| V-JEPA 2.1 ViT-G/16 @384 | `vjepa21-vitG` | encoder, all levels, predictor | 0.9999998 | 1.1e-4 | MIT |
| V-JEPA 2 ViT-H/16 @256 | `vjepa2-vith` | encoder, predictor; one 16-frame clip | 0.999998 | 1.2e-3 ¹ | MIT |
| V-JEPA 2 ViT-g/16 @384 | `vjepa2-vitg-384` | encoder, predictor; one 4-frame clip | 1.000000 | 2.2e-4 | Apache-2.0 |
| LeVJEPA 1.5 ViT-L/16 | `levjepa-1.5` | encoder; one clip, one image | 1.000000 | 7.4e-6 | CC BY-NC 4.0 |
| LeJEPA ViT-B/16 | `lejepa-vitb` | encoder | 1.000000 | 4.8e-6 | Apache-2.0 |
| LeVLJEPA ViT-B/16, vision encoder | `levljepa` | encoder | 1.000000 | 4.3e-6 | CC BY-NC 4.0 |
| VISReg ViT-B/16, ViT-L/14 (IN-1k) | `visreg` | encoder | 1.000000 | 2.0e-6 ² | academic, non-commercial |
| LeWorldModel Cube, Two Rooms, Reacher | `lewm-cube`, `lewm-tworooms`, `lewm-reacher` | encoder, projector, predictor | 1.000000 | 2.8e-4 | MIT |

¹ Just over the 1e-3 bound `test-parity` sets for f32, so the suite reports a failure. The bound was calibrated on ViT-L, and the
published ViT-g/16 exceeds it in the same way ([Parity](parity.md#v-jepa-2-vit-g16-the-first-22-head-ffn-4811-encoder-here)). It is
left as it is.

² On identical input. From an image file, `jepa_preprocess_image_file` can sit one pixel off VISReg's own transform: when the crop
margin is odd, torchvision rounds it and the engine, like the Hugging Face processors, floors it. On the affected photos the pooled
feature agreed to 0.9998 and the CLS token to 0.9993. LeVLJEPA uses the same transform.

The V-JEPA 2.1 rows come from `scripts/parity/synthetic_parity.py --checkpoint`, on one photo and a 2-frame clip of it; the others
from `scripts/parity/dump_reference.py` and `test-parity`. CI also runs `synthetic_parity.py` at every V-JEPA 2.1 size on
random weights, which guards the graph and the converter without a download.

## Candidates

Papers with public weights that fit the engine, roughly in order of effort. Licences are the ones their publishers
state; check them again before redistributing a converted file.

| paper | weights | what a port needs |
|---|---|---|
| [INTACT](https://arxiv.org/abs/2607.26056) | MIT | LeWorldModel plus an action head |
| [LeVJEPA scaling suite](https://arxiv.org/abs/2612.06223) | ViT-S to ViT-G; assume non-commercial | probably a converter mapping |
| [JEPA-WMs](https://arxiv.org/abs/2512.24497) | released with the code | predictors over DINOv2 / DINOv3 and V-JEPA encoders; the encoder families come first |
| [AD-E2E-JEPA](https://arxiv.org/abs/2609.34085) | Apache-2.0 | a driving planner; not examined in detail |
| [Audio-JEPA](https://arxiv.org/abs/2507.02915) | reported MIT | a mel-spectrogram front end; the encoder is a plain ViT |
| [WavJEPA](https://arxiv.org/abs/2509.23238) | MIT | a convolutional waveform stem and post-norm blocks |
| [RoboJEPA](https://arxiv.org/abs/2610.10515) | CC BY-NC-SA | the V-JEPA 2.1 ViT-G encoder it uses, plus a new predictor (RMSNorm, QK-norm), 22 M to 8 B parameters |
| [V-JEPA](https://arxiv.org/abs/2404.08471) (2024) | CC BY-NC | the `vjepa` family exists in the schema; a converter and a parity run are missing |

## Further reading

Not planned: no public weights, a licence that rules out redistribution, a backbone that is not a ViT, or a modality the
engine has no input path for. Listed for orientation; none of their claims were reproduced here.

**World models and planning:**
[MC-JEPA](https://arxiv.org/abs/2307.12698) ·
[Intuitive physics from self-supervised video](https://arxiv.org/abs/2502.11831) ·
[Planning from reward-free offline data](https://arxiv.org/abs/2502.14819) ·
[Closing the train-test gap for gradient-based planning](https://arxiv.org/abs/2512.09929) ·
[Value-guided planning with JEPA world models](https://arxiv.org/abs/2601.00844) ·
[Latent action world models in the wild](https://arxiv.org/abs/2601.05230) ·
[Parallel stochastic gradient-based planning](https://arxiv.org/abs/2602.00475) ·
[Interpreting physics in video world models](https://arxiv.org/abs/2602.07050) ·
[VLA-JEPA](https://arxiv.org/abs/2602.10098) ·
[Causal-JEPA](https://arxiv.org/abs/2602.11389) ·
[Temporal straightening for latent planning](https://arxiv.org/abs/2603.12231) ·
[Representation learning for physical systems](https://arxiv.org/abs/2603.13227) ·
[Hierarchical Planning with Latent World Models](https://arxiv.org/abs/2604.03208) ·
[Sub-JEPA](https://arxiv.org/abs/2605.09241) ·
[stable-worldmodel](https://arxiv.org/abs/2605.21800) ·
[When Does LeJEPA Learn a World Model?](https://arxiv.org/abs/2605.26379) ·
[Sensorimotor World Models](https://arxiv.org/abs/2606.20104) ·
[SkyJEPA](https://arxiv.org/abs/2606.23444) ·
[AdaJEPA](https://arxiv.org/abs/2606.32026) ·
[Patch Policy](https://arxiv.org/abs/2607.18236) ·
[a LeWorldModel reproduction](https://arxiv.org/abs/2608.10145) ·
[LpWM](https://arxiv.org/abs/2608.22764) ·
[Semigroup-JEPA](https://arxiv.org/abs/2609.10464) ·
[Behavioral monitoring of JEPA world models](https://arxiv.org/abs/2609.33940) ·
[Preserving unstable modes through inverse dynamics](https://arxiv.org/abs/2610.07540) ·
[LeWAM](https://arxiv.org/abs/2610.12818) ·
[LeHami](https://arxiv.org/abs/2610.15267) ·
[World Modeling through Spectral Alignment](https://arxiv.org/abs/2610.15429) ·
[AnyGoal](https://arxiv.org/abs/2610.26844) ·
[Hierarchical World Models with Implicit Dynamics](https://arxiv.org/abs/2610.42146) ·
[Counterfactual World Models](https://arxiv.org/abs/2611.24778) ·
[The Content-Geometry Tradeoff in World Models](https://arxiv.org/abs/2611.35007) ·
[DOLA](https://arxiv.org/abs/2612.06391) ·
[EgoExoWM](https://arxiv.org/abs/2612.13857) ·
[Multiple shooting for gradient-based planning](https://arxiv.org/abs/2612.27954)

**Objectives and theory:**
[Joint embedding vs reconstruction](https://arxiv.org/abs/2505.12477) ·
[How auxiliary tasks improve JEPA representations](https://arxiv.org/abs/2509.12249) ·
[Gaussian Embeddings: how JEPAs learn the data density](https://arxiv.org/abs/2510.05949) ·
[Rectified LpJEPA](https://arxiv.org/abs/2602.01456) ·
[Radial-VCReg](https://arxiv.org/abs/2602.14272) ·
[Var-JEPA](https://arxiv.org/abs/2603.20111) ·
[When to Align, When to Predict](https://arxiv.org/abs/2606.11190) ·
[Branch-JEPA](https://arxiv.org/abs/2607.05238) ·
[Frozen in a Frame](https://arxiv.org/abs/2610.04585) ·
[DSReg](https://arxiv.org/abs/2610.09457) ·
[LocaLeJEPA](https://arxiv.org/abs/2610.28458) ·
[The Platonic Representation Hypothesis with JEPAs](https://arxiv.org/abs/2610.39302) ·
[Score-based entropy maximization](https://arxiv.org/abs/2611.11379) ·
[SADL](https://arxiv.org/abs/2611.21596) ·
[LeJEPA Features Are Not Isotropic, and Should Not Be](https://arxiv.org/abs/2611.31216) ·
[S2-JEPA](https://arxiv.org/abs/2612.29447) ·
[LS-JEPA](https://arxiv.org/abs/2612.40732)

**Vision, video and language:**
[TI-JEPA](https://arxiv.org/abs/2503.06380) ·
[LLM-JEPA](https://arxiv.org/abs/2509.14252) ·
[DSeq-JEPA](https://arxiv.org/abs/2511.17354) ·
[VL-JEPA](https://arxiv.org/abs/2512.10942) ·
[Semantic Tube Prediction](https://arxiv.org/abs/2602.22617) ·
[Visual representation learning via temporal differences](https://arxiv.org/abs/2606.15956) ·
[MJEPA](https://arxiv.org/abs/2606.25225) ·
[Motion-JEPA](https://arxiv.org/abs/2609.23881)

**Other modalities:**
[A-JEPA](https://arxiv.org/abs/2311.15830) (audio) ·
[S-JEPA](https://arxiv.org/abs/2606.19398) (speech) ·
[Music-JEPA](https://arxiv.org/abs/2607.22000) (music) ·
[S-JEPA](https://arxiv.org/abs/2403.11772) (EEG) ·
[LeNEPA](https://arxiv.org/abs/2607.00958) (time series) ·
[Point-JEPA](https://arxiv.org/abs/2404.16432) (point clouds) ·
[HP-JEPA](https://arxiv.org/abs/2608.00491) (graphs) ·
[Mol-JEPA](https://arxiv.org/abs/2608.22642) (molecules) ·
[Crys-JEPA](https://arxiv.org/abs/2605.14759) (crystals) ·
[Atom-JEPA](https://arxiv.org/abs/2610.08400) (atomistic systems) ·
[Brain-JEPA](https://arxiv.org/abs/2409.19407) (fMRI) ·
[Neuro-JEPA](https://arxiv.org/abs/2606.14957) (brain imaging) ·
[EchoJEPA](https://arxiv.org/abs/2602.02603) (echocardiography)

**Libraries:**
[stable-pretraining](https://arxiv.org/abs/2511.19484) ·
[eb_jepa](https://arxiv.org/abs/2602.03604) ·
[stable-envs](https://arxiv.org/abs/2611.23151)

Something missing? Open a
[model request](https://github.com/aselimc/jepa.cpp/issues/new?template=model_request.yml).
