# Third-party components, licences, and citation obligations

This repository is licensed under Apache-2.0 (see `LICENSE`, `NOTICE`). It **depends on**, and in two
places **contains code derived from**, third-party projects. This file enumerates them.

> **Verification note.** Licence identifiers below were compiled from each project's public
> repository. Licences change (DINOv2's did). Before you redistribute this code, weights trained with
> it, or a container built from it, **check the `LICENSE` file in each upstream repository at the
> version you actually use** — that file, not this table, is authoritative. Items marked **[verify]**
> are the ones where an error would matter most.

---

## 1. Code derived from, or transcribed from, third-party sources (inside this repository)

| file(s) | derived from | upstream licence | obligation we carry |
|---|---|---|---|
| `02_T3_frame_expert/dinov3_arch/dinov3_vit.py` | `timm` 1.0.27 — `timm.models.eva`, `timm.layers.pos_embed_sincos`, restricted to the DINOv3 ViT-B/16 config path. The module states this in its own docstring. | Apache-2.0 | Retain the Apache-2.0 licence and copyright, and state that the file was modified. Done in `NOTICE`. |
| `02_T3_frame_expert/dinov3_arch/dino_ssl/{dino_clstoken_loss,dino_head,ibot_patch_loss,koleo_loss,masking}.py` | facebookresearch/dinov2 reference implementation; the original Meta copyright headers are retained. | Apache-2.0 (a verbatim copy is included as `LICENSE_dinov2_Apache2.0` next to the files) | Retain the licence, copyright and notice. Used only by the optional on-domain pre-training scripts; not in the submitted container. |
| `03_MVAA_UniSeg/nets/net_uniseg*.py` — the `UniSegPrompt` module | UniSeg (Ye et al., MICCAI 2023), `Prompt_generic_UNet.py`; our docstrings cite the specific lines re-implemented. | **[verify]** — see the UniSeg repository's `LICENSE` | Attribution + citation of the UniSeg paper. Done in `NOTICE` and in our paper. |
| `03_MVAA_UniSeg/nets/net_dodnet.py` — the controller and dynamic head | DoDNet (Zhang et al., CVPR 2021), re-implemented from the paper's description (controller on [GAP ; task encoding], pre-classification reduction, 3-layer 1x1x1 dynamic head applied as a grouped convolution); no upstream source is copied. | **[verify]** — see the DoDNet repository's `LICENSE` | Attribution + citation of the DoDNet paper. Done in `NOTICE`. |
| `01_T1_CT_expert/nnUNetTrainerDA5*.py`, all `03_MVAA_UniSeg/*_trainer.py` | subclasses of nnU-Net v2 trainer classes; they import and extend `nnunetv2`. | Apache-2.0 | Attribution; keep the Apache notice. |
| `02_T3_frame_expert/t3_dinov2_dpt.py`, `t3_dinov3_dpt.py` — DPT decoder | DPT (Ranftl et al., ICCV 2021), re-implemented, not copied. | — | Citation. |

No third-party **weights** are contained in this repository.

---

## 2. Runtime dependencies (installed, not vendored)

Versions are the ones pinned in `requirements.txt`.

| package | version | licence |
|---|---|---|
| PyTorch / torchvision | 2.3.1 + cu121 | BSD-3-Clause |
| `nnunetv2` | 2.7.0 | Apache-2.0 |
| `dynamic-network-architectures` | 0.4.3 | Apache-2.0 |
| `acvl-utils` | 0.2.6 | Apache-2.0 |
| `batchgenerators` | 0.25.1 | Apache-2.0 |
| `batchgeneratorsv2` | 0.3.2 | Apache-2.0 |
| `segmentation-models-pytorch` | 0.3.3 | MIT |
| `timm` | 0.9.2 | Apache-2.0 |
| `connected-components-3d` (`cc3d`) | 3.24.0 | **[verify] LGPL-3.0** — see below |
| `SimpleITK` | 2.4.0 | Apache-2.0 |
| `nibabel` | 5.3.2 | MIT |
| `scipy` | 1.14.1 | BSD-3-Clause |
| `scikit-image` | 0.24.0 | BSD-3-Clause |
| `numpy` | 1.26.3 | BSD-3-Clause |
| `Pillow` | — | MIT-CMU (HPND) |

**`connected-components-3d`.** This is the one dependency whose licence is copyleft rather than
permissive. We only `pip install` it and call it; we do not vendor or modify it, and this repository
contains none of its source. That is the ordinary "use the library" case. It becomes worth a second
look if you **redistribute a container image** that bundles the compiled library — then the usual
LGPL obligations (make the library's source available, allow relinking) apply to that image, not to
this source repository. `cc3d` is used only for largest-connected-component post-processing in
`infer_t1.py` / `infer_t2.py`, and both call sites already degrade gracefully if the import fails
(`_HAVE_PP`), so it can be swapped for `scipy.ndimage.label` if you need a fully permissive stack.

---

## 3. Pre-trained backbones and external data (used during training; **not** redistributed here)

| artefact | source | licence | used by the submitted model? |
|---|---|---|---|
| DINOv2 ViT-B/14, LVD-142M (`dinov2_vitb14_pretrain.pth`) | facebookresearch/dinov2 | **[verify]** Apache-2.0 (the repository was relicensed from CC-BY-NC to Apache-2.0; confirm for the checkpoint you download) | **yes** — the Task-3 `sup` member |
| EfficientNet-b5, noisy-student (`tf_efficientnet_b5_ns`) | `timm` port of the Google TF weights | Apache-2.0 | **yes** — the Task-3 `uni` and `fm` members |
| DINOv3 ViT-B/16, LVD-1689M | facebookresearch/dinov3 | **DINOv3 License** (Meta; separate, more restrictive than Apache-2.0 — read it before any redistribution or commercial use) | **no** — the code path exists (`t3_dinov3_dpt.py`, `dinov3_arch/`) and the paper discusses a DINOv3 member, but the submitted container loads no DINOv3 weights |
| MVAA challenge data (CT / TEE / surgical video) | challenge organizers | organizers' terms | yes — training data; not redistributed |
| MVSeg 2023 labelled TEE (external, public) | MVSeg challenge | **[verify]** the dataset's own terms | yes — augments the TEE stream of the v3 UniSeg trainer. Public external datasets are explicitly permitted by the challenge rules; private data and private annotations are not. |
| CholecSeg8k | public surgical-video dataset | **[verify]** CC BY-NC-SA 4.0 — non-commercial + share-alike | **no** — a non-default `--corpus surgical+cholec` fallback arm in `t3_*_ssl_pretrain.py`. The default corpus is the challenge's own 1379 unlabeled frames. |

None of these weights or datasets are contained in this repository. Download them yourself from their
official sources and accept their terms there.

---

## 4. Components that are **not** in this release (and why that matters)

Several architectures were explored during the challenge and are deliberately **absent** from this
repository, the submitted container, and the paper. We record them here so the licence question is
answered explicitly rather than by omission.

**SAM 3.** We trained a SAM-3 + LoRA Task-3 member as an exploratory experiment. It was **never
shipped**: it is not in the submitted container, not in this repository, and not described or claimed
in the paper. Licence obligations — including SAM 3's citation requirement — attach to the *use and
distribution of the licensed material or of works derived from it*. Since we distribute no SAM 3
code, no SAM 3 weights, no LoRA adapters derived from SAM 3 weights, and make no SAM-3-based claim,
**those obligations do not attach to this release.** They *would* attach the moment any of the
following happens, and each is a hard blocker until the licence is re-read and complied with:

1. adding the SAM-3 training or inference scripts to this repository;
2. publishing any checkpoint that contains or was fine-tuned from SAM 3 weights (LoRA adapters
   included — they are derived weights);
3. reporting a SAM-3-based result in the paper or in any challenge submission.

**SAM 2 / MedSAM.** Not used by any released training recipe. A dataset variant class in
`02_T3_frame_expert/t3_dataset.py` mentions MedSAM-style normalisation in its docstring; it is
our own code, is not part of any documented training stage, and pulls in no SAM code or weights.

**STU-Net.** Explored as an alternative Task-1 backbone and cited in the paper as related work. No
STU-Net code or pre-trained checkpoint is in this repository or the submitted container. A citation
is not a licence obligation.

---

## 5. Citations

Papers whose methods this work builds on directly (full entries in the paper's bibliography):
nnU-Net and nnU-Net-revisited (Isensee et al.), UNet++ (Zhou et al.), UniSeg (Ye et al.),
DoDNet (Zhang et al.), CondConv (Yang et al.), VolumeFusion (Wang et al.), UniMatch (Yang et al.),
Mean Teacher (Tarvainen & Valpola), DINOv2 (Oquab et al.), DINOv3 (Siméoni et al.), DPT (Ranftl et
al.), EfficientNet (Tan & Le), Noisy Student (Xie et al.), Skeleton Recall (Kirchhoff et al.), and
`segmentation_models_pytorch` (Iakubovskii).
