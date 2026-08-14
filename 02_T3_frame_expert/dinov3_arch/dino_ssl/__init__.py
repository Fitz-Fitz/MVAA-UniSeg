"""Vendored (VERBATIM) DINO/iBOT self-distillation objective modules from the official
facebookresearch/dinov2 repo (Apache-2.0, see LICENSE_dinov2_Apache2.0). Self-contained torch
modules — no dinov2 package / no timm / no FSDP import needed. Used by t3_dinov3_ssl_pretrain.py to
run the DINO+iBOT continued-pretrain of the vendored torch-only DINOv3-B backbone on a single GPU.

Files: dino_clstoken_loss.py (DINOLoss), ibot_patch_loss.py (iBOTPatchLoss), koleo_loss.py
(KoLeoLoss), dino_head.py (DINOHead), masking.py (MaskingGenerator)."""
from dinov3_arch.dino_ssl.dino_clstoken_loss import DINOLoss
from dinov3_arch.dino_ssl.ibot_patch_loss import iBOTPatchLoss
from dinov3_arch.dino_ssl.koleo_loss import KoLeoLoss
from dinov3_arch.dino_ssl.dino_head import DINOHead
from dinov3_arch.dino_ssl.masking import MaskingGenerator

__all__ = ["DINOLoss", "iBOTPatchLoss", "KoLeoLoss", "DINOHead", "MaskingGenerator"]
