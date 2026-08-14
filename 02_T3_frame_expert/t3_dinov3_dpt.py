"""L09-v3 — REAL DINOv3-B/16 (LVD-1689M SSL-ViT) + DPT decoder T3 student.

Loading the DINOv3-B backbone has two obstacles: the Facebook weights are gated, and the pinned
timm 0.9.2 has no DINOv3 architecture. Resolution:
  * WEIGHTS: obtained the official DINOv3-B checkpoint (`dinov3_vitb16_pretrain_lvd1689m`,
    342,579,728 B) from the UNGATED first-party `timm/vit_base_patch16_dinov3.lvd1689m` HF
    mirror (the `facebook/dinov3-*` repo is now `gated: manual`). Same tensors, no token.
  * ARCH: VENDORED a self-contained torch-ONLY DINOv3 ViT (`dinov3_arch/`), math
    transcribed verbatim from timm 1.0.27's Eva/RoPE for the exact DINOv3-B config. The cluster
    loads this WITHOUT upgrading its timm 0.9.2 (no timm/transformers runtime dep at all).

Drop-in swap of `t3_dinov2_dpt.py`: SAME DPT decoder, SAME discriminative-LR contract,
SAME OFFLINE checkpoint load, SAME BCE+Dice/threshold trainer. Differences vs the DINOv2-B
student, all intrinsic to DINOv3-B:
  * patch16 (not patch14) -> input 512x896 gives a 32x56 token grid (both divisible by 16).
    512x896 EXACTLY matches the base pipeline's native resolution (no interpolation), and is
    the closest patch16-valid size to the DINOv2 student's 518x896 (survey T3-023 honored).
  * 12 blocks -> DPT taps blocks (2,5,8,11) — same relative depths as the DINOv2-B student.
  * encoder features via `forward_intermediates(indices=..., norm=True, output_fmt='NCHW')`
    (the Eva API) instead of DINOv2's `get_intermediate_layers(reshape=True)`.
  * ImageNet mean/std normalization (DINOv3 uses the same), so the existing dataloader norm is
    byte-compatible (t3_dataset.IMAGENET_MEAN/STD) — unchanged.

Discriminative LR (load-bearing per the mit_b5 collapse trap): encoder ~1e-5, decoder ~2e-4.
`--enc_mode` = full (full fine-tune, grad-ckpt) or lora (frozen encoder + LoRA on qkv/proj/mlp)
as a V100-32G memory lever; ViT-B (~86M) fits full-FT on V100 at bs>=4 (verify via smoke).
"""
import os
import sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dinov3_arch import build_dinov3_vitb16, load_dinov3_weights

# Official DINOv3-B checkpoint filename (from the timm-org mirror; sha-suffixed = Meta's release name).
_CKPT_CANDS = ("dinov3_vitb16_pretrain_lvd1689m.safetensors",
               "dinov3_vitb16_pretrain_lvd1689m.pth",
               "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
               "model.safetensors")


def _resolve_ckpt():
    """Resolve the pre-staged DINOv3-B checkpoint account-independently: shared-tree
    $TORCH_HOME/hub/checkpoints first (shared project tree), then ~/.cache.

    ADDITIVE override (on-domain continued-DINO arm): if env DINOV3_CKPT_OVERRIDE points
    at an existing file, use it as the backbone init (the adapted on-domain SSL backbone). Default
    unset => identical to the original LVD-1689M resolution, so the frozen off-the-shelf pipeline is
    byte-unaffected."""
    ov = os.environ.get("DINOV3_CKPT_OVERRIDE", "").strip()
    if ov and os.path.exists(ov):
        return ov
    dirs = []
    th = os.environ.get("TORCH_HOME")
    if th:
        dirs.append(os.path.join(th, "hub", "checkpoints"))
    dirs.append(os.path.expanduser("~/.cache/torch/hub/checkpoints"))
    for d in dirs:
        for name in _CKPT_CANDS:
            c = os.path.join(d, name)
            if os.path.exists(c):
                return c
    # canonical target for the error message
    return os.path.join(dirs[0], _CKPT_CANDS[0])


DINOV3_CKPT = _resolve_ckpt()
# 512x896 -> 32x56 patch grid (patch16). Must be divisible by 16 on both dims.
DEFAULT_SIZE = (512, 896)
PATCH = 16
# ViT-B has 12 blocks -> tap 4 intermediate blocks (shallow->deep), 0-indexed (same as DINOv2-B student).
DPT_LAYERS = (2, 5, 8, 11)


# ---------------------------------------------------------------------------
# LoRA adapter for nn.Linear (frozen-encoder mode) — identical contract to the DINOv2-L scaffold.
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_f, out_f = base.in_features, base.out_features
        self.A = nn.Parameter(torch.zeros(r, in_f))
        self.B = nn.Parameter(torch.zeros(out_f, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # A random, B zero => zero-residual init
        self.scale = alpha / r

    def forward(self, x):
        out = self.base(x)
        lora = F.linear(F.linear(x, self.A), self.B) * self.scale
        return out + lora


def _inject_lora(encoder, r=8, alpha=16):
    """Replace attn.qkv, attn.proj, mlp.fc1, mlp.fc2 Linears in each block with LoRA wrappers.
    Everything else in the encoder stays frozen. Returns count injected."""
    n = 0
    for blk in encoder.blocks:
        for owner, attr in ((blk.attn, "qkv"), (blk.attn, "proj"),
                            (blk.mlp, "fc1"), (blk.mlp, "fc2")):
            lin = getattr(owner, attr)
            if isinstance(lin, nn.Linear):
                setattr(owner, attr, LoRALinear(lin, r=r, alpha=alpha))
                n += 1
    return n


def _build_encoder(size=DEFAULT_SIZE, ckpt=DINOV3_CKPT, pretrained=True):
    """Build the vendored (torch-only) DINOv3-B ViT and load the official weights OFFLINE (STRICT).
    Returns (model, embed_dim, grid_size)."""
    H, W = size
    assert H % PATCH == 0 and W % PATCH == 0, f"size {size} must be divisible by {PATCH}"
    m = build_dinov3_vitb16(img_size=(H, W))
    if pretrained:
        assert os.path.exists(ckpt), (
            f"DINOv3-B checkpoint missing at {ckpt} — pre-stage it on a login node first "
            f"(ungated HF: timm/vit_base_patch16_dinov3.lvd1689m -> model.safetensors, 342.58MB).")
        miss, unexp = load_dinov3_weights(m, ckpt, strict=True)  # asserts missing=0 / unexpected=0
        gh, gw = H // PATCH, W // PATCH
        print(f"[dinov3] loaded {ckpt} (missing={len(miss)} unexpected={len(unexp)}) "
              f"grid=({gh},{gw}) embed_dim={m.embed_dim} blocks={len(m.blocks)}", flush=True)
    return m, m.embed_dim, (H // PATCH, W // PATCH)


class _Reassemble(nn.Module):
    """DPT reassemble: 1x1 project token map (C_in -> C_out) then resample to a target stride."""
    def __init__(self, c_in, c_out, factor):
        super().__init__()
        self.proj = nn.Conv2d(c_in, c_out, 1)
        if factor > 1:
            self.resample = nn.ConvTranspose2d(c_out, c_out, kernel_size=factor, stride=factor)
        elif factor == 1:
            self.resample = nn.Identity()
        else:
            s = int(round(1 / factor))
            self.resample = nn.Conv2d(c_out, c_out, kernel_size=3, stride=s, padding=1)

    def forward(self, x):
        return self.resample(self.proj(x))


class _ResidualConvUnit(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.act = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.bn2 = nn.BatchNorm2d(ch)

    def forward(self, x):
        out = self.conv1(self.act(x)); out = self.bn1(out)
        out = self.conv2(self.act(out)); out = self.bn2(out)
        return x + out


class _FusionBlock(nn.Module):
    """DPT feature-fusion: refine current feature, add upsampled deeper feature, refine, upsample x2."""
    def __init__(self, ch):
        super().__init__()
        self.rcu1 = _ResidualConvUnit(ch)
        self.rcu2 = _ResidualConvUnit(ch)
        self.out_conv = nn.Conv2d(ch, ch, 1)

    def forward(self, x, prev=None):
        if prev is not None:
            x = x + F.interpolate(prev, size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = self.rcu2(self.rcu1(x))
        x = self.out_conv(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return x


class DINOv3DPTSeg(nn.Module):
    """REAL DINOv3-B/16 encoder + DPT decoder -> 1-channel valve logits at input resolution.

    enc_mode: 'full' (full fine-tune) or 'lora' (frozen encoder + LoRA adapters on qkv/proj/mlp).
    """
    def __init__(self, size=DEFAULT_SIZE, layers=DPT_LAYERS, feat_ch=256, classes=1,
                 ckpt=DINOV3_CKPT, pretrained=True, enc_mode="full", lora_r=8, lora_alpha=16):
        super().__init__()
        self.size = tuple(size)
        self.layers = tuple(layers)
        self.enc_mode = enc_mode
        self.encoder, embed_dim, self.grid = _build_encoder(size, ckpt, pretrained)
        if enc_mode == "lora":
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            self.n_lora = _inject_lora(self.encoder, r=lora_r, alpha=lora_alpha)
        else:
            self.n_lora = 0
        # All 4 taps are at the SAME 32x56 grid (plain ViT) -> ascending upsample factors build a pyramid.
        factors = [4, 2, 1, 0.5]
        self.reassemble = nn.ModuleList(
            [_Reassemble(embed_dim, feat_ch, f) for f in factors])
        self.fusion = nn.ModuleList([_FusionBlock(feat_ch) for _ in factors])
        self.head = nn.Sequential(
            nn.Conv2d(feat_ch, feat_ch // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(feat_ch // 2), nn.ReLU(inplace=True),
            nn.Conv2d(feat_ch // 2, classes, 1),
        )

    def forward(self, x):
        H, W = x.shape[-2:]
        # ViT needs the fixed built grid; interpolate input to it if caller passes a different size.
        if (H, W) != self.size:
            x_in = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
        else:
            x_in = x
        feats = self.encoder.forward_intermediates(
            x_in, indices=self.layers, norm=True, output_fmt="NCHW",
            intermediates_only=True)  # 4 x (B, embed_dim, 32, 56)
        feats = [r(f) for r, f in zip(self.reassemble, feats)]  # pyramid
        prev = None
        for i in range(len(feats) - 1, -1, -1):
            prev = self.fusion[i](feats[i], prev)
        logits = self.head(prev)
        logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        return logits

    def param_groups(self, lr_enc, lr_dec, wd=1e-4):
        """Discriminative LR: encoder-trainable params get lr_enc, decoder (+LoRA) gets lr_dec.

        In 'full' mode encoder.* trainable -> lr_enc. In 'lora' mode the base encoder is frozen and
        only LoRA A/B are trainable inside encoder.* — those are adapter params, so they belong to
        the decoder-LR group (fresh weights, not pretrained features)."""
        enc_p, dec_p = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_lora = (".A" in n or ".B" in n) and "encoder." in n \
                and n.rsplit(".", 1)[-1] in ("A", "B")
            if n.startswith("encoder.") and not is_lora:
                enc_p.append(p)
            else:
                dec_p.append(p)
        groups = []
        if enc_p:
            groups.append({"params": enc_p, "lr": lr_enc, "weight_decay": wd})
        groups.append({"params": dec_p, "lr": lr_dec, "weight_decay": wd})
        return groups


def build_dinov3_dpt(size=DEFAULT_SIZE, pretrained=True, ckpt=DINOV3_CKPT,
                     enc_mode="full", lora_r=8, lora_alpha=16):
    return DINOv3DPTSeg(size=size, pretrained=pretrained, ckpt=ckpt,
                        enc_mode=enc_mode, lora_r=lora_r, lora_alpha=lora_alpha)
