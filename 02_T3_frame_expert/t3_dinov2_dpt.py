"""L09 — DINOv2-B (LVD-142M SSL-ViT) + DPT decoder standalone T3 student.

OUTSIDE SMP (SMP 0.3.3 ships zero ViT encoders; upgrading risks the protected pipeline).
Encoder = timm `vit_base_patch14_dinov2.lvd142m` (patch14, embed_dim 768), loaded OFFLINE
from the pre-cached Facebook checkpoint (~/.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth)
— HF hub is unreachable on compute nodes, so we bypass timm's pretrained=True (HF path) and
build pretrained=False, then resample pos_embed to the target grid and load manually.

Decoder = DPT (Dense Prediction Transformer, Ranftl ICCV'21) reassembly + fusion head over 4
intermediate ViT layers -> 1-channel valve logits at full input resolution. Native-CNN-free.

Resolution: 518x896 (37x64 patch grid; both divisible by 14). Closest patch14-valid size to the
base pipeline's 512x896 (survey's T3-023 resolution-regression note honored).

Discriminative LR (load-bearing per survey / the mit_b5 collapse trap): encoder ~1e-5, decoder ~2e-4
via `param_groups(lr_enc, lr_dec)`.
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# DINOv2 uses ImageNet mean/std — SAME as the eff-b5 T3 pipeline (t3_dataset.IMAGENET_MEAN/STD),
# so the existing dataloader normalization is byte-compatible.
_CKPT_NAME = "dinov2_vitb14_pretrain.pth"


def _resolve_ckpt():
    """Resolve the pre-cached DINOv2-B checkpoint account-independently: shared-tree
    $TORCH_HOME/hub/checkpoints first (shared project tree), then ~/.cache.

    ADDITIVE override (on-domain continued-DINO arm — sibling of DINOV3_CKPT_OVERRIDE):
    if env DINOV2_CKPT_OVERRIDE points at an existing file, use it as the backbone init (the adapted
    on-domain SSL backbone, saved by t3_dinov2_ssl_pretrain.py). Default unset => identical to the
    original LVD-142M resolution, so the frozen off-the-shelf pipeline is byte-unaffected."""
    ov = os.environ.get("DINOV2_CKPT_OVERRIDE", "").strip()
    if ov and os.path.exists(ov):
        return ov
    cands = []
    th = os.environ.get("TORCH_HOME")
    if th:
        cands.append(os.path.join(th, "hub", "checkpoints", _CKPT_NAME))
    cands.append(os.path.expanduser(f"~/.cache/torch/hub/checkpoints/{_CKPT_NAME}"))
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[0]  # first (shared-tree) as the canonical target for the error message


DINOV2_CKPT = _resolve_ckpt()
# 518x896 -> 37x64 patch grid (patch14). Must be divisible by 14 on both dims.
DEFAULT_SIZE = (518, 896)
PATCH = 14
# ViT-B intermediate block indices tapped for DPT (shallow->deep), 0-indexed over 12 blocks.
DPT_LAYERS = (2, 5, 8, 11)


def _build_encoder(size=DEFAULT_SIZE, ckpt=DINOV2_CKPT, pretrained=True):
    """Build a timm DINOv2-B ViT at the target size, load the cached FB weights OFFLINE
    (resampling pos_embed to the target grid). Returns (model, embed_dim, grid_size)."""
    import timm
    from timm.models.vision_transformer import checkpoint_filter_fn
    from timm.layers import resample_abs_pos_embed
    H, W = size
    assert H % PATCH == 0 and W % PATCH == 0, f"size {size} must be divisible by {PATCH}"
    m = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=False,
                          num_classes=0, img_size=(H, W))
    if pretrained:
        assert os.path.exists(ckpt), (
            f"DINOv2-B checkpoint missing at {ckpt} — pre-cache it on a login node first "
            f"(dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth).")
        obj = torch.load(ckpt, map_location="cpu")
        if isinstance(obj, dict) and obj.get("dinov2b_timm_adapted"):
            # on-domain continued-DINO adapted backbone (t3_dinov2_ssl_pretrain.py): the state_dict is
            # ALREADY timm-native (saved from a timm vit_base_patch14_dinov2 encoder) — do NOT run
            # checkpoint_filter_fn again; only pos_embed differs by the SSL-pretrain grid (16x16) and
            # is resampled below to this model's grid. The off-the-shelf branch (raw FB state_dict, no
            # marker) is byte-UNCHANGED.
            sd = dict(obj["state_dict"]); adapted = True
        else:
            sd = checkpoint_filter_fn(obj, m)     # convert DINOv2 naming -> timm ViT
            adapted = False
        # resample native (+1 cls) pos_embed -> model grid (H/14, W/14)
        sd["pos_embed"] = resample_abs_pos_embed(
            sd["pos_embed"], new_size=list(m.patch_embed.grid_size),
            num_prefix_tokens=m.num_prefix_tokens, verbose=False)
        miss, unexp = m.load_state_dict(sd, strict=False)
        # pos_embed resampled; everything else must match exactly.
        assert len(unexp) == 0, f"unexpected keys loading DINOv2-B: {unexp[:8]}"
        # only allow head-related missing (num_classes=0 => head is Identity, no head keys)
        bad = [k for k in miss if not k.startswith("head")]
        assert len(bad) == 0, f"missing (non-head) keys loading DINOv2-B: {bad[:8]}"
        print(f"[dinov2] loaded {ckpt}{' (ADAPTED on-domain)' if adapted else ''} "
              f"(missing={len(miss)} unexpected={len(unexp)}) "
              f"grid={m.patch_embed.grid_size} embed_dim={m.embed_dim}", flush=True)
    return m, m.embed_dim, m.patch_embed.grid_size


class _Reassemble(nn.Module):
    """DPT reassemble: 1x1 project token map (C_in -> C_out) then resample to a target
    stride. `factor` >1 upsamples (transpose conv), =1 keeps, <1 downsamples (strided conv)."""
    def __init__(self, c_in, c_out, factor):
        super().__init__()
        self.proj = nn.Conv2d(c_in, c_out, 1)
        if factor > 1:
            self.resample = nn.ConvTranspose2d(c_out, c_out, kernel_size=factor, stride=factor)
        elif factor == 1:
            self.resample = nn.Identity()
        else:  # factor 1/2 -> stride-2 conv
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


class DINOv2DPTSeg(nn.Module):
    """DINOv2-B encoder + DPT decoder -> 1-channel valve logits at input resolution."""
    def __init__(self, size=DEFAULT_SIZE, layers=DPT_LAYERS, feat_ch=256, classes=1,
                 ckpt=DINOV2_CKPT, pretrained=True):
        super().__init__()
        self.size = tuple(size)
        self.layers = tuple(layers)
        self.encoder, embed_dim, self.grid = _build_encoder(size, ckpt, pretrained)
        # DPT reassemble factors (shallow layer -> high res). All taps are at the SAME grid
        # (37x64) for a plain ViT, so use ascending upsample factors 4,2,1,0.5 to build a pyramid.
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
        feats = self.encoder.get_intermediate_layers(
            x_in, n=self.layers, reshape=True, norm=True)  # 4 x (B, embed_dim, 37, 64)
        feats = [r(f) for r, f in zip(self.reassemble, feats)]  # pyramid
        # fuse deepest -> shallowest
        prev = None
        for i in range(len(feats) - 1, -1, -1):
            prev = self.fusion[i](feats[i], prev)
        logits = self.head(prev)
        logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        return logits

    def param_groups(self, lr_enc, lr_dec, wd=1e-4):
        """Discriminative LR: encoder (pretrained DINOv2) gets lr_enc, everything else lr_dec."""
        enc_p, dec_p = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (enc_p if n.startswith("encoder.") else dec_p).append(p)
        return [
            {"params": enc_p, "lr": lr_enc, "weight_decay": wd},
            {"params": dec_p, "lr": lr_dec, "weight_decay": wd},
        ]


def build_dinov2_dpt(size=DEFAULT_SIZE, pretrained=True, ckpt=DINOV2_CKPT):
    return DINOv2DPTSeg(size=size, pretrained=pretrained, ckpt=ckpt)
