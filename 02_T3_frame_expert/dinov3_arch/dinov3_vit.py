"""Self-contained, torch-ONLY DINOv3 ViT-B/16 (LVD-1689M) encoder.

WHY THIS EXISTS
---------------
The deployed T3 SMP/eff-b5 cluster pipeline pins `timm==0.9.2`, which has NO DINOv3
architecture. Upgrading timm on the (offline) compute nodes risks that protected pipeline.
So we VENDOR the DINOv3-B forward path as a standalone module that imports with ONLY
`torch` (+ optional `safetensors` for weight loading) — the cluster can train/infer this
WITHOUT touching its timm 0.9.2.

FAITHFULNESS
------------
The math (RoPE, EvaAttention, EvaBlock, patch-embed, LayerScale, register tokens, the
`forward_intermediates` NCHW tap used by the DPT decoder) is transcribed VERBATIM from
`timm==1.0.27` (`timm.models.eva` + `timm.layers.pos_embed_sincos`), restricted to the exact
config path of `vit_base_patch16_dinov3.lvd1689m`:

    patch16, embed_dim 768, depth 12, heads 12, qkv_bias=False (fused, no bias),
    init_values=1e-5 (LayerScale gamma_1/gamma_2), rope_type='dinov3', rope_temperature=100,
    rope_rotate_half=True, use_abs_pos_emb=False (pos_embed=None), num_reg_tokens=4,
    no_embed_class=False, patch_drop=None, rope_mixed=False, norm_pre=Identity,
    LayerNorm(eps=1e-5), is_fast_norm()=False (plain F.layer_norm).

Config path pieces that DINOv3-B does NOT use (abs pos-embed resample, patch dropout,
SwiGLU/GluMlp, AttentionPoolLatent, rope_mixed, EvaBlockPostNorm) are intentionally omitted.

The state_dict key layout matches timm exactly (patch_embed.proj, cls_token, reg_token,
blocks.N.{norm1,attn.qkv,attn.proj,gamma_1,norm2,mlp.fc1,mlp.fc2,gamma_2}, norm) so the
official DINOv3-B checkpoint loads STRICT (missing=0 / unexpected=0). The RoPE `periods`
buffer is non-persistent (regenerated at init, float32) — same as timm; it is NOT a
state_dict key, so it does not affect the strict-load count.

A numerical-equivalence test against timm 1.0.27 (build_dinov3_and_verify) confirms this
vendor reproduces timm's `forward_intermediates` to < 1e-4 max-abs.
"""
import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# RoPE (DINOv3 variant) — verbatim from timm.layers.pos_embed_sincos
# ---------------------------------------------------------------------------
def rope_rotate_half(x: torch.Tensor) -> torch.Tensor:
    # x:   [ x0  x1  x2  x3  x4  x5]  ->  out: [-x3 -x4 -x5  x0  x1  x2]
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rot_embed_cat(x: torch.Tensor, emb: torch.Tensor, half: bool = False) -> torch.Tensor:
    sin_emb, cos_emb = emb.chunk(2, -1)
    if half:
        return x * cos_emb + rope_rotate_half(x) * sin_emb
    # interleaved layout (unused for DINOv3 rotate_half=True, kept for faithfulness)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    rot = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return x * cos_emb + rot * sin_emb


def make_coords_dinov3(
    height: int,
    width: int,
    normalize_coords: str = "separate",
    grid_indexing: str = "ij",
    grid_offset: float = 0.0,
    device: torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Coordinate grid matching the original DINOv3 RopePositionEmbedding. Returns (HW,2) in [-1,1]."""
    coords_h = torch.arange(0.5, height, device=device, dtype=torch.float32) + grid_offset
    coords_w = torch.arange(0.5, width, device=device, dtype=torch.float32) + grid_offset
    if normalize_coords == "max":
        denom = float(max(height, width)); h_denom = denom; w_denom = denom
    elif normalize_coords == "min":
        denom = float(min(height, width)); h_denom = denom; w_denom = denom
    elif normalize_coords == "separate":
        h_denom = float(height); w_denom = float(width)
    else:
        raise ValueError(f"Unknown normalize_coords: {normalize_coords}")
    coords_h = (coords_h / h_denom).to(dtype)
    coords_w = (coords_w / w_denom).to(dtype)
    if grid_indexing == "xy":
        grid_w, grid_h = torch.meshgrid(coords_w, coords_h, indexing="xy")
        coords = torch.stack([grid_h, grid_w], dim=-1)
    else:
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)
    coords = coords.flatten(0, 1)
    coords = 2.0 * coords - 1.0
    return coords


class RotaryEmbeddingDinoV3(nn.Module):
    """RoPE for the timm DinoV3 port, numerically matching the original.

    Restricted to the DINOv3-B usage: temperature-schedule periods, rotate_half=True,
    normalize_coords='separate', grid_indexing='ij', grid_offset=0, no train-time coord augs,
    no cached feat_shape (embeddings created per forward for the dynamic input grid).
    """

    def __init__(
        self,
        dim: int,
        temperature: float = 100.0,
        normalize_coords: str = "separate",
        grid_offset: float = 0.0,
        grid_indexing: str = "ij",
        rotate_half: bool = True,
    ):
        super().__init__()
        self.dim = dim  # == head_dim
        self.temperature = float(temperature)
        self.normalize_coords = normalize_coords
        self.grid_offset = grid_offset
        self.grid_indexing = grid_indexing
        self.rotate_half = rotate_half
        self.feat_shape = None
        # periods is a NON-persistent buffer (regenerated at init in float32) — matches timm;
        # not a state_dict key.
        self.register_buffer("periods", torch.empty(dim // 4), persistent=False)
        self.pos_embed_cached = None
        self._init_buffers()

    def _init_buffers(self) -> None:
        self.periods.copy_(self._compute_periods())

    def _compute_periods(self, device="cpu", dtype=torch.float32) -> torch.Tensor:
        dim = self.dim // 4
        exponents = 2.0 * torch.arange(dim, device="cpu", dtype=torch.float32) / (self.dim // 2)
        periods = self.temperature ** exponents
        return periods.to(device=device, dtype=dtype)

    def _get_pos_embed_from_coords(self, coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dim = self.dim // 4
        device = self.periods.device
        dtype = self.periods.dtype
        assert self.periods.numel() == dim
        coords = coords[:, :, None].to(device=device, dtype=dtype)
        angles = 2 * math.pi * coords / self.periods[None, None, :]
        angles = angles.flatten(1)  # (HW, dim//2)
        if self.rotate_half:
            angles = angles.tile(2)  # (HW, dim)
        else:
            angles = angles.repeat_interleave(2, dim=-1)
        return torch.sin(angles), torch.cos(angles)

    def _create_embed(self, feat_shape: List[int]) -> torch.Tensor:
        H, W = feat_shape
        coords = make_coords_dinov3(
            H, W,
            normalize_coords=self.normalize_coords,
            grid_indexing=self.grid_indexing,
            grid_offset=self.grid_offset,
        )
        sin, cos = self._get_pos_embed_from_coords(coords)
        return torch.cat([sin, cos], dim=-1)  # (HW, 2*dim)

    def get_embed(self, shape: Optional[List[int]] = None) -> torch.Tensor:
        assert shape is not None, "dynamic input grid: shape must be provided"
        return self._create_embed(shape)


# ---------------------------------------------------------------------------
# PatchEmbed (NHWC output, dynamic size) — restricted from timm.layers.patch_embed
# ---------------------------------------------------------------------------
class PatchEmbed(nn.Module):
    def __init__(self, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)

    def dynamic_feat_size(self, img_size: Tuple[int, int]) -> Tuple[int, int]:
        return img_size[0] // self.patch_size[0], img_size[1] // self.patch_size[1]

    def forward(self, x):
        B, C, H, W = x.shape
        assert H % self.patch_size[0] == 0 and W % self.patch_size[1] == 0, \
            f"input {H}x{W} not divisible by patch {self.patch_size}"
        x = self.proj(x)                       # (B, D, H/ps, W/ps)
        x = x.permute(0, 2, 3, 1)              # NHWC  (matches timm output_fmt=NHWC, flatten=False)
        return x


# ---------------------------------------------------------------------------
# EvaAttention (fused qkv, no-bias, RoPE on non-prefix tokens) — from timm.models.eva
# ---------------------------------------------------------------------------
class EvaAttention(nn.Module):
    def __init__(self, dim, num_heads=12, num_prefix_tokens=5, rotate_half=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        attn_dim = self.head_dim * self.num_heads
        self.scale = self.head_dim ** -0.5
        self.num_prefix_tokens = num_prefix_tokens
        self.rotate_half = rotate_half
        # DINOv3-B: qkv fused, NO bias
        self.qkv = nn.Linear(dim, attn_dim * 3, bias=False)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        self.attn_drop = nn.Dropout(0.0)
        self.norm = nn.Identity()              # scale_norm=False for DINOv3-B
        self.proj = nn.Linear(attn_dim, dim, bias=True)
        self.proj_drop = nn.Dropout(0.0)

    def forward(self, x, rope: Optional[torch.Tensor] = None,
                attn_mask: Optional[torch.Tensor] = None, is_causal: bool = False):
        B, N, C = x.shape
        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)                # B, heads, N, head_dim
        q, k = self.q_norm(q), self.k_norm(k)
        if rope is not None:
            npt = self.num_prefix_tokens
            half = self.rotate_half
            q = torch.cat([q[:, :, :npt, :], apply_rot_embed_cat(q[:, :, npt:, :], rope, half=half)], dim=2).type_as(v)
            k = torch.cat([k[:, :, :npt, :], apply_rot_embed_cat(k[:, :, npt:, :], rope, half=half)], dim=2).type_as(v)
        # Use SDPA (numerically equivalent to timm's fused path; timm uses fused when available).
        x = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.attn_drop.p if self.training else 0.0, is_causal=is_causal)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.norm(x)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# ---------------------------------------------------------------------------
# Mlp (standard ViT MLP) — from timm.layers.mlp
# ---------------------------------------------------------------------------
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, act_layer=nn.GELU):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = act_layer()
        self.drop1 = nn.Dropout(0.0)
        self.norm = nn.Identity()
        self.fc2 = nn.Linear(hidden_features, in_features, bias=True)
        self.drop2 = nn.Dropout(0.0)

    def forward(self, x):
        x = self.fc1(x); x = self.act(x); x = self.drop1(x)
        x = self.norm(x); x = self.fc2(x); x = self.drop2(x)
        return x


# ---------------------------------------------------------------------------
# EvaBlock (pre-norm, LayerScale gamma_1/gamma_2) — from timm.models.eva
# ---------------------------------------------------------------------------
class EvaBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, init_values=1e-5,
                 num_prefix_tokens=5, rotate_half=True, norm_eps=1e-5):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
        self.attn = EvaAttention(dim, num_heads=num_heads,
                                 num_prefix_tokens=num_prefix_tokens, rotate_half=rotate_half)
        self.gamma_1 = nn.Parameter(init_values * torch.ones(dim))
        self.drop_path1 = nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=norm_eps)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.gamma_2 = nn.Parameter(init_values * torch.ones(dim))
        self.drop_path2 = nn.Identity()

    def forward(self, x, rope=None, attn_mask=None, is_causal=False):
        x = x + self.drop_path1(self.gamma_1 * self.attn(self.norm1(x), rope=rope,
                                                         attn_mask=attn_mask, is_causal=is_causal))
        x = x + self.drop_path2(self.gamma_2 * self.mlp(self.norm2(x)))
        return x


def _feature_take_indices(num_blocks: int, indices) -> Tuple[List[int], int]:
    if indices is None:
        indices = num_blocks
    if isinstance(indices, int):
        take = [num_blocks - indices + i for i in range(indices)]
    else:
        take = []
        for i in indices:
            idx = num_blocks + i if i < 0 else i
            assert 0 <= idx < num_blocks, f"feature index {idx} out of range"
            take.append(idx)
    return take, max(take)


# ---------------------------------------------------------------------------
# Eva container (DINOv3-B/16 config path only)
# ---------------------------------------------------------------------------
class DinoV3ViT(nn.Module):
    """Standalone DINOv3 ViT-B/16 encoder. Mirrors timm's `Eva` for the DINOv3-B config.

    state_dict keys match timm exactly => official checkpoint loads STRICT.
    """
    def __init__(self, img_size=(512, 896), patch_size=16, in_chans=3, embed_dim=768,
                 depth=12, num_heads=12, mlp_ratio=4.0, init_values=1e-5,
                 num_reg_tokens=4, rope_temperature=100.0, rope_rotate_half=True, norm_eps=1e-5):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_prefix_tokens = 1 + num_reg_tokens  # cls + reg
        self.grad_checkpointing = False
        self.patch_embed = PatchEmbed(patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.reg_token = nn.Parameter(torch.zeros(1, num_reg_tokens, embed_dim)) if num_reg_tokens else None
        self.pos_drop = nn.Dropout(0.0)
        self.norm_pre = nn.Identity()
        head_dim = embed_dim // num_heads
        self.rope = RotaryEmbeddingDinoV3(
            dim=head_dim, temperature=rope_temperature, normalize_coords="separate",
            grid_offset=0.0, grid_indexing="ij", rotate_half=rope_rotate_half)
        self.blocks = nn.ModuleList([
            EvaBlock(embed_dim, num_heads, mlp_ratio=mlp_ratio, init_values=init_values,
                     num_prefix_tokens=self.num_prefix_tokens, rotate_half=rope_rotate_half,
                     norm_eps=norm_eps)
            for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        # NOTE: no pos_embed (use_abs_pos_emb=False), no patch_drop, no head.

    def set_grad_checkpointing(self, enable: bool = True):
        self.grad_checkpointing = enable

    @property
    def patch_size(self):
        return self.patch_embed.patch_size

    def _pos_embed(self, x) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x is NHWC from patch_embed (dynamic_img_size path)
        B, H, W, C = x.shape
        x = x.view(B, -1, C)
        rot_pos_embed = self.rope.get_embed(shape=(H, W))
        to_cat = []
        if self.cls_token is not None:
            to_cat.append(self.cls_token.expand(x.shape[0], -1, -1))
        if self.reg_token is not None:
            to_cat.append(self.reg_token.expand(x.shape[0], -1, -1))
        # no_embed_class=False: concat prefix, then (would add pos_embed if present — it's None)
        if to_cat:
            x = torch.cat(to_cat + [x], dim=1)
        x = self.pos_drop(x)
        return x, rot_pos_embed

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        x, rot_pos_embed = self._pos_embed(x)
        x = self.norm_pre(x)
        for blk in self.blocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                x = torch.utils.checkpoint.checkpoint(blk, x, rot_pos_embed, use_reentrant=False)
            else:
                x = blk(x, rope=rot_pos_embed)
        x = self.norm(x)
        return x

    def forward_intermediates(
        self,
        x: torch.Tensor,
        indices: Optional[Union[int, List[int]]] = None,
        norm: bool = False,
        output_fmt: str = "NCHW",
        intermediates_only: bool = True,
    ):
        assert output_fmt in ("NCHW", "NLC")
        reshape = output_fmt == "NCHW"
        intermediates = []
        take_indices, max_index = _feature_take_indices(len(self.blocks), indices)
        B, _, height, width = x.shape
        x = self.patch_embed(x)
        x, rot_pos_embed = self._pos_embed(x)
        x = self.norm_pre(x)
        for i, blk in enumerate(self.blocks):
            if self.grad_checkpointing and not torch.jit.is_scripting():
                x = torch.utils.checkpoint.checkpoint(blk, x, rot_pos_embed, use_reentrant=False)
            else:
                x = blk(x, rope=rot_pos_embed)
            if i in take_indices:
                intermediates.append(self.norm(x) if norm else x)
        # strip prefix tokens (cls + reg), keep spatial
        intermediates = [y[:, self.num_prefix_tokens:] for y in intermediates]
        if reshape:
            H, W = self.patch_embed.dynamic_feat_size((height, width))
            intermediates = [y.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous() for y in intermediates]
        if intermediates_only:
            return intermediates
        x = self.norm(x)
        return x, intermediates

    def forward_ssl(self, x, masks=None, mask_token=None):
        """SSL forward (DINO/iBOT continued-pretrain). ADDITIVE — does not touch state_dict or the
        existing forward paths used by the DPT student, so the frozen off-the-shelf pipeline is
        unaffected.

        Args:
            x:          (B, 3, H, W) crop batch (H,W divisible by patch).
            masks:      (B, N) bool patch-mask (N = (H/ps)*(W/ps), row-major to match _pos_embed's
                        NHWC->(B,N,C) flatten); True positions are replaced by mask_token (iBOT).
            mask_token: (1, 1, C) learnable mask embedding OWNED BY THE SSL WRAPPER (kept out of this
                        module so the LVD strict-load stays 0/0).
        Returns:
            cls_token:     (B, C)      post-final-norm CLS representation (== x_norm_clstoken)
            patch_tokens:  (B, N, C)   post-final-norm patch representations (== x_norm_patchtokens)
        """
        x = self.patch_embed(x)                     # NHWC (B, h, w, C)
        B, h, w, C = x.shape
        if masks is not None and mask_token is not None:
            xf = x.reshape(B, h * w, C)
            m = masks.to(torch.bool).unsqueeze(-1)  # (B, N, 1)
            xf = torch.where(m, mask_token.to(xf.dtype), xf)
            x = xf.reshape(B, h, w, C)
        x, rot_pos_embed = self._pos_embed(x)       # prepends cls+reg, returns RoPE embed
        x = self.norm_pre(x)
        for blk in self.blocks:
            if self.grad_checkpointing and not torch.jit.is_scripting():
                x = torch.utils.checkpoint.checkpoint(blk, x, rot_pos_embed, use_reentrant=False)
            else:
                x = blk(x, rope=rot_pos_embed)
        x = self.norm(x)
        cls_token = x[:, 0]
        patch_tokens = x[:, self.num_prefix_tokens:]
        return cls_token, patch_tokens

    def forward(self, x):
        return self.forward_features(x)


def build_dinov3_vitb16(img_size=(512, 896)) -> DinoV3ViT:
    """DINOv3 ViT-B/16 (LVD-1689M) with the official config. pretrained=False (load weights separately)."""
    return DinoV3ViT(
        img_size=img_size, patch_size=16, in_chans=3, embed_dim=768, depth=12, num_heads=12,
        mlp_ratio=4.0, init_values=1.0e-5, num_reg_tokens=4, rope_temperature=100.0,
        rope_rotate_half=True, norm_eps=1e-5)


def load_dinov3_weights(model: DinoV3ViT, weight_path: str, strict: bool = True):
    """Load the official DINOv3-B state_dict (.safetensors or .pth) into the vendored model.

    Returns (missing, unexpected). With the official checkpoint these are both empty.
    """
    import os
    if weight_path.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(weight_path)
    else:
        sd = torch.load(weight_path, map_location="cpu")
        if isinstance(sd, dict) and "model" in sd and "cls_token" not in sd:
            sd = sd["model"]
    miss, unexp = model.load_state_dict(sd, strict=False)
    # RoPE periods is non-persistent (not in checkpoint) — not counted as "missing" here since
    # our model registered it non-persistent too; verify nothing real is missing.
    real_missing = [k for k in miss]
    if strict:
        assert len(real_missing) == 0, f"missing keys: {real_missing[:10]}"
        assert len(unexp) == 0, f"unexpected keys: {list(unexp)[:10]}"
    return real_missing, list(unexp)
