"""
VolumeFusion (VolF) self-supervised PRETRAIN net for the T1 (cardiac-CT) ablation arm.

Faithful port of Wang et al., "Volume Fusion-Based Self-Supervised Pretraining for 3D
Medical Image Segmentation" (IEEE TIP 2025). Open code = PyMIC self_sup / MIS-FM; compute
nodes have NO internet, so the method is re-implemented from the paper into our nnU-Net
pipeline (NOT pip-installed).

WHY VolF (the 3rd, most-novel ablation arm vs MAE / AnatoMask):
  * VolF's pretext is a *supervised pseudo-SEGMENTATION* (Dice+CE on a discretized fusion
    coefficient map), so it pretrains BOTH the ENCODER AND the DECODER -- exactly the
    decoder transfer that the paper shows MIM/restoration (encoder-only) cannot give.
  * To be apples-to-apples with the MAE/AnatoMask arms on the fine-tune/gate/eval side, the
    pretrain net is THE SAME real nnU-Net `PlainConvUNet` (D011 3d_fullres geometry) our DA5
    fine-tune uses, but with a C=5-class pretrain head. Its `encoder.state_dict()` +
    `decoder.{stages,transpconvs}` therefore load 1:1 STRICT into the DA5 trainer's network;
    only the final per-DS-level seg layers (5-class) are re-init to the 2-class valve task.

METHOD (paper hyperparams, baked as defaults; see Fig.3 + Algorithm 1):
  K = 4 (non-zero fusion classes)  ->  C = K+1 = 5 pseudo-seg classes (alpha in {0,1/4,..,1}).
  r = 0.7 foreground ratio (P[block is background, alpha_b=0] = 1-r).
  block size random in [4x8x8 .. 16x32x32]  (scale aug; per-axis uniform int).
  sub-volume 64x128x128 in the paper; HERE = the D011 labeled 3d_fullres patch (112x128x160)
    so the pretrained net sees the fine-tune's native field (avoids the 1mm spacing-mismatch
    cliff -- the campaign's standing rule for these pretrains).
  Fusion: X = alpha*I_fg + (1-alpha)*I_bg ;  pseudo-label Y = K*alpha in {0..K}.
  Loss = (Dice + CE)/2 over the C classes.

forward(I_fg, I_bg) -> (deep_supervision logits list for X, Y)  where X,Y are built here.
"""
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dynamic_network_architectures.architectures.unet import PlainConvUNet
from mt_pretrain_model import load_d011_arch, D011_PLANS

# VolF pretext class count: C = K+1 (the discretized fusion categories incl. background 0).
VOLF_K = 4
VOLF_C = VOLF_K + 1          # 5


def _patch_size(plans_path=D011_PLANS):
    return tuple(json.load(open(plans_path))["configurations"]["3d_fullres"]["patch_size"])


# ---------------------------------------------------------------------------------------
# Block-wise discretized fusion coefficient map  (paper Sec. III-C, Algorithm 1 lines 9-15)
# ---------------------------------------------------------------------------------------
def make_alpha(shape, K=VOLF_K, r=0.7,
               block_min=(4, 8, 8), block_max=(16, 32, 32), rng=None):
    """Discretized block-wise fusion coefficient map alpha in {0, 1/K, ..., K/K}^(D,H,W).

    Each non-overlapping block b (random block size, per-call scale aug) gets a coefficient:
      alpha_b = 0           with prob (1-r)        -> background block
      alpha_b = randint(1,K)/K  with prob r        -> foreground block (uniform over {1..K}/K)
    Built on a coarse block grid then nearest-upsampled to (D,H,W), so coefficients are
    piecewise-constant over contiguous cubelets (the paper's block-wise structure).
    Returns float32 alpha (D,H,W) with values exactly in {0, 1/K, ..., 1}.
    """
    if rng is None:
        rng = np.random
    z, y, x = shape
    bz = int(rng.randint(block_min[0], block_max[0] + 1))
    by = int(rng.randint(block_min[1], block_max[1] + 1))
    bx = int(rng.randint(block_min[2], block_max[2] + 1))
    gz, gy, gx = (z + bz - 1) // bz, (y + by - 1) // by, (x + bx - 1) // bx
    # per-block integer class in {0..K}: 0 = background (prob 1-r); else uniform 1..K (prob r).
    is_fg = (rng.random_sample((gz, gy, gx)) < r)
    cls = np.where(is_fg, rng.randint(1, K + 1, size=(gz, gy, gx)), 0).astype(np.int64)  # {0..K}
    # upsample the coarse block grid to full res by nearest (tile each block)
    cls_full = np.kron(cls, np.ones((bz, by, bx), dtype=np.int64))[:z, :y, :x]
    alpha = (cls_full.astype(np.float32)) / float(K)        # {0,1/K,..,1}
    return alpha, cls_full                                   # cls_full = Y = K*alpha in {0..K}


def fuse(I_fg, I_bg, alpha):
    """X = alpha*I_fg + (1-alpha)*I_bg   (paper Eq.1). All tensors (B,1,D,H,W); alpha (B,1,D,H,W)."""
    return alpha * I_fg + (1.0 - alpha) * I_bg


# ---------------------------------------------------------------------------------------
# Pseudo-segmentation loss  L = (Dice + CE)/2   over C classes  (paper Eqs. 3-5)
# ---------------------------------------------------------------------------------------
def _softmax_dice_ce(logits, target, C=VOLF_C, eps=1e-5):
    """logits (B,C,...) ; target (B,...) int64 in {0..C-1}. Returns (Dice+CE)/2 (scalar)."""
    ce = F.cross_entropy(logits, target)
    p = torch.softmax(logits, dim=1)
    t1h = F.one_hot(target.clamp(0, C - 1), C).movedim(-1, 1).to(p.dtype)  # (B,C,...)
    dims = tuple(range(2, p.dim()))
    inter = (p * t1h).sum(dims)
    denom = (p + t1h).sum(dims)
    dice = 1.0 - ((2.0 * inter + eps) / (denom + eps)).mean()
    return 0.5 * (dice + ce)


class VolFNet(nn.Module):
    """Real D011 PlainConvUNet (encoder + decoder) with a C=VOLF_C-class pretext head.

    The whole net is pretrained by the VolF pseudo-segmentation task. At fine-tune the
    encoder + decoder.{stages,transpconvs} load STRICT into the DA5 PlainConvUNet; only the
    5-class seg_layers are re-init to 2-class valve (see mt_volf_export / the PreInit_ED trainer).
    """

    def __init__(self, plans_path=D011_PLANS, K=VOLF_K, r=0.7,
                 block_min=(4, 8, 8), block_max=(16, 32, 32)):
        super().__init__()
        self.arch = load_d011_arch(plans_path)
        self.K = int(K)
        self.C = self.K + 1
        self.r = float(r)
        self.block_min = tuple(int(b) for b in block_min)
        self.block_max = tuple(int(b) for b in block_max)
        # the SAME real nnU-Net network the fine-tune uses, but C-class pretext head + DS on
        # (so the decoder is supervised at every resolution -> full decoder transfer).
        self.net = PlainConvUNet(
            input_channels=1, n_stages=self.arch["n_stages"],
            features_per_stage=self.arch["features_per_stage"], conv_op=nn.Conv3d,
            kernel_sizes=self.arch["kernel_sizes"], strides=self.arch["strides"],
            n_conv_per_stage=self.arch["n_conv_per_stage"], num_classes=self.C,
            n_conv_per_stage_decoder=self.arch["n_conv_per_stage_decoder"], conv_bias=True,
            norm_op=nn.InstanceNorm3d, norm_op_kwargs={"affine": True, "eps": 1e-5},
            dropout_op=None, nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True},
            deep_supervision=True)

    # ---- alpha / fusion / pseudo-label, built per-batch on the input device ----
    def build_fused(self, I_fg, I_bg, generator_seed=None):
        """Given two image batches (B,1,D,H,W) -> (X fused input, Y pseudo-label int64 (B,D,H,W)).
        alpha is drawn per-sample (independent block layout per volume)."""
        B = I_fg.shape[0]
        dhw = tuple(I_fg.shape[-3:])
        rng = np.random.RandomState(generator_seed) if generator_seed is not None else np.random
        alphas, ys = [], []
        for _ in range(B):
            a, y = make_alpha(dhw, K=self.K, r=self.r,
                              block_min=self.block_min, block_max=self.block_max, rng=rng)
            alphas.append(a); ys.append(y)
        alpha = torch.from_numpy(np.stack(alphas)[:, None]).to(I_fg)          # (B,1,D,H,W) float
        Y = torch.from_numpy(np.stack(ys)).to(device=I_fg.device, dtype=torch.long)  # (B,D,H,W)
        X = fuse(I_fg, I_bg, alpha)
        return X, Y

    def forward(self, I_fg, I_bg, generator_seed=None):
        X, Y = self.build_fused(I_fg, I_bg, generator_seed=generator_seed)
        logits = self.net(X)            # deep supervision -> list (finest first), or tensor if DS off
        return logits, Y

    # deep-supervision weighting identical to nnU-Net DA5 (1, 1/2, 1/4, ... ; last level dropped)
    def ds_weights(self, n_outputs):
        w = np.array([1 / (2 ** i) for i in range(n_outputs)], dtype=np.float64)
        if n_outputs > 1:
            w[-1] = 0.0
        w = w / w.sum()
        return w

    def loss(self, logits, Y):
        """(Dice+CE)/2 summed over the deep-supervision pyramid (nnU-Net DS weighting).
        Y is downsampled (nearest) to each DS level's spatial size."""
        if not isinstance(logits, (list, tuple)):
            logits = [logits]
        w = self.ds_weights(len(logits))
        total = 0.0
        for wi, lg in zip(w, logits):
            if wi == 0.0:
                continue
            if lg.shape[-3:] != Y.shape[-3:]:
                yt = F.interpolate(Y[:, None].float(), size=lg.shape[-3:], mode="nearest")[:, 0].long()
            else:
                yt = Y
            total = total + float(wi) * _softmax_dice_ce(lg, yt, C=self.C)
        return total


def build_volf(plans_path=D011_PLANS, K=VOLF_K, r=0.7,
               block_min=(4, 8, 8), block_max=(16, 32, 32)):
    return VolFNet(plans_path=plans_path, K=K, r=r, block_min=block_min, block_max=block_max)


# ---------------------------------------------------------------------------------------
# TRANSFER EXPORT: encoder + decoder body (seg_layers dropped) -> loadable into DA5 net.
# We save TWO artifacts so STAGE-2 can strict-load both submodules:
#   encoder.pt  = net.encoder.state_dict()                 (96 keys; -> DA5 network.encoder)
#   decoder.pt  = net.decoder.state_dict() MINUS seg_layers.* and the redundant `encoder.*`
#                 back-reference (-> DA5 network.decoder, strict over {stages,transpconvs}).
# The 5-class seg_layers are intentionally EXCLUDED (re-init to 2-class valve at fine-tune).
# ---------------------------------------------------------------------------------------
def decoder_transfer_state_dict(net_module):
    """decoder.state_dict() with seg_layers.* and encoder.* (the back-ref) removed.
    What remains = decoder.stages.* + decoder.transpconvs.* (the transferable decoder body)."""
    dec_sd = net_module.decoder.state_dict()
    out = {}
    for k, v in dec_sd.items():
        if k.startswith("seg_layers."):
            continue                       # 5-class heads -> re-init for 2-class valve
        if k.startswith("encoder."):
            continue                       # redundant back-ref to the encoder module
        out[k] = v
    return out


def export_artifacts(net, out_dir):
    import os
    enc = net.net.encoder.state_dict()
    dec_body = decoder_transfer_state_dict(net.net)
    torch.save(enc, os.path.join(out_dir, "encoder.pt"))
    torch.save(dec_body, os.path.join(out_dir, "decoder.pt"))
    return enc, dec_body


if __name__ == "__main__":
    patch = _patch_size()
    print("patch:", patch, "K:", VOLF_K, "C:", VOLF_C)
    m = build_volf()
    print("encoder keys:", len(m.net.encoder.state_dict()),
          "decoder keys:", len(m.net.decoder.state_dict()),
          "decoder-transfer keys:", len(decoder_transfer_state_dict(m.net)))
    Ifg = torch.randn(2, 1, *patch); Ibg = torch.randn(2, 1, *patch)
    logits, Y = m(Ifg, Ibg, generator_seed=0)
    n_out = len(logits) if isinstance(logits, (list, tuple)) else 1
    top = logits[0] if isinstance(logits, (list, tuple)) else logits
    print("DS outputs:", n_out, "top logits:", tuple(top.shape), "Y:", tuple(Y.shape),
          "Y uniq:", sorted(set(Y.unique().tolist())))
    loss = m.loss(logits, Y)
    print("loss:", float(loss), "finite:", bool(torch.isfinite(loss)))
