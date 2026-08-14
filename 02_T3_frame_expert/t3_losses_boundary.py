"""Boundary / HD-aware loss terms for Task-3, added to the existing BCE+Dice.

T3 has a HARD no-post-proc rule, so HD/ASD must be cut by the LOSS, not by largest-CC/hole-fill at
inference. Two sub-differentiable, dependency-light (pure torch + scipy.ndimage for the GT distance
map, computed ONCE per target on CPU) options:

  mode="hd"  : Hausdorff-distance SURROGATE (Karimi & Salehi 2019, "Reducing the Hausdorff Distance
               in Medical Image Segmentation with Convolutional Neural Networks"). Penalize the
               squared probability error WEIGHTED by the distance-transform of the error region:
                   L_HD = mean( (p - g)^2 * (dt_g^alpha + dt_p^alpha) )
               where dt_g = distance transform of the GT (and its complement) and dt_p of the
               prediction. Errors FAR from the true boundary (the fragments/outliers that blow up HD)
               get a large weight -> directly shrinks the worst-case boundary distance. Fully
               differentiable w.r.t. p (dt_g is a constant weight; dt_p uses the thresholded pred as a
               stop-grad weight, standard in this surrogate).

  mode="wnb" : Weighted Normalized Boundary loss (boundary-only soft-Dice). Extract the GT boundary
               band (morphological gradient, dilated by `band`) and the predicted boundary
               (gradient of the probability map via a Sobel-magnitude), and take a soft-Dice between
               them, NORMALIZED by the boundary length so small/large valves weigh equally. Pushes the
               predicted contour onto the true contour -> tightens ASD and removes spurious contour
               fragments WITHOUT post-proc.

Both return a scalar in ~[0, 1+] so the caller can ramp lambda 0 -> ~0.3 linearly and ADD to BCE+Dice.
Multiclass-safe by construction here we are binary (1 channel); the loop is written for general C and
skips channel 0 only if asked (binary -> use all channels). Mirrors the BoundaryDoU loss-override
style (deep-supervision-agnostic: the trainer calls this on the final-resolution logits).
"""
import numpy as np
import torch
import torch.nn.functional as F

try:
    from scipy import ndimage as ndi
except Exception:
    ndi = None

# Skeleton-Recall (Kirchhoff et al., ECCV 2024, arXiv:2404.03010): the GT medial axis (1-px
# skeleton) is precomputed on CPU and the loss MAXIMIZES predicted probability mass on it. Prefer
# skimage.morphology.skeletonize; fall back to a scipy medial-axis / distance-ridge if skimage is
# unavailable. Train-time only => zero inference cost.
try:
    from skimage.morphology import skeletonize as _sk_skeletonize, medial_axis as _sk_medial_axis
    _HAS_SKIMAGE = True
except Exception:
    _sk_skeletonize = None
    _sk_medial_axis = None
    _HAS_SKIMAGE = False


# ---------------------------------------------------------------- distance transforms (GT side) ----
def _edt_pair(gt_bool):
    """Return (dt_inside, dt_outside) Euclidean distance transforms for a single (H,W) bool GT.
    dt_outside = distance from each background pixel to the nearest foreground; dt_inside symmetric.
    Used as the per-pixel weight in the HD surrogate. Computed on CPU once per sample (cheap)."""
    if ndi is None:
        return np.zeros_like(gt_bool, np.float32), np.zeros_like(gt_bool, np.float32)
    fg = gt_bool
    bg = ~gt_bool
    dt_out = ndi.distance_transform_edt(bg) if fg.any() else np.zeros_like(gt_bool, np.float32)
    dt_in = ndi.distance_transform_edt(fg) if bg.any() else np.zeros_like(gt_bool, np.float32)
    return dt_in.astype(np.float32), dt_out.astype(np.float32)


@torch.no_grad()
def gt_distance_weight(target, alpha=2.0, norm=True):
    """Precompute the GT distance-weight map  dt_g = (dt_in + dt_out)  for a batch target (B,1,H,W).
    Returns a tensor on the SAME device as target. This is a CONSTANT weight (no grad through GT)."""
    B, C, H, W = target.shape
    t = target.detach().cpu().numpy() > 0.5
    out = np.zeros((B, C, H, W), np.float32)
    for b in range(B):
        for c in range(C):
            di, do = _edt_pair(t[b, c])
            d = di + do
            if norm and d.max() > 0:
                d = d / d.max()
            out[b, c] = d ** alpha
    return torch.from_numpy(out).to(target.device)


def hd_surrogate_loss(logits, target, gt_w=None, alpha=2.0, use_pred_dt=True):
    """Karimi-Salehi HD surrogate. logits,target:(B,1,H,W). gt_w: optional precomputed GT distance
    weight (B,1,H,W); if None it is computed here. Returns scalar.

    L = mean( (p - g)^2 * w ),  w = dt_g^alpha (+ dt_pred^alpha if use_pred_dt).
    dt_pred is computed from the hard-thresholded prediction and used as a STOP-GRAD weight (the
    surrogate's standard form: gradient flows only through (p-g)^2, not through the discrete dt)."""
    p = torch.sigmoid(logits)
    g = target
    err2 = (p - g) ** 2
    if gt_w is None:
        gt_w = gt_distance_weight(target, alpha=alpha)
    w = gt_w
    if use_pred_dt and ndi is not None:
        with torch.no_grad():
            ph = (p > 0.5).float()
            pw = gt_distance_weight(ph, alpha=alpha)   # distance transform of the prediction
        w = w + pw
    return (err2 * w).mean()


# ---------------------------------------------------------------- boundary (contour) loss ----
_SOBEL_X = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
_SOBEL_Y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)


def _grad_mag(x):
    """Sobel gradient magnitude of a (B,1,H,W) map -> (B,1,H,W), normalized to [0,1] per sample."""
    sx = _SOBEL_X.to(x.device, x.dtype)
    sy = _SOBEL_Y.to(x.device, x.dtype)
    gx = F.conv2d(x, sx, padding=1)
    gy = F.conv2d(x, sy, padding=1)
    g = torch.sqrt(gx * gx + gy * gy + 1e-6)
    m = g.amax(dim=(2, 3), keepdim=True).clamp(min=1e-6)
    return g / m


def _dilate(mask, band):
    """Max-pool dilation of a (B,1,H,W) {0,1} mask by a (2*band+1) square -> a boundary band."""
    if band <= 0:
        return mask
    k = 2 * band + 1
    return F.max_pool2d(mask, kernel_size=k, stride=1, padding=band)


def wnb_loss(logits, target, band=3, eps=1.0):
    """Weighted Normalized Boundary loss = 1 - soft-Dice between the predicted boundary (prob gradient
    magnitude) and the GT boundary band. Length-normalized via the Dice denominator so valves of any
    size weigh equally. Sub-differentiable (Sobel + soft-Dice). logits,target:(B,1,H,W)."""
    p = torch.sigmoid(logits)
    pb = _grad_mag(p)                                  # soft predicted contour in [0,1]
    # GT boundary band: morphological gradient (dilation - erosion) then dilate to a band.
    g = target
    gb = (_dilate(g, 1) - (1 - _dilate(1 - g, 1))).clamp(0, 1)   # 1-px boundary
    gb = _dilate(gb, band).clamp(0, 1)                 # widen to a band
    num = 2 * (pb * gb).sum(dim=(2, 3)) + eps
    den = (pb + gb).sum(dim=(2, 3)) + eps
    return (1 - num / den).mean()


# ---------------------------------------------------------------- Skeleton-Recall (ECCV2024) ----
def _skeletonize_2d(gt_bool):
    """Binary 1-px medial-axis skeleton of a single (H,W) bool GT. skimage.skeletonize preferred;
    scipy medial-axis fallback (distance-ridge of the EDT) if skimage missing. Empty GT -> all-zero."""
    if not gt_bool.any():
        return np.zeros_like(gt_bool, np.float32)
    if _HAS_SKIMAGE:
        try:
            return _sk_skeletonize(gt_bool).astype(np.float32)
        except Exception:
            pass
    # ---- scipy fallback: medial axis via local-maxima ridge of the interior distance transform ----
    if ndi is not None:
        dt = ndi.distance_transform_edt(gt_bool).astype(np.float32)
        mx = ndi.maximum_filter(dt, size=3)
        ridge = (dt >= mx) & (dt > 0)        # distance-ridge ~ medial axis (thicker than skimage)
        return ridge.astype(np.float32)
    # ---- last-resort fallback: 1-px morphological erosion shell (still inside the mask) ----
    er = np.zeros_like(gt_bool)
    er[1:-1, 1:-1] = (gt_bool[1:-1, 1:-1] & gt_bool[:-2, 1:-1] & gt_bool[2:, 1:-1]
                      & gt_bool[1:-1, :-2] & gt_bool[1:-1, 2:])
    return (gt_bool & ~er).astype(np.float32)


@torch.no_grad()
def gt_skeleton(target):
    """Precompute the GT skeleton S (B,1,H,W) {0,1} for a batch target (B,1,H,W). Returns a tensor on
    target.device. CONSTANT (no grad through GT). Empty-GT frames yield an all-zero skeleton (their
    skel-recall contribution is 0 by construction)."""
    B, C, H, W = target.shape
    t = target.detach().cpu().numpy() > 0.5
    out = np.zeros((B, C, H, W), np.float32)
    for b in range(B):
        for c in range(C):
            out[b, c] = _skeletonize_2d(t[b, c])
    return torch.from_numpy(out).to(target.device)


def skel_recall_loss(logits, target, skel=None, eps=1.0):
    """Soft Skeleton-Recall (Kirchhoff ECCV2024). Maximize predicted prob mass on the GT medial axis:
        L_skel = 1 - (sum_pixels  p * S) / (sum_pixels S + eps),  averaged over VALVE frames.
    p = sigmoid(logits); S = precomputed GT skeleton {0,1}. Empty-GT frames (sum S == 0) contribute 0
    and are excluded from the mean so they don't dilute the signal. Sub-differentiable w.r.t. p (S is a
    stop-grad constant). Defends the elongated valve TIP -> attacks the dropped-tip / FP-island
    outliers that drive the full Hausdorff tail. logits,target,skel: (B,1,H,W)."""
    p = torch.sigmoid(logits)
    if skel is None:
        skel = gt_skeleton(target)
    s_sum = skel.sum(dim=(1, 2, 3))                       # skeleton length per frame
    recall = (p * skel).sum(dim=(1, 2, 3)) / (s_sum + eps)
    per_frame = 1.0 - recall                              # in [0,1]; valve-tip recall -> 0 loss
    valve = s_sum > 0                                     # frames that actually contain a skeleton
    if valve.any():
        return per_frame[valve].mean()
    return per_frame.mean() * 0.0                         # no valve in batch -> zero (keep graph)


# ---------------------------------------------------------------- cbDice (MICCAI 2024) ----
# Shi et al., "Centerline Boundary Dice Loss for Vascular Segmentation" (MICCAI 2024,
# arXiv:2407.01517). cbDice = soft-clDice (Shit CVPR'21) but each centerline pixel is WEIGHTED by
# the local vessel RADIUS (= EDT value on the skeleton), which corrects clDice's translation- and
# diameter-imbalance (a thin and a thick tube get the SAME clDice, but very different HD/ASD; cbDice
# up-weights the wide parts so the boundary geometry is honored). We compute the GT radius weight from
# the GT EDT (a constant, no grad through GT), and use a differentiable SOFT skeleton of the prediction
# (iterative min/max-pool soft-skeletonization, Shit CVPR'21) so the centerline overlap is trained.
#
# Formulation (binary, per valve frame):
#   Sp = soft_skeleton(p)                       # differentiable predicted centerline in [0,1]
#   Sg = GT skeleton {0,1} (precomputed);  Rg = GT EDT on Sg (local radius, precomputed)
#   Tprec = sum(Sp * g * (1+Rg)) / sum(Sp * (1+Rg))      # predicted-centerline precision (radius-wtd)
#   Tsens = sum(Sg * p * (1+Rg)) / sum(Sg * (1+Rg))      # GT-centerline sensitivity (radius-wtd)
#   cbDice = 1 - 2*Tprec*Tsens/(Tprec+Tsens)             # radius-weighted centerline-Dice
# Empty-GT frames contribute 0 (excluded from the mean). Pure torch (skeleton/EDT precomputed on CPU).


def _soft_erode(p):
    """Soft morphological erosion of a (B,1,H,W) prob map via -maxpool(-p) with a 3x3 (cross) kernel.
    Uses the (3,1)+(1,3) separable min to approximate a plus-shaped structuring element (Shit CVPR'21)."""
    p1 = -F.max_pool2d(-p, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-p, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.min(p1, p2)


def _soft_dilate(p):
    """Soft morphological dilation via 3x3 maxpool."""
    return F.max_pool2d(p, kernel_size=3, stride=1, padding=1)


def _soft_open(p):
    return _soft_dilate(_soft_erode(p))


def soft_skeleton(p, iters=10):
    """Differentiable soft skeleton of a (B,1,H,W) prob map (Shit et al., soft-clDice CVPR'21).
    Iteratively peels boundary via (p - open(p)) and accumulates the residual medial response.
    `iters` controls the max vessel half-width captured (10 covers the crescent valve thickness)."""
    p = p.clamp(0, 1)
    skel = F.relu(p - _soft_open(p))
    for _ in range(iters):
        p = _soft_erode(p)
        delta = F.relu(p - _soft_open(p))
        skel = skel + F.relu(delta - skel * delta)   # union-like accumulation (Shit CVPR'21)
    return skel.clamp(0, 1)


@torch.no_grad()
def gt_skel_radius(target):
    """Precompute (skeleton Sg, radius-weight Rg) for a batch target (B,1,H,W).
    Sg = GT medial axis {0,1}; Rg = GT interior EDT (local vessel radius) SAMPLED ON the skeleton,
    normalized per-frame to [0,1]. Returned as tensors on target.device (constant, no grad)."""
    B, C, H, W = target.shape
    t = target.detach().cpu().numpy() > 0.5
    Sg = np.zeros((B, C, H, W), np.float32)
    Rg = np.zeros((B, C, H, W), np.float32)
    for b in range(B):
        for c in range(C):
            gt = t[b, c]
            if not gt.any():
                continue
            sk = _skeletonize_2d(gt)                       # {0,1} 1-px skeleton
            Sg[b, c] = sk
            if ndi is not None:
                edt = ndi.distance_transform_edt(gt).astype(np.float32)   # interior radius
                r = edt * sk
                mx = r.max()
                Rg[b, c] = (r / mx) if mx > 0 else r       # radius weight on the skeleton, [0,1]
    return (torch.from_numpy(Sg).to(target.device),
            torch.from_numpy(Rg).to(target.device))


def cbdice_loss(logits, target, skel=None, radius=None, iters=10, eps=1.0):
    """Radius-weighted centerline-boundary Dice (cbDice, Shi MICCAI'24). logits,target:(B,1,H,W).
    `skel` (GT skeleton {0,1}) and `radius` (GT radius weight [0,1] on the skeleton) may be precomputed
    (gt_skel_radius) to avoid recompute; if None they are built here. Averaged over VALVE frames."""
    p = torch.sigmoid(logits)
    g = target
    if skel is None or radius is None:
        skel, radius = gt_skel_radius(target)
    Sp = soft_skeleton(p, iters=iters)                 # differentiable predicted centerline
    w = 1.0 + radius                                   # radius weight (>=1); wide parts weigh more
    # radius-weighted centerline precision / sensitivity (per frame)
    tprec = ((Sp * g * w).sum(dim=(1, 2, 3)) + eps) / ((Sp * w).sum(dim=(1, 2, 3)) + eps)
    tsens = ((skel * p * w).sum(dim=(1, 2, 3)) + eps) / ((skel * w).sum(dim=(1, 2, 3)) + eps)
    cbd = 1.0 - 2.0 * tprec * tsens / (tprec + tsens + 1e-6)   # in [0,1]
    valve = skel.sum(dim=(1, 2, 3)) > 0
    if valve.any():
        return cbd[valve].mean()
    return cbd.mean() * 0.0


def boundary_loss(logits, target, mode="hd", gt_w=None, alpha=2.0, band=3, use_pred_dt=True,
                  skel=None, skel_lambda=0.0, wnb_weight=0.8, radius=None, cbdice_iters=10):
    """Dispatch. mode in {"hd","wnb","skel","wnb_skel","cbdice","cbdice_skel"}. Returns a scalar
    boundary/HD-aware loss term.
      hd          : Karimi-Salehi HD surrogate (caller scales by bd_lambda).
      wnb         : weighted-normalized-boundary soft-Dice (caller scales by bd_lambda). UNCHANGED.
      skel        : skel_lambda * Skeleton-Recall (Kirchhoff ECCV2024). Self-weighted -> caller passes
                    bw=1.0 so the reported `bd` already equals the contribution.
      wnb_skel    : wnb_weight * wnb  +  skel_lambda * skel   (both weights baked in; caller bw=1.0).
      cbdice      : skel_lambda * cbDice (radius-weighted centerline-boundary Dice, Shi MICCAI'24).
                    Self-weighted -> caller passes bw=1.0. `skel`/`radius` are the GT skeleton + radius
                    (gt_skel_radius). Attacks the boundary imprecision on found frames (the 80.6%
                    residual-HD share) with the diameter/boundary term skel-recall's connectivity-only
                    loss lacks.
      cbdice_skel : skel_lambda_c * cbDice + skel_lambda * skel-recall  (the combo; both self-weighted;
                    caller bw=1.0). Uses skel_lambda for BOTH weights here for simplicity — the caller
                    passes a single skel_lambda; use wnb_weight to scale the cbDice half.
    `skel`/`radius` may be precomputed (gt_skeleton / gt_skel_radius) to avoid recomputation."""
    if mode == "cbdice":
        return skel_lambda * cbdice_loss(logits, target, skel=skel, radius=radius, iters=cbdice_iters)
    if mode == "cbdice_skel":
        return (wnb_weight * cbdice_loss(logits, target, skel=skel, radius=radius, iters=cbdice_iters)
                + skel_lambda * skel_recall_loss(logits, target, skel=skel))
    if mode == "skel":
        return skel_lambda * skel_recall_loss(logits, target, skel=skel)
    if mode == "wnb_skel":
        return (wnb_weight * wnb_loss(logits, target, band=band)
                + skel_lambda * skel_recall_loss(logits, target, skel=skel))
    if mode == "wnb":
        return wnb_loss(logits, target, band=band)
    return hd_surrogate_loss(logits, target, gt_w=gt_w, alpha=alpha, use_pred_dt=use_pred_dt)
