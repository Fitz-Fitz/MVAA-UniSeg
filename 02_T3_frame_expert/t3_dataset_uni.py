"""Task-3 UniMatch/FixMatch SSL datasets.

Two dataset classes:
  - LabeledDataset  : reuses the proven supervised aug (affine+flip+photometric+noise) -> (x, y, stem).
  - UnlabeledWeakDataset : returns a WEAKLY-augmented view of an unlabeled frame (geometric weak:
        small flip+scale+translate, NO photometric), plus the SAME geometric params so the strong
        view can be built consistently in the train loop. Returns (x_weak, stem).

Strong augmentation (CutMix across the batch + photometric jitter + optional cutout) and the
feature-perturbation stream are applied IN THE TRAIN LOOP (t3_train_uni.py), operating on the
weak-view tensors + pseudo-labels, which is the standard FixMatch/UniMatch recipe for segmentation.

Design notes
------------
* The weak view is what the teacher sees to produce the pseudo-label; the strong view is what the
  student must match. For segmentation we keep the weak view *spatially aligned* to the strong view
  by deriving the strong view from the weak tensor (photometric + CutMix are spatial-preserving
  except CutMix which mixes whole regions and we mix the labels identically) -> no need to invert a
  geometric warp. This mirrors UniMatch (LiheYoung/UniMatch) and SegMatch (SciRep 2025).
* Normalization matches t3_dataset (ImageNet mean/std) so encoder weights transfer.
"""
import os, random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageFilter
import torchvision.transforms.functional as TF

from t3_dataset import IMAGENET_MEAN, IMAGENET_STD, MVAAFrameDataset  # reuse labeled pipeline


# Labeled stream == the supervised dataset, unchanged.
LabeledDataset = MVAAFrameDataset


class UnlabeledWeakDataset(Dataset):
    """Weak-augmented unlabeled frames for consistency SSL.

    Weak aug = mild geometric (h/v flip + small scale + small translate) applied to the image only
    (no GT). Photometric is intentionally EXCLUDED from the weak view (it belongs to strong aug).
    Returns the weak-view tensor (3,H,W), normalized, plus the stem.
    """

    def __init__(self, stems, img_dir, size=(512, 896), weak_scale=(0.9, 1.1),
                 weak_translate=0.04, weak_flip=True):
        self.stems = list(stems)
        self.img_dir = img_dir
        self.size = tuple(size)
        self.weak_scale = weak_scale
        self.weak_translate = weak_translate
        self.weak_flip = weak_flip

    def __len__(self):
        return len(self.stems)

    def _find(self, stem):
        p = os.path.join(self.img_dir, f"{stem}.png")
        if os.path.exists(p):
            return p
        # stems may be absolute paths (unlabeled list) -> accept directly
        if os.path.exists(stem):
            return stem
        return p  # will error informatively

    def __getitem__(self, i):
        stem = self.stems[i]
        path = self._find(stem)
        img = Image.open(path).convert("RGB")
        H, W = self.size
        # weak geometric
        sc = random.uniform(*self.weak_scale)
        tx = random.uniform(-self.weak_translate, self.weak_translate) * img.size[0]
        ty = random.uniform(-self.weak_translate, self.weak_translate) * img.size[1]
        img = TF.affine(img, angle=0.0, translate=[tx, ty], scale=sc, shear=[0.0, 0.0],
                        interpolation=TF.InterpolationMode.BILINEAR)
        if self.weak_flip and random.random() < 0.5:
            img = TF.hflip(img)
        img = TF.resize(img, [H, W], interpolation=TF.InterpolationMode.BILINEAR)
        x = TF.to_tensor(img)  # (3,H,W) in [0,1], UN-normalized (strong photometric runs on [0,1])
        key = os.path.basename(stem)
        if key.endswith(".png"):
            key = key[:-4]
        return x, key


# ----------------------- strong augmentation (train-loop side) -----------------------
def _rand_bbox(H, W, lam):
    """CutMix bbox (area fraction = 1-lam)."""
    cut_rat = float(np.sqrt(1.0 - lam))
    cw, ch = int(W * cut_rat), int(H * cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1, x2 = np.clip([cx - cw // 2, cx + cw // 2], 0, W)
    y1, y2 = np.clip([cy - ch // 2, cy + ch // 2], 0, H)
    return int(y1), int(y2), int(x1), int(x2)


def cutmix(imgs, pls, confs, alpha=1.0, p=0.5):
    """CutMix within a batch of WEAK-view tensors and their pseudo-labels/conf masks.

    imgs : (B,3,H,W) in [0,1]   (weak views, un-normalized)
    pls  : (B,1,H,W) float {0,1} pseudo-labels (from teacher on weak views)
    confs: (B,1,H,W) float {0,1} confidence masks
    Returns mixed (imgs, pls, confs); a random permutation provides the paste source.
    Spatially-aligned: the SAME box is pasted on image, pseudo-label, and conf mask.
    """
    B, _, H, W = imgs.shape
    if B < 2 or random.random() > p:
        return imgs, pls, confs
    perm = torch.randperm(B, device=imgs.device)
    lam = float(np.random.beta(alpha, alpha))
    y1, y2, x1, x2 = _rand_bbox(H, W, lam)
    if y2 <= y1 or x2 <= x1:
        return imgs, pls, confs
    imgs = imgs.clone(); pls = pls.clone(); confs = confs.clone()
    imgs[:, :, y1:y2, x1:x2] = imgs[perm][:, :, y1:y2, x1:x2]
    pls[:, :, y1:y2, x1:x2] = pls[perm][:, :, y1:y2, x1:x2]
    confs[:, :, y1:y2, x1:x2] = confs[perm][:, :, y1:y2, x1:x2]
    return imgs, pls, confs


def strong_photometric(x, jitter=0.4, p_gray=0.0, p_blur=0.3, p_cutout=0.3):
    """Strong photometric aug on a batch of [0,1] tensors (B,3,H,W). Per-sample.

    Heavier than the weak/labeled jitter: stronger brightness/contrast/saturation/hue + occasional
    gaussian blur + random cutout (erasing). Returns augmented tensor in [0,1].
    """
    B = x.size(0)
    out = []
    for b in range(B):
        img = TF.to_pil_image(x[b].clamp(0, 1))
        j = jitter
        img = TF.adjust_brightness(img, 1 + random.uniform(-j, j))
        img = TF.adjust_contrast(img, 1 + random.uniform(-j, j))
        img = TF.adjust_saturation(img, 1 + random.uniform(-j, j))
        img = TF.adjust_hue(img, random.uniform(-0.08, 0.08))
        if random.random() < 0.4:
            img = TF.adjust_gamma(img, random.uniform(0.7, 1.4))
        if random.random() < p_blur:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.5)))
        t = TF.to_tensor(img)
        out.append(t)
    x = torch.stack(out).to(x.device)
    # random cutout (erasing) -- does NOT change the target (consistency target stays the pseudo-label;
    # erased pixels just become low-information, which is the point of strong aug)
    if random.random() < p_cutout:
        _, _, H, W = x.shape
        ch, cw = random.randint(H // 8, H // 4), random.randint(W // 8, W // 4)
        cy, cx = random.randint(0, H - ch), random.randint(0, W - cw)
        x[:, :, cy:cy + ch, cx:cx + cw] = 0.0
    return x.clamp(0, 1)


def normalize_batch(x):
    """ImageNet-normalize a [0,1] batch (B,3,H,W)."""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def load_unlabeled_stems(stats_csv, gate="valve", max_n=0, neg_frac=0.15,
                         pos_max_prob=0.55, neg_max_prob=0.20, seed=42):
    """Pick unlabeled frames for the consistency stream from the ensemble-stats CSV.

    gate='valve' : keep frames the teacher thinks LIKELY contain a valve (max_prob >= pos_max_prob)
                   plus a small fraction of confident-empty frames (max_prob < neg_max_prob) so the
                   model also sees true-negative context (suppresses FP). This is the valve-presence
                   gating the task description asks to keep -- but with a LOW positive bar so we keep
                   plenty of ambiguous frames (consistency thrives on them).
    gate='all'   : every frame (no gating).
    Returns a list of ABSOLUTE image paths.
    """
    import csv as _csv
    rows = list(_csv.DictReader(open(stats_csv)))
    rng = random.Random(seed)
    if gate == "all":
        sel = [r["path"] for r in rows]
        rng.shuffle(sel)
        return sel[:max_n] if max_n else sel
    pos = [r["path"] for r in rows if float(r["max_prob"]) >= pos_max_prob]
    neg = [r["path"] for r in rows if float(r["max_prob"]) < neg_max_prob]
    rng.shuffle(pos); rng.shuffle(neg)
    if max_n:
        n_neg = int(max_n * neg_frac)
        pos = pos[:max_n - n_neg]
        neg = neg[:n_neg]
    else:
        neg = neg[:int(len(pos) * neg_frac / max(1e-6, 1 - neg_frac))]
    sel = pos + neg
    rng.shuffle(sel)
    return sel
