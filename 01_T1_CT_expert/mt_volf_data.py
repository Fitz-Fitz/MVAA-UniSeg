"""
IMAGES-ONLY two-sub-volume loader for the VolumeFusion (VolF) T1 pretrain (LEAK-PROOF).

Same leak-proof images-only pool as the MAE arm (mt_mae_data): reads nnU-Net preprocessed
b2nd IMAGE crops from Dataset013_MVAACT_PL/nnUNetPlans_3d_fullres (845 PSEUDO unlabeled + 27
MVAACT labeled = 872), NEVER opens a `_seg.b2nd`, and EXCLUDES the 6 D011 fold-0 val cases by
default. VolF's pretext label is the fusion coefficient map (built in the model from the two
images) -- NO real valve label ever enters pretraining, so including a labeled case's IMAGE
does not leak its LABEL (identical leak argument to MAE).

DIFFERENCE vs the MAE loader: VolF fuses TWO sub-volumes I0,I1. Per the paper (Sec. III-A),
for implementation simplicity the two sub-volumes are taken from the SAME volume at random
positions, each with a scale-augmented crop size (crop = random in [1/a .. a]x the target,
a=2), then resized to the target D x H x W, then spatial (flip/transpose) + intensity
(random-contrast percentile map p=1,q=99 / gamma / intensity inversion) augmentation applied
INDEPENDENTLY to each sub-volume. __getitem__ returns (I_fg, I_bg) = (I0_aug, I1_aug), each
(1, D, H, W) float32. The block-wise fusion + pseudo-label Y=K*alpha happen in mt_volf_model.
"""
import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset

# pretrain at the D011 labeled 3d_fullres patch (so the net sees the fine-tune's native field).
VOLF_PATCH = (112, 128, 160)
SCALE_A = 2.0   # crop size in [1/a .. a] x target along each axis (scale aug); paper a=2.


def list_image_keys(folder, excl_keys=None):
    """All `<key>.b2nd` image crops in `folder`, excluding `_seg.b2nd` and any excl_keys."""
    excl = set(excl_keys or [])
    keys = []
    for p in sorted(glob.glob(os.path.join(folder, "*.b2nd"))):
        b = os.path.basename(p)
        if b.endswith("_seg.b2nd"):
            continue                       # NEVER a segmentation file
        k = b[:-len(".b2nd")]
        if k in excl:
            continue
        keys.append(k)
    return keys


def _load_image(folder, key):
    """Open ONLY the IMAGE b2nd (1,Z,Y,X) f32. Never touches the seg file."""
    import blosc2
    img = blosc2.open(os.path.join(folder, key + ".b2nd"), mode="r")[:]
    return np.asarray(img, dtype=np.float32)


def _resize3d(arr_1zyx, out_dhw):
    """Trilinear resize a (1,Z,Y,X) float crop to (1,out_D,out_H,out_W)."""
    import torch.nn.functional as F
    t = torch.from_numpy(np.ascontiguousarray(arr_1zyx)).float()[None]   # (1,1,Z,Y,X)
    t = F.interpolate(t, size=tuple(int(s) for s in out_dhw), mode="trilinear", align_corners=False)
    return t[0].numpy()                                                  # (1,D,H,W)


def _scale_crop_then_resize(img, patch, rng):
    """Random-position crop of a scale-augmented size (in [1/a..a]x patch), resized to `patch`.
    Mirrors the paper's 'crop size = random in (1/a, a)x target, then resize' (scale aug)."""
    _, z, y, x = img.shape
    pz, py, px = patch
    # scale factor per axis in [1/a, a]; clamp crop size to the available volume extent.
    def csize(p, full):
        f = (1.0 / SCALE_A) + rng.random_sample() * (SCALE_A - 1.0 / SCALE_A)
        return int(max(4, min(full, round(p * f))))
    cz, cy, cx = csize(pz, z), csize(py, y), csize(px, x)
    sz = rng.randint(0, z - cz + 1)
    sy = rng.randint(0, y - cy + 1)
    sx = rng.randint(0, x - cx + 1)
    crop = img[:, sz:sz + cz, sy:sy + cy, sx:sx + cx]
    if (cz, cy, cx) != (pz, py, px):
        crop = _resize3d(crop, patch)
    return np.ascontiguousarray(crop)


def _spatial_aug(img, rng):
    """Random flip on each spatial axis + (paper's) random transpose of two in-plane axes (Y<->X).
    The transpose is only applied when those two axes have EQUAL size, so it never changes the
    fixed-patch shape (our 112x128x160 is non-cubic -> Y!=X, so transpose is a no-op here; flips
    remain). This keeps the (B,1,D,H,W) batch stackable while honoring the spatial-aug intent."""
    for ax in (1, 2, 3):
        if rng.random_sample() < 0.5:
            img = np.flip(img, axis=ax)
    if img.shape[2] == img.shape[3] and rng.random_sample() < 0.5:   # transpose Y<->X iff square
        img = np.swapaxes(img, 2, 3)
    return np.ascontiguousarray(img)


def _intensity_aug(img, rng):
    """Paper intensity aug: random-contrast percentile linear map (p=1,q=99) -> gamma ->
    optional intensity inversion. Operates per-sub-volume."""
    x = img.astype(np.float32)
    # --- random contrast via percentile linear map (paper Fig.4c; p=1,q=99) ---
    if rng.random_sample() < 0.7:
        ip, iq = np.percentile(x, 1.0), np.percentile(x, 99.0)
        if iq - ip > 1e-6:
            x = (x - ip) / (iq - ip)
            x = np.clip(x, 0.0, 1.0)
    else:
        # min-max normalize to [0,1] so gamma/inversion are well-defined regardless
        lo, hi = float(x.min()), float(x.max())
        x = (x - lo) / (hi - lo + 1e-6)
    # --- gamma correction ---
    if rng.random_sample() < 0.5:
        g = 0.7 + rng.random_sample() * (1.5 - 0.7)    # gamma in [0.7,1.5]
        x = np.clip(x, 0.0, 1.0) ** g
    # --- intensity inversion ---
    if rng.random_sample() < 0.5:
        x = 1.0 - x
    return np.ascontiguousarray(x.astype(np.float32))


def _make_subvolume(img, patch, rng):
    """One augmented sub-volume: scale-crop+resize -> spatial aug -> intensity aug."""
    s = _scale_crop_then_resize(img, patch, rng)
    s = _spatial_aug(s, rng)
    s = _intensity_aug(s, rng)
    return s


class VolFPairDataset(Dataset):
    """Images-only -> two augmented sub-volumes (I_fg, I_bg) from the SAME volume (paper-simple)."""

    def __init__(self, folder, keys, patch=VOLF_PATCH, train=True, seed=0):
        self.folder = folder
        self.keys = list(keys)
        self.patch = patch
        self.train = train
        self.rng = np.random.RandomState(seed)
        assert self.keys, f"no image keys for VolF in {folder}"

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx % len(self.keys)]
        img = _load_image(self.folder, key)               # IMAGE only (never a label)
        if self.train:
            i0 = _make_subvolume(img, self.patch, self.rng)
            i1 = _make_subvolume(img, self.patch, self.rng)
        else:
            # deterministic-ish eval: center-resize whole crop to patch for both (no fusion test here)
            i0 = _resize3d(img, self.patch); i1 = _resize3d(img, self.patch)
        return (torch.from_numpy(i0).float(), torch.from_numpy(i1).float())


class InfinitePairSampler:
    """Random (I_fg,I_bg) batches forever (matched step counts), like MAE's sampler."""

    def __init__(self, dataset, batch_size, seed=0):
        self.ds = dataset
        self.bs = batch_size
        self.rng = np.random.RandomState(seed)

    def batch(self):
        idxs = self.rng.randint(0, len(self.ds), size=self.bs)
        fg = torch.stack([self.ds[i][0] for i in idxs])
        bg = torch.stack([self.ds[i][1] for i in idxs])
        return fg, bg
