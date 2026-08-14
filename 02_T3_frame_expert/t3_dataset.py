"""Task 3 dataset: surgical frames + binary valve masks, with augmentation.
Dependency-light (PIL + torch + torchvision.transforms.functional only)."""
import os, random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class MVAAFrameDataset(Dataset):
    def __init__(self, stems, img_dir, msk_dir, size=(512, 896), train=True,
                 rotate=20, scale=(0.8, 1.25), jitter=0.2):
        self.stems = list(stems)
        self.img_dir, self.msk_dir = img_dir, msk_dir
        self.size = tuple(size)               # (H, W)
        self.train = train
        self.rotate, self.scale, self.jitter = rotate, scale, jitter

    def __len__(self):
        return len(self.stems)

    def _load(self, stem):
        img = Image.open(os.path.join(self.img_dir, f"{stem}.png")).convert("RGB")
        mp = os.path.join(self.msk_dir, f"{stem}.png")
        if os.path.exists(mp):
            msk = Image.open(mp).convert("L")
        else:
            msk = Image.new("L", img.size, 0)
        return img, msk

    def __getitem__(self, i):
        stem = self.stems[i]
        img, msk = self._load(stem)
        H, W = self.size
        if self.train:
            # geometric: affine (rotate/scale/translate) applied to both
            ang = random.uniform(-self.rotate, self.rotate)
            sc = random.uniform(*self.scale)
            tx = random.uniform(-0.06, 0.06) * img.size[0]
            ty = random.uniform(-0.06, 0.06) * img.size[1]
            img = TF.affine(img, angle=ang, translate=[tx, ty], scale=sc, shear=[0.0, 0.0],
                            interpolation=TF.InterpolationMode.BILINEAR)
            msk = TF.affine(msk, angle=ang, translate=[tx, ty], scale=sc, shear=[0.0, 0.0],
                            interpolation=TF.InterpolationMode.NEAREST)
            if random.random() < 0.5:
                img, msk = TF.hflip(img), TF.hflip(msk)
            if random.random() < 0.5:
                img, msk = TF.vflip(img), TF.vflip(msk)
        img = TF.resize(img, [H, W], interpolation=TF.InterpolationMode.BILINEAR)
        msk = TF.resize(msk, [H, W], interpolation=TF.InterpolationMode.NEAREST)
        if self.train:
            j = self.jitter
            img = TF.adjust_brightness(img, 1 + random.uniform(-j, j))
            img = TF.adjust_contrast(img, 1 + random.uniform(-j, j))
            img = TF.adjust_saturation(img, 1 + random.uniform(-j, j))
            img = TF.adjust_hue(img, random.uniform(-0.04, 0.04))
            if random.random() < 0.3:
                img = TF.adjust_gamma(img, random.uniform(0.8, 1.25))
        x = TF.to_tensor(img)                 # (3,H,W) in [0,1]
        if self.train and random.random() < 0.3:
            x = x + torch.randn_like(x) * random.uniform(0.0, 0.05)
            x = x.clamp(0, 1)
        x = TF.normalize(x, IMAGENET_MEAN, IMAGENET_STD)
        y = torch.from_numpy((np.asarray(msk) > 127).astype(np.float32))[None]  # (1,H,W)
        return x, y, stem


class MVAAFrameDatasetSAM(MVAAFrameDataset):
    """MedSAM variant: SAME geometric+photometric augmentation as MVAAFrameDataset, but the image
    tensor is SAM-NORMALIZED (pixel_mean/std, NOT ImageNet) and returned at SAM's native square
    resolution (default 1024x1024). The mask is likewise resized to (H,W). Everything else — affine,
    flips, jitter, gamma, noise, (1,H,W) float mask — is inherited verbatim, so the MedSAM member
    trains on byte-identical data semantics to the eff-b5 line (only the input norm+size differ,
    exactly as MedSAM's pretraining requires)."""
    SAM_MEAN = [123.675, 116.28, 103.53]
    SAM_STD = [58.395, 57.12, 57.375]

    def __init__(self, stems, img_dir, msk_dir, size=(1024, 1024), train=True, **kw):
        super().__init__(stems, img_dir, msk_dir, size=size, train=train, **kw)

    def __getitem__(self, i):
        import torchvision.transforms.functional as TF
        stem = self.stems[i]
        img, msk = self._load(stem)
        H, W = self.size
        if self.train:
            ang = random.uniform(-self.rotate, self.rotate)
            sc = random.uniform(*self.scale)
            tx = random.uniform(-0.06, 0.06) * img.size[0]
            ty = random.uniform(-0.06, 0.06) * img.size[1]
            img = TF.affine(img, angle=ang, translate=[tx, ty], scale=sc, shear=[0.0, 0.0],
                            interpolation=TF.InterpolationMode.BILINEAR)
            msk = TF.affine(msk, angle=ang, translate=[tx, ty], scale=sc, shear=[0.0, 0.0],
                            interpolation=TF.InterpolationMode.NEAREST)
            if random.random() < 0.5:
                img, msk = TF.hflip(img), TF.hflip(msk)
            if random.random() < 0.5:
                img, msk = TF.vflip(img), TF.vflip(msk)
        img = TF.resize(img, [H, W], interpolation=TF.InterpolationMode.BILINEAR)
        msk = TF.resize(msk, [H, W], interpolation=TF.InterpolationMode.NEAREST)
        if self.train:
            j = self.jitter
            img = TF.adjust_brightness(img, 1 + random.uniform(-j, j))
            img = TF.adjust_contrast(img, 1 + random.uniform(-j, j))
            img = TF.adjust_saturation(img, 1 + random.uniform(-j, j))
            img = TF.adjust_hue(img, random.uniform(-0.04, 0.04))
            if random.random() < 0.3:
                img = TF.adjust_gamma(img, random.uniform(0.8, 1.25))
        x = TF.to_tensor(img) * 255.0                 # (3,H,W) in [0,255] for SAM norm
        if self.train and random.random() < 0.3:
            x = x + torch.randn_like(x) * random.uniform(0.0, 0.05) * 255.0
            x = x.clamp(0, 255)
        x = TF.normalize(x, self.SAM_MEAN, self.SAM_STD)
        y = torch.from_numpy((np.asarray(msk) > 127).astype(np.float32))[None]  # (1,H,W)
        return x, y, stem


def load_stems(folds_json, fold, include_empty=True):
    import json
    d = json.load(open(folds_json))
    f = d["folds"][fold]
    train = f["train"]                         # stems (valve+empty by recording)
    val = f["val"]
    return train, val, f.get("val_valve_only", val), f.get("val_rec")
