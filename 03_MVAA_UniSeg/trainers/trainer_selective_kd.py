"""
Selective T1 distillation continuation for the U20 UniSeg T1+T2 model.

The T2 stream is inherited unchanged. T1 teacher regression targets are packed as
`[soft_bg, soft_fg, reliability]`; reliability is co-augmented by the same DA worker and is used to
downweight teacher-disagreement and ambiguous boundary voxels. Existing v1/v2 caches without an
`agree` array remain valid and receive reliability=1, enabling a matched U20-resume control.

Environment:
  MVAA_U20_INIT_CKPT  required per-fold U20 checkpoint_final.pth (strict network load)
  MVAA_PILOT_EPOCHS  default 30
  MVAA_PILOT_LR      default 1e-3
  T1SEL_MODE         uniform|entropy|agree|edge|selective (default selective)
  T1SEL_*             weighting parameters; see __init__

Launch through nnU-Net with this trainer and a new nnUNet_results root. Existing U20 artifacts are
read-only and never resumed in place.
"""
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F

from batchgenerators.utilities.file_and_folder_operations import load_json
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

from trainers.trainer_t2_kd import _KDDataLoader
from trainers.trainer_t1t2_kd_ssl import (
    S_T1LAB,
    S_T1U,
    S_T2,
    _UnlabKDDataLoader,
    _alternating_streams,
    nnUNetTrainerMVAAUniSeg_T1T2KDSSL_250epochs,
)
from nets.net_uniseg import TASK_T1, TASK_T2
from trainers.trainer_uniseg_plainconv import D012_DATASET_JSON, D012_PLANS, D012_PREP, D012_SPLITS


class _PackedReliabilityKDDataLoader(_KDDataLoader):
    """Labeled loader returning packed T1 teacher [soft(2), agree(1)]."""

    def _load_teacher(self, key):
        if key in self._tcache:
            return self._tcache[key]
        path = os.path.join(self.teacher_dir, f"{key}.npz")
        packed = None
        if os.path.isfile(path):
            with np.load(path) as z:
                soft = np.asarray(z["soft"], dtype=np.float32)
                if "agree" in z.files:
                    agree = np.asarray(z["agree"], dtype=np.float32)
                else:
                    agree = np.ones((1,) + soft.shape[1:], dtype=np.float32)
            assert soft.shape[0] == 2 and agree.shape == (1,) + soft.shape[1:]
            packed = np.concatenate([soft, agree], axis=0)
        if len(self._tcache) < 256:
            self._tcache[key] = packed
        return packed


class _PackedReliabilityUnlabKDDataLoader(_UnlabKDDataLoader):
    """Unlabeled loader returning packed T1 teacher [soft(2), agree(1)]."""

    def _load(self, key):
        if key in self._cache:
            return self._cache[key]
        with np.load(os.path.join(self.npz_dir, f"{key}.npz")) as z:
            img = np.asarray(z["img"], dtype=np.float32)
            soft = np.asarray(z["soft"], dtype=np.float32)
            if "agree" in z.files:
                agree = np.asarray(z["agree"], dtype=np.float32)
            else:
                agree = np.ones((1,) + soft.shape[1:], dtype=np.float32)
        assert soft.shape[0] == 2 and agree.shape == (1,) + soft.shape[1:]
        packed = np.concatenate([soft, agree], axis=0)
        if len(self._cache) < 64:
            self._cache[key] = (img, packed)
        return img, packed


def selective_weight_map(q, reliability, mode="selective", entropy_gamma=1.0,
                         agree_gamma=2.0, edge_scale=0.15, bg_floor=0.03,
                         fg_threshold=0.05):
    """Return a nonnegative [B,*] voxel weight from normalized T1 teacher q [B,2,*]."""
    reliability = reliability.clamp(0.0, 1.0)
    entropy = -(q * torch.log(q.clamp_min(1e-6))).sum(dim=1) / np.log(2.0)
    confidence = (1.0 - entropy).clamp(0.0, 1.0)
    fg = q[:, 1]
    boundary = (4.0 * fg * (1.0 - fg)).clamp(0.0, 1.0)

    if mode == "uniform":
        return torch.ones_like(fg)
    if mode == "entropy":
        return confidence.pow(entropy_gamma)
    if mode == "agree":
        return reliability.pow(agree_gamma)
    if mode == "edge":
        return 1.0 - (1.0 - edge_scale) * boundary
    if mode != "selective":
        raise ValueError(f"unknown T1SEL_MODE={mode}")

    roi = (fg / max(fg_threshold, 1e-6)).clamp(0.0, 1.0)
    roi_weight = bg_floor + (1.0 - bg_floor) * roi
    edge_weight = 1.0 - (1.0 - edge_scale) * boundary
    # A small confidence floor avoids a zero-denominator on extremely uncertain early caches while
    # still making confident, teacher-agreed valve/body voxels dominate the normalized KD mean.
    conf_weight = (0.05 + 0.95 * confidence).pow(entropy_gamma)
    return roi_weight * edge_weight * conf_weight * reliability.pow(agree_gamma)


class nnUNetTrainerMVAAUniSeg_T1T2KDSSLSelective_30epochs(
        nnUNetTrainerMVAAUniSeg_T1T2KDSSL_250epochs):

    def __init__(self, plans, configuration, fold, dataset_json, device=None):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get("MVAA_PILOT_EPOCHS", "30"))
        self.initial_lr = float(os.environ.get("MVAA_PILOT_LR", "0.001"))
        self._init_ckpt = os.environ.get("MVAA_U20_INIT_CKPT", "").strip()
        self.sel_mode = os.environ.get("T1SEL_MODE", "selective").strip().lower()
        self.sel_entropy_gamma = float(os.environ.get("T1SEL_ENTROPY_GAMMA", "1.0"))
        self.sel_agree_gamma = float(os.environ.get("T1SEL_AGREE_GAMMA", "2.0"))
        self.sel_edge_scale = float(os.environ.get("T1SEL_EDGE_SCALE", "0.15"))
        self.sel_bg_floor = float(os.environ.get("T1SEL_BG_FLOOR", "0.03"))
        self.sel_fg_threshold = float(os.environ.get("T1SEL_FG_THRESHOLD", "0.05"))
        self._selective_init_loaded = False
        self._last_sel = {"weight_mean": 1.0, "weight_edge": 1.0, "reliability": 1.0}

    def initialize(self):
        super().initialize()
        if self._selective_init_loaded:
            return
        assert self._init_ckpt, "MVAA_U20_INIT_CKPT is required for the U20 continuation pilot"
        assert os.path.isfile(self._init_ckpt), f"missing U20 init checkpoint: {self._init_ckpt}"
        obj = torch.load(self._init_ckpt, map_location="cpu", weights_only=False)
        weights = obj.get("network_weights", obj)
        missing, unexpected = self.network.load_state_dict(weights, strict=True)
        assert len(missing) == 0 and len(unexpected) == 0
        self._selective_init_loaded = True
        self.print_to_log_file(
            f"[T1SELECTIVE:init] strict U20 load OK ckpt={self._init_ckpt} "
            f"epochs={self.num_epochs} lr={self.initial_lr} mode={self.sel_mode}")

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch_size = self.configuration_manager.patch_size
        ds_scales = self._get_deep_supervision_scales()
        rotation, dummy2d, init_patch, mirror = \
            self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        t1_lm = self.label_manager
        t1_tr_ds, t1_val_ds = self.get_tr_and_val_datasets()
        t2_pm = PlansManager(D012_PLANS)
        t2_cm = t2_pm.get_configuration("3d_fullres")
        t2_lm = t2_pm.get_label_manager(load_json(D012_DATASET_JSON))
        split = load_json(D012_SPLITS)[self.fold]
        ds_class = infer_dataset_class(D012_PREP)
        t2_tr_ds = ds_class(D012_PREP, split["train"], folder_with_segs_from_previous_stage=None)
        t2_val_ds = ds_class(D012_PREP, split["val"], folder_with_segs_from_previous_stage=None)
        nproc = max(1, get_allowed_n_proc_DA() // 4)

        tf_t1 = self.get_training_transforms(
            patch_size, rotation, ds_scales, mirror, dummy2d,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=t1_lm.foreground_labels,
            regions=None, ignore_label=t1_lm.ignore_label)
        dl_t1 = _PackedReliabilityKDDataLoader(
            t1_tr_ds, self.batch_size, init_patch, patch_size, t1_lm,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None, transforms=tf_t1,
            probabilistic_oversampling=self.probabilistic_oversampling).set_teacher(self.t1_teacher_lab)

        tf_t2 = self.get_training_transforms(
            patch_size, rotation, ds_scales, mirror, dummy2d,
            use_mask_for_norm=t2_cm.use_mask_for_norm, is_cascaded=self.is_cascaded,
            foreground_labels=t2_lm.foreground_labels, regions=None, ignore_label=t2_lm.ignore_label)
        dl_t2 = _KDDataLoader(
            t2_tr_ds, self.batch_size, init_patch, patch_size, t2_lm,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None, transforms=tf_t2,
            probabilistic_oversampling=self.probabilistic_oversampling).set_teacher(self.teacher_dir)

        keys = sorted(os.path.basename(p)[:-4]
                      for p in glob.glob(os.path.join(self.t1_teacher_unlab, "*.npz")))
        assert keys, f"no T1 unlabeled cache in {self.t1_teacher_unlab}"
        dl_t1u = _PackedReliabilityUnlabKDDataLoader(
            self.t1_teacher_unlab, keys, self.batch_size, init_patch, patch_size, t1_lm,
            transforms=tf_t1, oversample_foreground_percent=self.t1u_oversample)

        dv_t1 = self._build_one(
            t1_val_ds, t1_lm, self.configuration_manager.use_mask_for_norm,
            t1_lm.foreground_labels, t1_lm.ignore_label, patch_size, None, ds_scales,
            rotation, mirror, dummy2d, is_train=False)
        dv_t2 = self._build_one(
            t2_val_ds, t2_lm, t2_cm.use_mask_for_norm, t2_lm.foreground_labels,
            t2_lm.ignore_label, patch_size, None, ds_scales, rotation, mirror, dummy2d,
            is_train=False)

        g_train = _alternating_streams(
            {S_T1LAB: self._augment(dl_t1, nproc),
             S_T2: self._augment(dl_t2, nproc),
             S_T1U: self._augment(dl_t1u, nproc)}, self.stream_pattern)
        g_val = _alternating_streams(
            {S_T1LAB: self._augment(dv_t1, max(1, nproc // 2)),
             S_T2: self._augment(dv_t2, max(1, nproc // 2))}, [S_T1LAB, S_T2])
        self.print_to_log_file(
            f"[T1SELECTIVE:data] lab={self.t1_teacher_lab} unlab={self.t1_teacher_unlab} "
            f"n_unlab={len(keys)} t2={self.teacher_dir} mode={self.sel_mode}")
        return g_train, g_val

    def _t1_kd_loss(self, output, teacher, teacher_mask):
        logits = output[0] if isinstance(output, (list, tuple)) else output
        packed = teacher.float().to(logits.device)
        raw = packed[:, :2]
        reliability = packed[:, 2] if packed.shape[1] >= 3 else torch.ones_like(raw[:, 0])
        valid = (raw.sum(dim=1) > 0.5).float()
        q = raw.clamp_min(1e-6)
        q = q / q.sum(dim=1, keepdim=True)
        weight = selective_weight_map(
            q, reliability, mode=self.sel_mode, entropy_gamma=self.sel_entropy_gamma,
            agree_gamma=self.sel_agree_gamma, edge_scale=self.sel_edge_scale,
            bg_floor=self.sel_bg_floor, fg_threshold=self.sel_fg_threshold) * valid

        tau = self.t1_tau
        log_p = F.log_softmax(logits.float() / tau, dim=1)
        kl = (q * (torch.log(q) - log_p)).sum(dim=1)
        denom = weight.flatten(1).sum(dim=1).clamp(min=1.0)
        per_sample = (kl * weight).flatten(1).sum(dim=1) / denom
        sample_mask = teacher_mask.float().to(logits.device)
        loss = (per_sample * sample_mask).sum() / sample_mask.sum().clamp(min=1.0)

        with torch.no_grad():
            boundary = 4.0 * q[:, 1] * (1.0 - q[:, 1])
            edge = (boundary > 0.5) & (valid > 0.5)
            vmask = valid > 0.5
            self._last_sel = {
                "weight_mean": float(weight[vmask].mean()) if vmask.any() else 0.0,
                "weight_edge": float(weight[edge].mean()) if edge.any() else 0.0,
                "reliability": float(reliability[vmask].mean()) if vmask.any() else 0.0,
            }
        return loss * (tau * tau), int(sample_mask.sum().item())

    def on_validation_epoch_end(self, val_outputs):
        super().on_validation_epoch_end(val_outputs)
        s = self._last_sel
        self.print_to_log_file(
            f"[T1SELECTIVE] ep{self.current_epoch} mode={self.sel_mode} "
            f"w_mean={s['weight_mean']:.4f} w_edge={s['weight_edge']:.4f} "
            f"reliability={s['reliability']:.4f}")
