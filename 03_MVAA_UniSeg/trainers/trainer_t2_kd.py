"""
MVAA-UniSeg T2 fusion-DISTILLATION trainer (Lever 1) — distill the per-task expert FUSION's T2
behaviour into the SINGLE universal joint net (variant B / ResEnc-M K=1, the cleanest universal base,
best universal-T2 model).

Student = nnUNetTrainerMVAAUniSeg_ResEncM_250epochs UNCHANGED on T1 (standard supervision); on T2 the
loss adds a Knowledge-Distillation term against PRE-COMPUTED out-of-fold teacher softmaxes:

    T1 step:  L = DiceCE(student_T1, GT_T1)                                  [base, UNCHANGED]
    T2 step:  L = (1-alpha)*DiceCE(student_T2, GT_T2)
                 + alpha * tau^2 * KL( log_softmax(student_T2_finest / tau) || teacher_softmax )

  alpha sigmoid-ramps 0 -> ALPHA_MAX over the first KD_RAMPUP epochs (identity-at-init: ep0 == base
  universal trainer, so alpha=0 reduces EXACTLY to the base). tau = KD temperature. The KD term uses
  the FINEST-resolution student logits only (the teacher softmax is at the finest grid).

HARD-RULE COMPLIANCE ([[mvaa-aux-target-gen-da-worker]]): the teacher softmax is NOT computed in
train_step. It is a PRE-COMPUTED per-case volume (t2_kd_teacher_oof.py, on the student's preprocessed
nnUNetPlans grid). It RIDES THE DA-WORKER PIPELINE as a `regression_target`: the KD dataloader
(_KDDataLoader below) loads the teacher npz, crops it with the SAME bbox as the image/GT, and hands
it to the SAME transform pipeline under the `regression_target` key. batchgeneratorsv2 threads
`regression_target` through EVERY transform with CONTINUOUS interpolation (`_apply_to_regr_target`
== `_apply_to_image`; MirrorTransform flips it on the same axes), while the label-only transforms
(RemoveLabelTansform / DownsampleSegForDSTransform = SegOnlyTransform) and all intensity transforms
LEAVE IT UNTOUCHED -> the teacher softmax co-augments with the GT spatially and stays a clean
softmax. The augmented teacher is returned in the batch under 'teacher'.

LEAK CONTROL: each teacher npz is the OUT-OF-FOLD fusion prediction (the fold where that case was
held out); see t2_kd_teacher_oof.py. The student's per-fold val is also held out -> leak-free both
sides.

LAUNCH (primary dataset = D011, ResEnc-M plans, like variant B):
    nnUNetv2_train 11 3d_fullres <FOLD> -tr nnUNetTrainerMVAAUniSeg_T2KD_250epochs -p nnUNetResEncUNetMPlans --npz
Per-task val DSC is produced by the SAME separate ResEnc-M inference path as variant B
(a separate inference entrypoint, not part of this release); KD touches only training.

ENV knobs (one-liners): T2KD_ALPHA (default 0.5), T2KD_TAU (2.0), T2KD_RAMPUP (50),
T2KD_TEACHER_DIR (default <ROOT>/30_pseudo/t2_kd_teacher).
"""
import os
import numpy as np
import torch
from torch import autocast
import torch.nn.functional as F

from batchgenerators.utilities.file_and_folder_operations import load_json
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.helpers import dummy_context
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd

from trainers.trainer_uniseg_resenc import \
    nnUNetTrainerMVAAUniSeg_ResEncM_250epochs
from trainers.trainer_uniseg_plainconv import _alternating, D012_PREP, D012_PLANS, D012_DATASET_JSON, D012_SPLITS
from nets.net_uniseg import TASK_T1, TASK_T2

ROOT = os.environ.get("MVAA_ROOT", "/path/to/mvaa_root")
DEFAULT_TEACHER_DIR = f"{ROOT}/30_pseudo/t2_kd_teacher"


def sigmoid_rampup(current: float, rampup_length: float) -> float:
    if rampup_length <= 0:
        return 1.0
    current = float(np.clip(current, 0.0, rampup_length))
    phase = 1.0 - current / rampup_length
    return float(np.exp(-5.0 * phase * phase))


# ============================== KD-aware T2 dataloader ==============================
class _KDDataLoader(nnUNetDataLoader):
    """nnUNetDataLoader that ALSO loads the per-case teacher softmax (3,Zp,Yp,Xp), crops it with the
    SAME bbox as the image/GT, and passes it to the transform pipeline as `regression_target` so it
    co-augments spatially. The augmented teacher is returned in the batch under 'teacher' (a single
    finest tensor [B,3,*patch]). If a case has no teacher npz it is filled with NaN and a per-sample
    mask flags it out of the KD loss (defensive — all 105 OOF cases should have one)."""

    def set_teacher(self, teacher_dir):
        self.teacher_dir = teacher_dir
        self._tcache = {}
        return self

    def _load_teacher(self, key):
        if key in self._tcache:
            return self._tcache[key]
        p = os.path.join(self.teacher_dir, f"{key}.npz")
        soft = None
        if os.path.isfile(p):
            with np.load(p) as z:
                soft = np.asarray(z["soft"], dtype=np.float32)        # (3,Zp,Yp,Xp)
        if len(self._tcache) < 256:                                   # bounded cache
            self._tcache[key] = soft
        return soft

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = None
        seg_all = None
        teach_all = None
        teach_mask = np.ones(self.batch_size, dtype=np.float32)
        from threadpoolctl import threadpool_limits
        with torch.no_grad():
            with threadpool_limits(limits=1, user_api=None):
                for j, i in enumerate(selected_keys):
                    force_fg = self.get_do_oversample(j)
                    data, seg, seg_prev, properties = self._data.load_case(i)
                    shape = data.shape[1:]
                    bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties['class_locations'])
                    bbox = [[a, b] for a, b in zip(bbox_lbs, bbox_ubs)]

                    data_cropped = torch.from_numpy(crop_and_pad_nd(data, bbox, 0)).float()
                    seg_cropped = torch.from_numpy(
                        crop_and_pad_nd(seg, bbox, -1, cast_cropped_to=np.int16)).to(torch.int16)

                    # ---- teacher softmax: SAME bbox crop; pad OOB with 0 (renormalized later only
                    #      where valid). If missing -> zeros + mask=0 (defensive). ----
                    tsoft = self._load_teacher(i)
                    if tsoft is None:
                        teach_mask[j] = 0.0
                        tcr = np.zeros((3,) + tuple(data_cropped.shape[1:]), np.float32)
                    else:
                        tcr = crop_and_pad_nd(tsoft, bbox, 0)         # (3, *patch) continuous
                    teacher_cropped = torch.from_numpy(np.ascontiguousarray(tcr)).float()

                    # ---- transform: image + seg + teacher(regression_target) share the SAME aug ----
                    if self.transforms is not None:
                        out = self.transforms(**{'image': data_cropped,
                                                 'segmentation': seg_cropped,
                                                 'regression_target': teacher_cropped})
                        data_sample = out['image']
                        seg_sample = out['segmentation']
                        teach_sample = out['regression_target']        # (3,*patch) co-augmented
                    else:
                        data_sample, seg_sample, teach_sample = data_cropped, seg_cropped, teacher_cropped

                    if data_all is None:
                        data_all = torch.empty((self.batch_size, *data_sample.shape), dtype=torch.float32)
                    data_all[j] = data_sample
                    if isinstance(seg_sample, list):
                        if seg_all is None:
                            seg_all = [torch.empty((self.batch_size, *s.shape), dtype=s.dtype) for s in seg_sample]
                        for s_idx, s in enumerate(seg_sample):
                            seg_all[s_idx][j] = s
                    else:
                        if seg_all is None:
                            seg_all = torch.empty((self.batch_size, *seg_sample.shape), dtype=seg_sample.dtype)
                        seg_all[j] = seg_sample
                    if teach_all is None:
                        teach_all = torch.empty((self.batch_size, *teach_sample.shape), dtype=torch.float32)
                    teach_all[j] = teach_sample
        return {'data': data_all, 'target': seg_all, 'teacher': teach_all,
                'teacher_mask': torch.from_numpy(teach_mask), 'keys': selected_keys}


# ============================== the KD trainer ==============================
class nnUNetTrainerMVAAUniSeg_T2KD_250epochs(nnUNetTrainerMVAAUniSeg_ResEncM_250epochs):

    ALPHA_MAX = 0.5
    TAU = 2.0
    KD_RAMPUP = 50

    def __init__(self, plans, configuration, fold, dataset_json, device=None):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.kd_alpha_max = float(os.environ.get("T2KD_ALPHA", self.ALPHA_MAX))
        self.kd_tau = float(os.environ.get("T2KD_TAU", self.TAU))
        self.kd_rampup = int(os.environ.get("T2KD_RAMPUP", self.KD_RAMPUP))
        self.teacher_dir = os.environ.get("T2KD_TEACHER_DIR", DEFAULT_TEACHER_DIR)
        self._last_kd = dict(alpha=0.0, l_kd=0.0, l_seg_t2=0.0, n_kd=0)

    def _kd_alpha(self):
        return self.kd_alpha_max * sigmoid_rampup(self.current_epoch, self.kd_rampup)

    # ---- T2 train stream uses the KD dataloader (image+seg+teacher co-augmented); T1 unchanged ----
    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch_size = self.configuration_manager.patch_size
        ds_scales = self._get_deep_supervision_scales()
        rotation, dummy2d, init_patch, mirror = \
            self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        # T1 (D011) — base loaders (NO teacher)
        t1_lm = self.label_manager
        t1_tr_ds, t1_val_ds = self.get_tr_and_val_datasets()
        # T2 (D012)
        t2_pm = PlansManager(D012_PLANS)
        t2_cm = t2_pm.get_configuration('3d_fullres')
        t2_lm = t2_pm.get_label_manager(load_json(D012_DATASET_JSON))
        sp = load_json(D012_SPLITS)[self.fold]
        DSClass = infer_dataset_class(D012_PREP)
        t2_tr_ds = DSClass(D012_PREP, sp['train'], folder_with_segs_from_previous_stage=None)
        t2_val_ds = DSClass(D012_PREP, sp['val'], folder_with_segs_from_previous_stage=None)

        nproc = max(1, get_allowed_n_proc_DA() // 4)
        # T1 train/val + T2 val = base nnUNetDataLoader (via the inherited _build_one)
        dl_t1 = self._build_one(t1_tr_ds, t1_lm, self.configuration_manager.use_mask_for_norm,
                                t1_lm.foreground_labels, t1_lm.ignore_label, patch_size, init_patch,
                                ds_scales, rotation, mirror, dummy2d, is_train=True)
        dv_t1 = self._build_one(t1_val_ds, t1_lm, self.configuration_manager.use_mask_for_norm,
                                t1_lm.foreground_labels, t1_lm.ignore_label, patch_size, None,
                                ds_scales, rotation, mirror, dummy2d, is_train=False)
        dv_t2 = self._build_one(t2_val_ds, t2_lm, t2_cm.use_mask_for_norm, t2_lm.foreground_labels,
                                t2_lm.ignore_label, patch_size, None, ds_scales, rotation, mirror,
                                dummy2d, is_train=False)
        # T2 TRAIN = the KD dataloader (loads + co-augments the teacher softmax)
        tf_train_t2 = self.get_training_transforms(
            patch_size, rotation, ds_scales, mirror, dummy2d,
            use_mask_for_norm=t2_cm.use_mask_for_norm, is_cascaded=self.is_cascaded,
            foreground_labels=t2_lm.foreground_labels, regions=None, ignore_label=t2_lm.ignore_label)
        dl_t2 = _KDDataLoader(t2_tr_ds, self.batch_size, init_patch, patch_size, t2_lm,
                              oversample_foreground_percent=self.oversample_foreground_percent,
                              sampling_probabilities=None, pad_sides=None, transforms=tf_train_t2,
                              probabilistic_oversampling=self.probabilistic_oversampling
                              ).set_teacher(self.teacher_dir)

        a_t1 = self._augment(dl_t1, nproc)
        a_t2 = self._augment(dl_t2, nproc)
        v_t1 = self._augment(dv_t1, max(1, nproc // 2))
        v_t2 = self._augment(dv_t2, max(1, nproc // 2))
        g_tr = _alternating({TASK_T1: a_t1, TASK_T2: a_t2}, self.task_pattern)
        g_val = _alternating({TASK_T1: v_t1, TASK_T2: v_t2}, [TASK_T1, TASK_T2])
        self.print_to_log_file(
            f"[T2KD] teacher_dir={self.teacher_dir} alpha_max={self.kd_alpha_max} "
            f"tau={self.kd_tau} rampup={self.kd_rampup}")
        return g_tr, g_val

    # ---- KD loss: finest student T2 logits vs the co-augmented teacher softmax ----
    def _kd_loss(self, output, teacher, teacher_mask):
        """output = DS list (finest first) OR a single tensor; teacher [B,3,*patch_finest].
        KD = temperature-scaled per-voxel KL(teacher || student), masked to (a) IN-VOLUME voxels
        (the SpatialTransform pads out-of-volume regions to 0 -> raw teacher sum~0 there; those
        voxels carry NO teacher signal and must be excluded so they don't inject a uniform target)
        and (b) samples that actually have a teacher (teacher_mask)."""
        logits = output[0] if isinstance(output, (list, tuple)) else output     # finest [B,3,*]
        tau = self.kd_tau
        log_p = F.log_softmax(logits.float() / tau, dim=1)                       # student log-prob @ tau
        raw = teacher.float().to(logits.device)
        vox_valid = (raw.sum(dim=1) > 0.5).float()                              # [B,*] in-volume voxels
        q = torch.clamp(raw, min=1e-6)
        q = q / q.sum(dim=1, keepdim=True)                                       # valid softmax target
        kl_vox = (q * (torch.log(q) - log_p)).sum(dim=1)                         # [B,*] per-voxel KL
        per_sample = (kl_vox * vox_valid).flatten(1).sum(dim=1) / \
                     vox_valid.flatten(1).sum(dim=1).clamp(min=1.0)             # [B] in-volume mean
        m = teacher_mask.float().to(logits.device)
        kd = (per_sample * m).sum() / m.sum().clamp(min=1.0)
        return kd * (tau * tau), int(m.sum().item())

    def train_step(self, batch):
        task_id = int(batch['task_id'])
        data = batch['data'].to(self.device, non_blocking=True)
        target = batch['target']
        target = [t.to(self.device, non_blocking=True) for t in target] if isinstance(target, list) \
            else target.to(self.device, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data, task_id)
            l_seg = self.loss(output, target)
            if task_id == TASK_T2 and 'teacher' in batch:
                alpha = self._kd_alpha()
                if alpha > 0.0:
                    teacher = batch['teacher']
                    tmask = batch.get('teacher_mask', torch.ones(data.shape[0]))
                    l_kd, n_kd = self._kd_loss(output, teacher, tmask)
                    loss = (1.0 - alpha) * l_seg + alpha * l_kd
                    self._last_kd.update(alpha=float(alpha), l_kd=float(l_kd.detach()),
                                         l_seg_t2=float(l_seg.detach()), n_kd=n_kd)
                else:
                    loss = l_seg
            else:
                loss = l_seg
        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer); self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return {'loss': l_seg.detach().cpu().numpy()}    # log the SEG loss (calibration-consistent)

    def on_validation_epoch_end(self, val_outputs):
        super().on_validation_epoch_end(val_outputs)
        g = self._last_kd
        self.print_to_log_file(
            f"[T2KD] ep{self.current_epoch} alpha={g['alpha']:.3f} l_kd={g['l_kd']:.4f} "
            f"l_seg_t2={g['l_seg_t2']:.4f} n_kd_samples={g['n_kd']}")
