"""
MVAA-UniSeg UNIFIED T1+T2 KD-SSL trainer — ONE UniSeg ResEnc-M joint net (the STUDENT) distilled from
the best EXPERTS on BOTH tasks, using ALL data (Noisy-Student KD-SSL on T1; T2-KD unchanged).

It EXTENDS nnUNetTrainerMVAAUniSeg_T2KD_250epochs (keeping the T2-KD path BYTE-FOR-BYTE) and ADDS:

  * T1 head — NEW Noisy-Student KD-SSL (teacher = the DA5 single-task T1 expert):
      - on the 27 LABELED CT (strict OUT-OF-FOLD teacher softmax; each case's soft comes from the DA5
        fold that did NOT train on it): the T1 train loader is wrapped in the SAME _KDDataLoader
        mechanism as T2 (image+GT+teacher co-augmented as a regression_target).
            L_T1lab = (1-alpha)*DiceCE(student_T1, GT) + alpha*tau^2*KL(softmax(student_T1/tau) || DA5_soft)
        (mirrors the working T2-KD convex combination; alpha=0 -> EXACTLY the base seg loss.)
      - on the 845 UNLABELED CT (Dataset013 PSEUDO_* IMAGES ONLY; teacher = FULL 5-fold DA5 ensemble,
        no GT): a NEW _UnlabKDDataLoader reads per-case npz (preprocessed image + teacher soft on the
        student grid), samples a random patch, applies the SAME DA5 training transforms (= the
        Noisy-Student "noise") to the image and co-augments the teacher soft as a regression_target.
            L_T1unlab = beta*tau^2*KL(softmax(student_T1/tau) || DA5_ensemble_soft)        (KL ONLY; no GT, no T2)

  * T2 head — REUSE the existing T2-KD (UNCHANGED): teacher = the T2 expert fusion (OOF), the
    inherited _KDDataLoader + _kd_loss + train_step T2 branch.

  * DA5 aug throughout = the Noisy-Student noise + proven recipe. Student net = the UniSeg ResEnc-M
    joint net (variant-B family, K=1), inherited from the ResEnc-M base.

THREE single-task batch STREAMS alternate (each batch single-task; tagged batch['stream']):
    pattern = ['t1lab','t2','t1u']  -> with num_iterations_per_epoch=750 (=> ~250 each PER STREAM,
    matching single-task DA5_250epochs cadence). task_id stays 0 for BOTH T1 streams (the net only
    knows 0=T1 / 1=T2); 'stream' selects the loss.

IDENTITY-AT-INIT ([[mvaa-zero-init-identity-gotcha]] discipline): with T1KD_ALPHA=T1KD_BETA=T2KD_ALPHA=0
every KD term is skipped and BOTH the labeled streams reduce EXACTLY to the base UniSeg seg loss, and
the unlabeled stream contributes ZERO (its only term is the beta-KL). ep0 == base variant B.

HARD-RULE COMPLIANCE ([[mvaa-aux-target-gen-da-worker]]): every teacher softmax is PRE-COMPUTED
(t1_kd_teacher_oof.py) and RIDES THE DA-WORKER as a `regression_target` (continuous interpolation,
flips with mirroring, untouched by intensity/label-only transforms) — NEVER synced in train_step.

LEAK CONTROL: T1 labeled teacher = strict OOF (k->fold_k); T2 teacher = OOF fusion; unlabeled have no
GT (no leak surface). The student's per-fold val is held out -> leak-free.

LAUNCH (primary dataset = D011, ResEnc-M plans, like variant B):
    nnUNetv2_train 11 3d_fullres <FOLD> -tr nnUNetTrainerMVAAUniSeg_T1T2KDSSL_250epochs \
        -p nnUNetResEncUNetMPlans --npz

ENV knobs: T1KD_ALPHA (default 0.5; labeled-T1 KL weight), T1KD_BETA (0.5; unlabeled-T1 KL weight),
T1KD_RAMPUP (50), T1KD_TAU (2.0), T1KD_TEACHER_LAB (<ROOT>/30_pseudo/t1_kd_teacher_lab),
T1KD_TEACHER_UNLAB (<ROOT>/30_pseudo/t1_kd_teacher_unlab), T1U_OVERSAMPLE (0.0; unlabeled has no fg
oversample). T2 knobs inherited (T2KD_ALPHA/TAU/RAMPUP/TEACHER_DIR).
"""
import os, glob
import numpy as np
import torch
from torch import autocast
import torch.nn.functional as F

from batchgenerators.utilities.file_and_folder_operations import load_json
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.helpers import dummy_context
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd

from trainers.trainer_uniseg_plainconv import D012_PREP, D012_PLANS, D012_DATASET_JSON, D012_SPLITS
from nets.net_uniseg import TASK_T1, TASK_T2
from trainers.trainer_t2_kd import (nnUNetTrainerMVAAUniSeg_T2KD_250epochs, _KDDataLoader, sigmoid_rampup)

ROOT = os.environ.get("MVAA_ROOT", "/path/to/mvaa_root")
DEFAULT_T1_TEACHER_LAB = f"{ROOT}/30_pseudo/t1_kd_teacher_lab"
DEFAULT_T1_TEACHER_UNLAB = f"{ROOT}/30_pseudo/t1_kd_teacher_unlab"

# stream tags
S_T1LAB, S_T2, S_T1U = "t1lab", "t2", "t1u"


def _alternating_streams(gens, pattern):
    """Yield single-task batches cycling `pattern` (stream tags), tagging batch['stream'] AND the
    network task_id (0 for both T1 streams, 1 for T2)."""
    tid = {S_T1LAB: TASK_T1, S_T2: TASK_T2, S_T1U: TASK_T1}
    i = 0
    while True:
        s = pattern[i % len(pattern)]
        b = next(gens[s])
        b['stream'] = s
        b['task_id'] = tid[s]
        yield b
        i += 1


# ============================== unlabeled-T1 KD dataloader ==============================
class _UnlabKDDataLoader(nnUNetDataLoader):
    """Reads per-case npz {img (1,Zp,Yp,Xp) fp16, soft (2,Zp,Yp,Xp) fp16} on the student grid, samples
    a random patch (force_fg=False; no GT), and rides image + teacher through the SAME DA5 transform
    pipeline (image augmented = the Noisy-Student noise; teacher = regression_target, co-augmented). A
    dummy all-zero seg is passed for spatial bookkeeping ONLY (no seg loss is computed for this stream).

    Built like nnUNetDataLoader but over a flat list of npz keys (NOT an nnUNetDataset). get_bbox is
    reused verbatim (random crop) by passing class_locations=None + force_fg=False."""

    def __init__(self, npz_dir, keys, batch_size, patch_size, final_patch_size, label_manager,
                 transforms=None, oversample_foreground_percent=0.0):
        # build a tiny shim so DataLoader.__init__ can read `.identifiers`; we override get_indices
        class _Shim:
            identifiers = list(keys)
        super().__init__(_Shim(), batch_size, patch_size, final_patch_size, label_manager,
                         oversample_foreground_percent=oversample_foreground_percent,
                         sampling_probabilities=None, pad_sides=None,
                         probabilistic_oversampling=False, transforms=transforms)
        self.npz_dir = npz_dir
        self.keys = list(keys)
        self.indices = list(keys)
        self._cache = {}

    def get_indices(self):
        return [self.keys[np.random.randint(len(self.keys))] for _ in range(self.batch_size)]

    def _load(self, key):
        if key in self._cache:
            return self._cache[key]
        with np.load(os.path.join(self.npz_dir, f"{key}.npz")) as z:
            img = np.asarray(z["img"], dtype=np.float32)              # (1,Zp,Yp,Xp)
            soft = np.asarray(z["soft"], dtype=np.float32)            # (2,Zp,Yp,Xp)
        if len(self._cache) < 64:                                     # bounded cache (volumes are big)
            self._cache[key] = (img, soft)
        return img, soft

    def generate_train_batch(self):
        selected = self.get_indices()
        data_all = seg_all = teach_all = None
        from threadpoolctl import threadpool_limits
        with torch.no_grad():
            with threadpool_limits(limits=1, user_api=None):
                for j, key in enumerate(selected):
                    img, soft = self._load(key)
                    shape = img.shape[1:]
                    bbox_lbs, bbox_ubs = self.get_bbox(np.array(shape), False, None)  # random crop
                    bbox = [[a, b] for a, b in zip(bbox_lbs, bbox_ubs)]
                    data_cropped = torch.from_numpy(crop_and_pad_nd(img, bbox, 0)).float()
                    teacher_cropped = torch.from_numpy(
                        np.ascontiguousarray(crop_and_pad_nd(soft, bbox, 0))).float()   # (2,*patch)
                    # dummy seg (all background) just for the transform pipeline's bookkeeping
                    seg_cropped = torch.zeros((1,) + tuple(data_cropped.shape[1:]), dtype=torch.int16)
                    if self.transforms is not None:
                        out = self.transforms(**{'image': data_cropped,
                                                 'segmentation': seg_cropped,
                                                 'regression_target': teacher_cropped})
                        data_sample = out['image']; seg_sample = out['segmentation']
                        teach_sample = out['regression_target']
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
                'teacher_mask': torch.ones(self.batch_size), 'keys': selected}


# ============================== the unified trainer ==============================
class nnUNetTrainerMVAAUniSeg_T1T2KDSSL_250epochs(nnUNetTrainerMVAAUniSeg_T2KD_250epochs):

    # T1 KD-SSL knobs (T2 knobs inherited)
    T1_ALPHA = 0.5            # labeled-T1 KL weight (convex w/ DiceCE, like T2)
    T1_BETA = 0.5             # unlabeled-T1 KL weight (additive; the only term that stream contributes)
    T1_TAU = 2.0
    T1_RAMPUP = 50
    # 3-stream cycle; 750 iters/epoch -> ~250 per stream (single-task DA5 cadence per stream)
    stream_pattern = [S_T1LAB, S_T2, S_T1U]

    def __init__(self, plans, configuration, fold, dataset_json, device=None):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_iterations_per_epoch = 750
        self.num_val_iterations_per_epoch = 100          # val = T1lab + T2 only (no unlabeled val)
        self.t1_alpha_max = float(os.environ.get("T1KD_ALPHA", self.T1_ALPHA))
        self.t1_beta_max = float(os.environ.get("T1KD_BETA", self.T1_BETA))
        self.t1_tau = float(os.environ.get("T1KD_TAU", self.T1_TAU))
        self.t1_rampup = int(os.environ.get("T1KD_RAMPUP", self.T1_RAMPUP))
        self.t1_teacher_lab = os.environ.get("T1KD_TEACHER_LAB", DEFAULT_T1_TEACHER_LAB)
        self.t1_teacher_unlab = os.environ.get("T1KD_TEACHER_UNLAB", DEFAULT_T1_TEACHER_UNLAB)
        self.t1u_oversample = float(os.environ.get("T1U_OVERSAMPLE", "0.0"))
        self._last_t1kd = dict(alpha=0.0, beta=0.0, l_kd_lab=0.0, l_kd_unlab=0.0,
                               l_seg_t1=0.0, n_lab=0, n_unlab=0)

    def _t1_ramp(self):
        return sigmoid_rampup(self.current_epoch, self.t1_rampup)

    def _t1_alpha(self):
        return self.t1_alpha_max * self._t1_ramp()

    def _t1_beta(self):
        return self.t1_beta_max * self._t1_ramp()

    # ---- dataloaders: T1-lab (KD) + T2-train (KD, inherited build) + T1-unlab (KD) + val (T1lab+T2) ----
    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch_size = self.configuration_manager.patch_size
        ds_scales = self._get_deep_supervision_scales()
        rotation, dummy2d, init_patch, mirror = \
            self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        # ---- T1 (D011) ----
        t1_lm = self.label_manager
        t1_tr_ds, t1_val_ds = self.get_tr_and_val_datasets()
        # ---- T2 (D012) ----
        t2_pm = PlansManager(D012_PLANS)
        t2_cm = t2_pm.get_configuration('3d_fullres')
        t2_lm = t2_pm.get_label_manager(load_json(D012_DATASET_JSON))
        sp = load_json(D012_SPLITS)[self.fold]
        DSClass = infer_dataset_class(D012_PREP)
        t2_tr_ds = DSClass(D012_PREP, sp['train'], folder_with_segs_from_previous_stage=None)
        t2_val_ds = DSClass(D012_PREP, sp['val'], folder_with_segs_from_previous_stage=None)

        nproc = max(1, get_allowed_n_proc_DA() // 4)

        # -- T1 TRAIN = KD dataloader (27 labeled, teacher OOF softmax co-augmented) --
        tf_train_t1 = self.get_training_transforms(
            patch_size, rotation, ds_scales, mirror, dummy2d,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm, is_cascaded=self.is_cascaded,
            foreground_labels=t1_lm.foreground_labels, regions=None, ignore_label=t1_lm.ignore_label)
        dl_t1 = _KDDataLoader(t1_tr_ds, self.batch_size, init_patch, patch_size, t1_lm,
                              oversample_foreground_percent=self.oversample_foreground_percent,
                              sampling_probabilities=None, pad_sides=None, transforms=tf_train_t1,
                              probabilistic_oversampling=self.probabilistic_oversampling
                              ).set_teacher(self.t1_teacher_lab)

        # -- T2 TRAIN = the inherited KD dataloader (image+seg+teacher co-augmented) --
        tf_train_t2 = self.get_training_transforms(
            patch_size, rotation, ds_scales, mirror, dummy2d,
            use_mask_for_norm=t2_cm.use_mask_for_norm, is_cascaded=self.is_cascaded,
            foreground_labels=t2_lm.foreground_labels, regions=None, ignore_label=t2_lm.ignore_label)
        dl_t2 = _KDDataLoader(t2_tr_ds, self.batch_size, init_patch, patch_size, t2_lm,
                              oversample_foreground_percent=self.oversample_foreground_percent,
                              sampling_probabilities=None, pad_sides=None, transforms=tf_train_t2,
                              probabilistic_oversampling=self.probabilistic_oversampling
                              ).set_teacher(self.teacher_dir)

        # -- T1 UNLABELED = npz stream (image+teacher), DA5 noise, KL only --
        unlab_keys = sorted(os.path.basename(p)[:-4]
                            for p in glob.glob(os.path.join(self.t1_teacher_unlab, "*.npz")))
        assert len(unlab_keys) > 0, f"no unlabeled teacher npz in {self.t1_teacher_unlab}"
        dl_t1u = _UnlabKDDataLoader(self.t1_teacher_unlab, unlab_keys, self.batch_size, init_patch,
                                    patch_size, t1_lm, transforms=tf_train_t1,
                                    oversample_foreground_percent=self.t1u_oversample)

        # -- val loaders (T1lab + T2 only; base nnUNetDataLoader via inherited _build_one) --
        dv_t1 = self._build_one(t1_val_ds, t1_lm, self.configuration_manager.use_mask_for_norm,
                                t1_lm.foreground_labels, t1_lm.ignore_label, patch_size, None,
                                ds_scales, rotation, mirror, dummy2d, is_train=False)
        dv_t2 = self._build_one(t2_val_ds, t2_lm, t2_cm.use_mask_for_norm, t2_lm.foreground_labels,
                                t2_lm.ignore_label, patch_size, None, ds_scales, rotation, mirror,
                                dummy2d, is_train=False)

        a_t1 = self._augment(dl_t1, nproc)
        a_t2 = self._augment(dl_t2, nproc)
        a_t1u = self._augment(dl_t1u, nproc)
        v_t1 = self._augment(dv_t1, max(1, nproc // 2))
        v_t2 = self._augment(dv_t2, max(1, nproc // 2))
        g_tr = _alternating_streams({S_T1LAB: a_t1, S_T2: a_t2, S_T1U: a_t1u}, self.stream_pattern)
        g_val = _alternating_streams({S_T1LAB: v_t1, S_T2: v_t2}, [S_T1LAB, S_T2])
        self.print_to_log_file(
            f"[T1T2KDSSL] t1_lab_teacher={self.t1_teacher_lab} t1_unlab_teacher={self.t1_teacher_unlab} "
            f"({len(unlab_keys)} unlab) t2_teacher={self.teacher_dir} | "
            f"t1_alpha={self.t1_alpha_max} t1_beta={self.t1_beta_max} t1_tau={self.t1_tau} "
            f"t1_rampup={self.t1_rampup} t2_alpha={self.kd_alpha_max} stream_pattern={self.stream_pattern}")
        return g_tr, g_val

    # ---- T1 KD loss: finest student T1 logits (2ch) vs co-augmented teacher softmax (2ch) ----
    def _t1_kd_loss(self, output, teacher, teacher_mask):
        """Same temperature-scaled per-voxel KL as the T2 _kd_loss but for the 2-class T1 head; masks
        out-of-volume voxels (SpatialTransform pads OOB to 0 -> teacher sum~0) and samples w/o teacher."""
        logits = output[0] if isinstance(output, (list, tuple)) else output     # finest [B,2,*]
        tau = self.t1_tau
        log_p = F.log_softmax(logits.float() / tau, dim=1)
        raw = teacher.float().to(logits.device)
        vox_valid = (raw.sum(dim=1) > 0.5).float()
        q = torch.clamp(raw, min=1e-6)
        q = q / q.sum(dim=1, keepdim=True)
        kl_vox = (q * (torch.log(q) - log_p)).sum(dim=1)
        per_sample = (kl_vox * vox_valid).flatten(1).sum(dim=1) / \
                     vox_valid.flatten(1).sum(dim=1).clamp(min=1.0)
        m = teacher_mask.float().to(logits.device)
        kd = (per_sample * m).sum() / m.sum().clamp(min=1.0)
        return kd * (tau * tau), int(m.sum().item())

    def train_step(self, batch):
        stream = batch.get('stream', S_T2)
        task_id = int(batch['task_id'])
        data = batch['data'].to(self.device, non_blocking=True)
        target = batch['target']
        target = [t.to(self.device, non_blocking=True) for t in target] if isinstance(target, list) \
            else target.to(self.device, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data, task_id)
            if stream == S_T1U:
                # ---- UNLABELED T1: KL ONLY (no GT, no seg loss) ----
                beta = self._t1_beta()
                if beta > 0.0:
                    teacher = batch['teacher']; tmask = batch.get('teacher_mask', torch.ones(data.shape[0]))
                    l_kd, n_kd = self._t1_kd_loss(output, teacher, tmask)
                    loss = beta * l_kd
                    self._last_t1kd.update(beta=float(beta), l_kd_unlab=float(l_kd.detach()), n_unlab=n_kd)
                else:
                    # beta=0 -> this stream contributes nothing; emit a zero-grad no-op (identity@init)
                    loss = output[0].sum() * 0.0 if isinstance(output, (list, tuple)) else output.sum() * 0.0
                l_log = loss
            else:
                l_seg = self.loss(output, target)
                if stream == S_T1LAB:
                    # ---- LABELED T1: DiceCE + alpha*KL (convex, like T2) ----
                    alpha = self._t1_alpha()
                    if alpha > 0.0 and 'teacher' in batch:
                        teacher = batch['teacher']; tmask = batch.get('teacher_mask', torch.ones(data.shape[0]))
                        l_kd, n_kd = self._t1_kd_loss(output, teacher, tmask)
                        loss = (1.0 - alpha) * l_seg + alpha * l_kd
                        self._last_t1kd.update(alpha=float(alpha), l_kd_lab=float(l_kd.detach()),
                                               l_seg_t1=float(l_seg.detach()), n_lab=n_kd)
                    else:
                        loss = l_seg
                    l_log = l_seg
                else:
                    # ---- T2: inherited T2-KD convex combination ----
                    alpha2 = self._kd_alpha()
                    if alpha2 > 0.0 and 'teacher' in batch:
                        teacher = batch['teacher']; tmask = batch.get('teacher_mask', torch.ones(data.shape[0]))
                        l_kd2, n_kd2 = self._kd_loss(output, teacher, tmask)
                        loss = (1.0 - alpha2) * l_seg + alpha2 * l_kd2
                        self._last_kd.update(alpha=float(alpha2), l_kd=float(l_kd2.detach()),
                                             l_seg_t2=float(l_seg.detach()), n_kd=n_kd2)
                    else:
                        loss = l_seg
                    l_log = l_seg
        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer); self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return {'loss': l_log.detach().cpu().numpy()}    # log the seg loss for lab streams; KL for unlab

    def validation_step(self, batch):
        # val streams are only t1lab / t2 -> route via task_id exactly like the base (seg metrics).
        # _alternating_streams already set batch['task_id']; the base validation_step reads it.
        return super().validation_step(batch)

    def on_validation_epoch_end(self, val_outputs):
        # base writes per-task val + ckpt logging; then append the KD canaries.
        from nnunetv2.utilities.collate_outputs import collate_outputs
        o = collate_outputs(val_outputs)

        def dice(s):
            tp = np.sum(o[f'tp_{s}'], 0); fp = np.sum(o[f'fp_{s}'], 0); fn = np.sum(o[f'fn_{s}'], 0)
            return [2 * tp[i] / (2 * tp[i] + fp[i] + fn[i] + 1e-8) for i in range(len(tp))]
        d1, d2 = dice('t1'), dice('t2')
        m1, m2 = float(np.mean(d1)), float(np.mean(d2)); mm = (m1 + m2) / 2.0
        self.logger.log('val_losses', np.mean(o['loss']), self.current_epoch)
        self.logger.log('mean_fg_dice', mm, self.current_epoch)
        self.logger.log('dice_per_class_or_region', d1 + d2, self.current_epoch)
        self.print_to_log_file(f'[MVAAUniSeg] val_t1 {m1:.4f}  val_t2 {m2:.4f}  mean {mm:.4f}')
        g, h = self._last_t1kd, self._last_kd
        self.print_to_log_file(
            f"[T1T2KDSSL] ep{self.current_epoch} t1_alpha={g['alpha']:.3f} t1_beta={g['beta']:.3f} "
            f"l_kd_lab={g['l_kd_lab']:.4f} l_kd_unlab={g['l_kd_unlab']:.4f} l_seg_t1={g['l_seg_t1']:.4f} "
            f"(n_lab={g['n_lab']} n_unlab={g['n_unlab']}) | t2_alpha={h['alpha']:.3f} "
            f"l_kd_t2={h['l_kd']:.4f} l_seg_t2={h['l_seg_t2']:.4f}")
