"""
MVAA-UniSeg-v3 — ONE joint T1+T2 UniSeg net designed to BEAT BOTH per-task experts (T1 VolF,
T2 ext-fusion) by FUNCTION PRESERVATION, not a from-scratch retrain.

CORE INTENT: warm-start each fold from the fold-clean U20 v2 checkpoint (which
already ties/leads the T1 expert and holds T2), then GENTLY fine-tune while (a) PROTECTING the shared
encoder that carries VolF's T1 function and (b) adding a strong T2 via dual selective KD + external
labelled TEE data. It EXTENDS the selective-KD-SSL trainer and adds, per the review:

  1. INIT = strict load of the per-fold U20 v2 `checkpoint_final.pth` (inherited from the selective
     parent via MVAA_U20_INIT_CKPT). NOT raw-SSL init; the encoder is NOT overwritten with VolF SSL.
  2. ARCH = the EXISTING UniSeg ResEnc-M (K=1 per-task stem + shared enc_rest + UniSeg prompt +
     per-task heads). No arch change.
  3. ENCODER FREEZE SCHEDULE (function preservation): the per-task stems + the earliest shared
     encoder stages (enc_rest[:EARLY_KEEP]) are FROZEN THROUGHOUT; the whole shared encoder is frozen
     for the first FREEZE_FRAC of the schedule (only prompt+decoder+heads fit T2), then the UPPER
     (deep) encoder stages (enc_rest[EARLY_KEEP:]) UNFREEZE at DEEP_LR_MULT x the base LR (grad-scale
     hook) while the earliest stages stay frozen.
  4. TASK ~1:1 BALANCE — stream pattern [t1lab, t2, t1u, t2] => T1 batches (lab+unlab) ~= T2 batches
     (NOT dataset-size-weighted, so 154 T2 / 998 pseudo-CT can't crush T1).
  5. DUAL SELECTIVE KD:
       * T1 teacher = VolF (v3 cache, 27 lab + 998 unlab, reliability-packed) — selective weighting
         inherited from the parent (T1SEL_MODE=selective).
       * T2 teacher = the ext-fusion (ext-ResEnc-M (+) big-patch, w=0.40) — soft
         labels cached per fold (leak-safe fold_k->fold_k in-fold). SELECTIVE T2 KD: hard GT labels
         OVERRIDE the teacher where they disagree; KD is confidence-gated + class-aware (a teacher
         voxel is only distilled where it AGREES with GT and is confident, else the GT seg loss
         dominates -> we don't blanket-copy the teacher's anterior<->posterior confusions).
  6. DATA — T1 = 27 labelled CT + 998 unlabelled CT (VolF KD). T2 = 105 real TEE + 49 external
     MVSeg2023 labelled (Dataset912_MVAATEE_ext); extras in TRAIN folds only; val = 21 real (leak-safe
     splits already built). T2 stream reads preprocessed_ext.
  7. PER-TASK PATCH — T1 = [112,128,160] (VolF/U20 patch, unified); T2 = [112,160,160] big-patch
     (fully-conv net accepts different task patches). Env MVAA_T2_PATCH.
  8. NO EMA / UniMatch / ResEnc-L / prompt-arch changes (deferred v2).

LEAK CONTROL (mandatory, else the CV headline is invalid): fold k's U20 init, VolF teacher, and
ext-fusion T2 teacher must NOT have seen fold k's held-out labels. U20 f_k trained without f_k labels;
VolF v3 cache is strict OOF/unlabeled; the T2 ext-fusion teacher cache is fold_k IN-FOLD (fold_k legs,
which held out fold_k's 21 real val, predict ONLY on fold_k's 133 TRAIN cases). The student's per-fold
val (21 real T2 / ~5-6 T1) is held out both sides.

LAUNCH (primary dataset = D011, ResEnc-M plans, like U20):
    nnUNetv2_train 11 3d_fullres <FOLD> -tr nnUNetTrainerMVAAUniSeg_v3_150epochs -p nnUNetResEncUNetMPlans --npz
with per-fold env: MVAA_U20_INIT_CKPT, T1KD_TEACHER_LAB/UNLAB (VolF v3), T2KD_TEACHER_DIR (per-fold
ext-fusion cache), T1SEL_MODE=selective, T2SEL_MODE=selective.

ENV knobs (all optional; defaults per the review):
  MVAA_V3_EPOCHS(150) MVAA_V3_LR(1e-3) MVAA_V3_STREAM("t1lab,t2,t1u,t2")
  MVAA_V3_FREEZE_FRAC(0.12) MVAA_V3_EARLY_KEEP(3) MVAA_V3_DEEP_LR_MULT(0.1) MVAA_T2_PATCH("112,160,160")
  T2SEL_MODE(selective) T2SEL_CONF_GAMMA(1.0) T2SEL_DISAGREE_FLOOR(0.05)
  MVAA_T2_PREP / MVAA_T2_SPLITS / MVAA_T2_PLANS / MVAA_T2_DJSON (default = preprocessed_ext D912)
  + inherited: T1KD_ALPHA/BETA/TAU/RAMPUP, T2KD_ALPHA/TAU/RAMPUP, T1SEL_*.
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
from trainers.trainer_t1t2_kd_ssl import S_T1LAB, S_T1U, S_T2, _alternating_streams
from trainers.trainer_selective_kd import (
    _PackedReliabilityKDDataLoader,
    _PackedReliabilityUnlabKDDataLoader,
    nnUNetTrainerMVAAUniSeg_T1T2KDSSLSelective_30epochs,
)

ROOT = os.environ.get("MVAA_ROOT", "/path/to/mvaa_root")
_PE = f"{ROOT}/t2root/20_nnunet/preprocessed_ext/Dataset912_MVAATEE_ext"
T2_PREP_DEFAULT = f"{_PE}/nnUNetPlans_3d_fullres"
T2_SPLITS_DEFAULT = f"{_PE}/splits_final.json"
T2_PLANS_DEFAULT = f"{_PE}/nnUNetPlans.json"
T2_DJSON_DEFAULT = f"{_PE}/dataset.json"


def _strip(name):
    for p in ("module.", "_orig_mod."):
        if name.startswith(p):
            name = name[len(p):]
    return name


class nnUNetTrainerMVAAUniSeg_v3_150epochs(
        nnUNetTrainerMVAAUniSeg_T1T2KDSSLSelective_30epochs):

    def __init__(self, plans, configuration, fold, dataset_json, device=None):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # ---- schedule (gentle FT from the converged U20) ----
        self.num_epochs = int(os.environ.get("MVAA_V3_EPOCHS", "150"))
        self.initial_lr = float(os.environ.get("MVAA_V3_LR", "0.001"))
        # ---- 1:1 task balance (T1 lab+unlab ~= T2) ----
        self.stream_pattern = [s.strip() for s in
                               os.environ.get("MVAA_V3_STREAM", "t1lab,t2,t1u,t2").split(",")
                               if s.strip()]
        # ---- external T2 data (student T2 stream) ----
        self.t2_prep = os.environ.get("MVAA_T2_PREP", T2_PREP_DEFAULT)
        self.t2_splits = os.environ.get("MVAA_T2_SPLITS", T2_SPLITS_DEFAULT)
        self.t2_plans = os.environ.get("MVAA_T2_PLANS", T2_PLANS_DEFAULT)
        self.t2_djson = os.environ.get("MVAA_T2_DJSON", T2_DJSON_DEFAULT)
        # NOTE: the UniSeg prompt is a FIXED-SIZE spatial parameter tied to the net's build-patch
        # bottleneck grid (the D011 [112,128,160] grid). A different T2 patch (e.g. the big-patch
        # [112,160,160]) makes the bottleneck spatial size differ -> UniSegPrompt.forward's cat fails
        # (smoke-proven: "Expected size 5 but got size 4"). So the T2 stream MUST match the build
        # patch; the big-patch global context is instead distilled in via the ext-fusion KD teacher
        # (its big-patch leg). A true per-task student patch is a deferred v2 (prompt-flexible net).
        self.t2_patch = tuple(int(x) for x in
                              os.environ.get("MVAA_T2_PATCH", "112,128,160").split(","))
        # ---- selective T2 KD ----
        self.t2sel_mode = os.environ.get("T2SEL_MODE", "selective").strip().lower()
        self.t2sel_conf_gamma = float(os.environ.get("T2SEL_CONF_GAMMA", "1.0"))
        self.t2sel_disagree_floor = float(os.environ.get("T2SEL_DISAGREE_FLOOR", "0.05"))
        # ---- encoder freeze schedule ----
        self.freeze_frac = float(os.environ.get("MVAA_V3_FREEZE_FRAC", "0.12"))
        self.freeze_epochs = int(round(self.freeze_frac * self.num_epochs))
        self.enc_early_keep = int(os.environ.get("MVAA_V3_EARLY_KEEP", "3"))
        self.deep_lr_mult = float(os.environ.get("MVAA_V3_DEEP_LR_MULT", "0.1"))
        self._freeze_hooks_done = False
        self._freeze_names = None                      # (early_frozen, deep_adapt) name sets
        self._freeze_phase = 1
        self._freeze_gnorm = {"early": 0.0, "deep": 0.0, "dec": 0.0}
        self._last_t2sel = {"w_mean": 1.0, "agree": 1.0, "conf": 1.0}

    # ---------- param-group classification + deep-encoder 0.1x grad hook ----------
    def _classify_params(self):
        early, deep, dec = set(), set(), set()
        for name, _ in self.network.named_parameters():
            s = _strip(name)
            if s.startswith("stem."):
                early.add(name)
            elif s.startswith("enc_rest."):
                stage = int(s.split(".")[1])
                (early if stage < self.enc_early_keep else deep).add(name)
            else:  # prompt / dec_stages / dec_transpconvs / seg_heads  -> always trainable
                dec.add(name)
        assert early and deep and dec, f"freeze classify empty: |early|={len(early)} |deep|={len(deep)} |dec|={len(dec)}"
        return early, deep, dec

    def _register_freeze(self):
        if self._freeze_hooks_done:
            return
        early, deep, dec = self._classify_params()
        self._freeze_names = (early, deep, dec)
        # deep-encoder params get an always-on grad-scale hook (=> effective DEEP_LR_MULT x LR when
        # unfrozen; irrelevant while frozen because requires_grad=False blocks grad entirely).
        params = dict(self.network.named_parameters())
        m = self.deep_lr_mult
        for nm in deep:
            params[nm].register_hook(lambda g, _m=m: g * _m)
        self._freeze_hooks_done = True
        self.print_to_log_file(
            f"[FREEZE] classified early_frozen={len(early)} deep_adapt={len(deep)} "
            f"(0.1x hook, unfreeze@ep{self.freeze_epochs}) trainable_full={len(dec)} "
            f"early_keep={self.enc_early_keep} freeze_epochs={self.freeze_epochs}/{self.num_epochs}")

    def _apply_phase(self):
        early, deep, dec = self._freeze_names
        params = dict(self.network.named_parameters())
        phase = 1 if self.current_epoch < self.freeze_epochs else 2
        for nm in early:                       # earliest stages: frozen THROUGHOUT
            params[nm].requires_grad_(False)
        for nm in deep:                        # deep encoder: frozen in phase 1, adapt (0.1x) in phase 2
            params[nm].requires_grad_(phase == 2)
        for nm in dec:                         # prompt + decoder + heads: always trainable
            params[nm].requires_grad_(True)
        self._freeze_phase = phase

    def initialize(self):
        super().initialize()                   # builds net + strict U20 load (selective parent)
        self._register_freeze()

    def on_train_epoch_start(self):
        self._apply_phase()                    # set requires_grad for this epoch's phase
        super().on_train_epoch_start()

    # ---------- dataloaders: T1 selective (VolF) + T2 selective+external + T1u; 1:1 streams ----------
    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        t1_patch = self.configuration_manager.patch_size          # [112,128,160] = the net build patch
        t2_patch = list(self.t2_patch)
        # HARD GUARD: the UniSeg prompt is a fixed-size spatial parameter on the build-patch bottleneck
        # grid -> a different T2 patch crashes UniSegPrompt.forward's cat. Fail fast (not mid-train).
        assert tuple(t2_patch) == tuple(t1_patch), (
            f"UniSeg prompt is grid-fixed: T2 patch {tuple(t2_patch)} must equal the build patch "
            f"{tuple(t1_patch)} (big-patch context is distilled via the ext-fusion KD teacher, not the "
            f"student patch). Set MVAA_T2_PATCH={','.join(map(str, t1_patch))}.")
        ds_scales = self._get_deep_supervision_scales()           # patch-independent (cum strides)
        rotation, dummy2d, t1_init, mirror = \
            self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        # ---- T1 (D011) ----
        t1_lm = self.label_manager
        t1_tr_ds, t1_val_ds = self.get_tr_and_val_datasets()
        # ---- T2 (external Dataset912) ----
        t2_pm = PlansManager(self.t2_plans)
        t2_cm = t2_pm.get_configuration("3d_fullres")
        t2_lm = t2_pm.get_label_manager(load_json(self.t2_djson))
        split = load_json(self.t2_splits)[self.fold]
        ds_class = infer_dataset_class(self.t2_prep)
        t2_tr_ds = ds_class(self.t2_prep, split["train"], folder_with_segs_from_previous_stage=None)
        t2_val_ds = ds_class(self.t2_prep, split["val"], folder_with_segs_from_previous_stage=None)
        nproc = max(1, get_allowed_n_proc_DA() // 4)

        # -- T1 lab (selective VolF KD; reliability-packed) --
        tf_t1 = self.get_training_transforms(
            t1_patch, rotation, ds_scales, mirror, dummy2d,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded, foreground_labels=t1_lm.foreground_labels,
            regions=None, ignore_label=t1_lm.ignore_label)
        dl_t1 = _PackedReliabilityKDDataLoader(
            t1_tr_ds, self.batch_size, t1_init, t1_patch, t1_lm,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None, transforms=tf_t1,
            probabilistic_oversampling=self.probabilistic_oversampling).set_teacher(self.t1_teacher_lab)

        # -- T2 (external data; ext-fusion KD teacher; BIG-PATCH [112,160,160]) --
        # init_patch = t2_patch (accept minor rotation edge-pad; negligible for the central valve).
        tf_t2 = self.get_training_transforms(
            t2_patch, rotation, ds_scales, mirror, dummy2d,
            use_mask_for_norm=t2_cm.use_mask_for_norm, is_cascaded=self.is_cascaded,
            foreground_labels=t2_lm.foreground_labels, regions=None, ignore_label=t2_lm.ignore_label)
        dl_t2 = _KDDataLoader(
            t2_tr_ds, self.batch_size, t2_patch, t2_patch, t2_lm,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None, transforms=tf_t2,
            probabilistic_oversampling=self.probabilistic_oversampling).set_teacher(self.teacher_dir)

        # -- T1 unlabeled (selective VolF KD; 998) --
        keys = sorted(os.path.basename(p)[:-4]
                      for p in glob.glob(os.path.join(self.t1_teacher_unlab, "*.npz")))
        assert keys, f"no T1 unlabeled cache in {self.t1_teacher_unlab}"
        dl_t1u = _PackedReliabilityUnlabKDDataLoader(
            self.t1_teacher_unlab, keys, self.batch_size, t1_init, t1_patch, t1_lm,
            transforms=tf_t1, oversample_foreground_percent=self.t1u_oversample)

        # -- val: T1 (D011 val) + T2 (21 real, ext splits val) --
        dv_t1 = self._build_one(
            t1_val_ds, t1_lm, self.configuration_manager.use_mask_for_norm,
            t1_lm.foreground_labels, t1_lm.ignore_label, t1_patch, None, ds_scales,
            rotation, mirror, dummy2d, is_train=False)
        dv_t2 = self._build_one(
            t2_val_ds, t2_lm, t2_cm.use_mask_for_norm, t2_lm.foreground_labels,
            t2_lm.ignore_label, t2_patch, None, ds_scales, rotation, mirror, dummy2d,
            is_train=False)

        g_train = _alternating_streams(
            {S_T1LAB: self._augment(dl_t1, nproc),
             S_T2: self._augment(dl_t2, nproc),
             S_T1U: self._augment(dl_t1u, nproc)}, self.stream_pattern)
        g_val = _alternating_streams(
            {S_T1LAB: self._augment(dv_t1, max(1, nproc // 2)),
             S_T2: self._augment(dv_t2, max(1, nproc // 2))}, [S_T1LAB, S_T2])
        n_t2_ext = sum("ext" in c for c in split["train"])
        self.print_to_log_file(
            f"[V3:data] t1_lab={self.t1_teacher_lab} t1_unlab={self.t1_teacher_unlab} "
            f"n_unlab={len(keys)} t2_prep={self.t2_prep} t2_teacher={self.teacher_dir} "
            f"t2_train={len(split['train'])}({n_t2_ext} ext) t2_val={len(split['val'])} "
            f"t1_patch={tuple(t1_patch)} t2_patch={tuple(t2_patch)} stream={self.stream_pattern} "
            f"t2sel={self.t2sel_mode}")
        assert n_t2_ext == 49 and len(split["val"]) == 21, "external-T2 splits not leak-safe as expected"
        return g_train, g_val

    # ---------- selective T2 KD: gate by (teacher==GT) AND teacher confidence ----------
    def _t2_kd_selective(self, output, teacher, teacher_mask, target):
        logits = output[0] if isinstance(output, (list, tuple)) else output      # [B,3,*]
        raw = teacher.float().to(logits.device)
        vox_valid = (raw.sum(dim=1) > 0.5).float()                               # in-volume
        q = raw.clamp_min(1e-6)
        q = q / q.sum(dim=1, keepdim=True)                                       # [B,3,*] softmax target
        tau = self.kd_tau
        log_p = F.log_softmax(logits.float() / tau, dim=1)
        kl_vox = (q * (torch.log(q) - log_p)).sum(dim=1)                         # [B,*]

        conf = q.max(dim=1).values                                              # teacher confidence
        agree = torch.ones_like(kl_vox)
        if self.t2sel_mode == "selective":
            gt = target[0] if isinstance(target, (list, tuple)) else target
            gt = gt.to(logits.device)
            if gt.dim() == logits.dim():
                gt = gt[:, 0]
            gt = gt.long().clamp_min(0)                                          # {0,1,2} (ignore/-1 -> 0)
            agree = (q.argmax(dim=1) == gt).float()                             # hard GT overrides teacher
            weight = agree * conf.clamp(0.0, 1.0).pow(self.t2sel_conf_gamma) \
                + self.t2sel_disagree_floor * (1.0 - agree)                     # confident+agreeing voxels dominate
        else:
            weight = torch.ones_like(kl_vox)
        weight = weight * vox_valid

        denom = weight.flatten(1).sum(dim=1).clamp(min=1.0)
        per_sample = (kl_vox * weight).flatten(1).sum(dim=1) / denom
        m = teacher_mask.float().to(logits.device)
        kd = (per_sample * m).sum() / m.sum().clamp(min=1.0)
        with torch.no_grad():
            vm = vox_valid > 0.5
            self._last_t2sel = {
                "w_mean": float(weight[vm].mean()) if vm.any() else 0.0,
                "agree": float(agree[vm].mean()) if vm.any() else 1.0,
                "conf": float(conf[vm].mean()) if vm.any() else 0.0,
            }
        return kd * (tau * tau), int(m.sum().item())

    # ---------- train_step: KDSSL streams, but T2 uses selective (GT-gated) KD + freeze bookkeeping ----------
    def train_step(self, batch):
        from torch import autocast
        from nnunetv2.utilities.helpers import dummy_context
        stream = batch.get("stream", S_T2)
        task_id = int(batch["task_id"])
        data = batch["data"].to(self.device, non_blocking=True)
        target = batch["target"]
        target = [t.to(self.device, non_blocking=True) for t in target] if isinstance(target, list) \
            else target.to(self.device, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            output = self.network(data, task_id)
            if stream == S_T1U:
                beta = self._t1_beta()
                if beta > 0.0:
                    teacher = batch["teacher"]
                    tmask = batch.get("teacher_mask", torch.ones(data.shape[0]))
                    l_kd, n_kd = self._t1_kd_loss(output, teacher, tmask)
                    loss = beta * l_kd
                    self._last_t1kd.update(beta=float(beta), l_kd_unlab=float(l_kd.detach()), n_unlab=n_kd)
                else:
                    loss = (output[0] if isinstance(output, (list, tuple)) else output).sum() * 0.0
                l_log = loss
            else:
                l_seg = self.loss(output, target)
                if stream == S_T1LAB:
                    alpha = self._t1_alpha()
                    if alpha > 0.0 and "teacher" in batch:
                        teacher = batch["teacher"]
                        tmask = batch.get("teacher_mask", torch.ones(data.shape[0]))
                        l_kd, n_kd = self._t1_kd_loss(output, teacher, tmask)   # selective T1 (parent)
                        loss = (1.0 - alpha) * l_seg + alpha * l_kd
                        self._last_t1kd.update(alpha=float(alpha), l_kd_lab=float(l_kd.detach()),
                                               l_seg_t1=float(l_seg.detach()), n_lab=n_kd)
                    else:
                        loss = l_seg
                    l_log = l_seg
                else:  # ---- T2: selective ext-fusion KD (GT-gated) ----
                    alpha2 = self._kd_alpha()
                    if alpha2 > 0.0 and "teacher" in batch:
                        teacher = batch["teacher"]
                        tmask = batch.get("teacher_mask", torch.ones(data.shape[0]))
                        l_kd2, n_kd2 = self._t2_kd_selective(output, teacher, tmask, target)
                        loss = (1.0 - alpha2) * l_seg + alpha2 * l_kd2
                        self._last_kd.update(alpha=float(alpha2), l_kd=float(l_kd2.detach()),
                                             l_seg_t2=float(l_seg.detach()), n_kd=n_kd2)
                    else:
                        loss = l_seg
                    l_log = l_seg
        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            self._collect_freeze_gnorm()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer); self.grad_scaler.update()
        else:
            loss.backward()
            self._collect_freeze_gnorm()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return {"loss": l_log.detach().cpu().numpy()}

    def _collect_freeze_gnorm(self):
        if self._freeze_names is None:
            return
        early, deep, dec = self._freeze_names
        params = dict(self.network.named_parameters())

        def gn(names):
            tot = 0.0
            for nm in names:
                g = params[nm].grad
                if g is not None:
                    tot += float(g.detach().float().norm().item()) ** 2
            return tot ** 0.5
        # keep the max over the epoch (a single frozen step could be 0 by chance otherwise)
        self._freeze_gnorm = {
            "early": max(self._freeze_gnorm["early"], gn(early)),
            "deep": max(self._freeze_gnorm["deep"], gn(deep)),
            "dec": max(self._freeze_gnorm["dec"], gn(dec)),
        }

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        g = self._freeze_gnorm
        self.print_to_log_file(
            f"[FREEZE] ep{self.current_epoch} phase={self._freeze_phase} "
            f"g_early={g['early']:.4e} g_deep={g['deep']:.4e} g_dec={g['dec']:.4e}")
        self._freeze_gnorm = {"early": 0.0, "deep": 0.0, "dec": 0.0}

    def on_validation_epoch_end(self, val_outputs):
        super().on_validation_epoch_end(val_outputs)
        s = self._last_t2sel
        self.print_to_log_file(
            f"[T2SELECTIVE] ep{self.current_epoch} mode={self.t2sel_mode} "
            f"w_mean={s['w_mean']:.4f} agree={s['agree']:.4f} conf={s['conf']:.4f}")
