"""
MVAA-UniSeg nnU-Net v2 multi-task trainer (PlainConv trunk — the first joint-training recipe).

Goal: train ONE partially-shared UniSeg network (nets.net_uniseg_plainconv.MVAAUniSegNet) jointly on
T1 (Dataset011_MVAACT, CT) + T2 (Dataset012_MVAATEE, TEE), nnU-Net-native (DA5 aug, real
preprocessing, sliding-window inference) so each task's DSC is directly LB-comparable to the
DA5 (T1) / ResEnc-M (T2) single-task experts.

Launched as the PRIMARY dataset = D011:  nnUNetv2_train 11 3d_fullres 0 -tr nnUNetTrainerMVAAUniSeg_250epochs -p nnUNetPlans
T2 (D012) is read from its own preprocessed folder (per-modality norm preserved); both tasks
are cropped to the UNIFIED patch = D011's patch (so the UniSeg prompt-bank grid is fixed).

Design decisions: PlainConv/DA5 trunk; per-modality norm (each task its own
nnU-Net preprocessing); unified patch; per-task encoder STEM + per-task seg HEAD; shared trunk;
faithful UniSeg dynamic prompt.

==================  VERIFY POINTS (search "VERIFY")  ==================
 V1 nnUNetDataLoader __init__ arg order/names vs the installed version.
 V2 get_training_transforms / get_validation_transforms signature (DA5 override) vs installed.
 V3 PlansManager API: get_configuration / get_label_manager / load names; D012 plans/dataset paths.
 V4 single-task-per-batch is REQUIRED (network forward takes ONE task_id). The alternating wrapper
    guarantees each batch is single-task — confirm no nnU-Net code reshuffles batches downstream.
 V5 deep-supervision toggle: we set network.do_ds (NOT mod.decoder.deep_supervision).
 V6 online validation_step with two different label sets (T1: 1 fg, T2: 2 fg) — we pad tp/fp/fn
    to 2 fg slots; confirm on_validation_epoch_end/collate handles equal-length arrays.
 V7 perform_actual_validation is overridden to a no-op (the nnUNetPredictor calls network(x) with
    no task_id); final per-task DSC is produced by a SEPARATE per-task inference script. Confirm
    this doesn't break checkpointing / training completion.
 V8 batch_size: D011 plan bs (=2). Both tasks use it. oversample_foreground_percent applies per task.
================================================================================
"""
import os
import numpy as np
import torch
from torch import autocast

from batchgenerators.utilities.file_and_folder_operations import load_json, join
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import NonDetMultiThreadedAugmenter
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter

from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerDA5_250epochs import \
    nnUNetTrainerDA5_250epochs
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA
from nnunetv2.utilities.helpers import dummy_context
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper

# the network (per-task stem + per-task head + UniSeg prompt). Import path is added to PYTHONPATH
# by the launcher (this directory on PYTHONPATH) OR this trainer is co-located with it.
from nets.net_uniseg_plainconv import MVAAUniSegNet, TASK_OUT_CH, TASK_T1, TASK_T2

# ---- D012 (TEE) source (per-modality norm kept; read directly, NOT combined) ---------------
ROOT = os.environ.get("MVAA_ROOT", "/path/to/mvaa_root")
D012_PREP = f"{ROOT}/t2root/20_nnunet/preprocessed/Dataset012_MVAATEE/nnUNetPlans_3d_fullres"
D012_DIR = f"{ROOT}/t2root/20_nnunet/preprocessed/Dataset012_MVAATEE"
D012_PLANS = f"{D012_DIR}/nnUNetPlans.json"
D012_DATASET_JSON = f"{D012_DIR}/dataset.json"
D012_SPLITS = f"{D012_DIR}/splits_final.json"


def _alternating(gens, pattern):
    """Yield single-task batches cycling `pattern` (list of task_ids), tagging batch['task_id'].
    pattern [0,1] = 1:1 balanced; [0,0,1] = 2:1 T1-favored (lever L2)."""
    i = 0
    while True:
        t = pattern[i % len(pattern)]
        b = next(gens[t]); b['task_id'] = t
        yield b
        i += 1


class nnUNetTrainerMVAAUniSeg_250epochs(nnUNetTrainerDA5_250epochs):

    # tunables overridden by improvement variants (toward beating the per-task experts):
    task_pattern = [TASK_T1, TASK_T2]    # batch task cycle (1:1). T1-favored variants override.
    N_PER_TASK_STAGES = 1                # per-task encoder stages (L3). variants set >1.

    def __init__(self, plans, configuration, fold, dataset_json, device=None):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # Fairness (VERIFY V4/V8): alternating halves per-task updates. 500 train / 100 val iters
        # => ~250/50 PER TASK, matching single-task DA5_250epochs (250/50). num_epochs=250 (DA5_250).
        self.num_iterations_per_epoch = 500
        self.num_val_iterations_per_epoch = 100

    # ---- network: the partially-shared UniSeg net (per-task heads; ignores single num_output) ----
    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        # Build with the D011 plan's EXACT arch_kwargs (VERIFY: never hardcode strides;
        # the real last stride is [1,2,2]). num_input_channels=1 for both tasks; per-task seg heads
        # define their own #classes, so num_output_channels is ignored. cls.N_PER_TASK_STAGES lets
        # the L3 variant give each task more private early/mid encoder stages.
        arch = dict(configuration_manager.network_arch_init_kwargs)
        keep = {k: arch[k] for k in ("n_stages", "features_per_stage", "kernel_sizes", "strides",
                                     "n_conv_per_stage", "n_conv_per_stage_decoder") if k in arch}
        net = MVAAUniSegNet(n_task=2, task_out_ch=TASK_OUT_CH, input_channels=1,
                            patch=tuple(configuration_manager.patch_size),
                            deep_supervision=enable_deep_supervision, arch=keep,
                            n_per_task_stages=cls.N_PER_TASK_STAGES)
        return net

    def set_deep_supervision_enabled(self, enabled: bool):
        # VERIFY V5: our net uses .do_ds (not .decoder.deep_supervision)
        mod = self.network.module if self.is_ddp else self.network
        if hasattr(mod, "_orig_mod"):
            mod = mod._orig_mod
        mod.do_ds = enabled

    # ---- dataloaders: TWO per-task loaders at the UNIFIED patch, then alternate ----
    def _build_one(self, dataset, label_manager, use_mask_for_norm, foreground_labels, ignore_label,
                   patch_size, init_patch, ds_scales, rotation, mirror, dummy2d, is_train):
        # VERIFY V2: DA5 get_training_transforms / get_validation_transforms signatures
        if is_train:
            tf = self.get_training_transforms(
                patch_size, rotation, ds_scales, mirror, dummy2d,
                use_mask_for_norm=use_mask_for_norm, is_cascaded=self.is_cascaded,
                foreground_labels=foreground_labels, regions=None, ignore_label=ignore_label)
            ip = init_patch
        else:
            tf = self.get_validation_transforms(ds_scales, is_cascaded=self.is_cascaded,
                                                foreground_labels=foreground_labels, regions=None,
                                                ignore_label=ignore_label)
            ip = patch_size
        # VERIFY V1: nnUNetDataLoader signature
        dl = nnUNetDataLoader(dataset, self.batch_size, ip, patch_size, label_manager,
                              oversample_foreground_percent=self.oversample_foreground_percent,
                              sampling_probabilities=None, pad_sides=None, transforms=tf,
                              probabilistic_oversampling=self.probabilistic_oversampling)
        return dl

    def _augment(self, dl, nproc):
        if nproc == 0:
            return SingleThreadedAugmenter(dl, None)
        return NonDetMultiThreadedAugmenter(data_loader=dl, transform=None, num_processes=max(1, nproc),
                                            num_cached=max(2, nproc // 2), seeds=None,
                                            pin_memory=self.device.type == 'cuda', wait_time=0.002)

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(self.preprocessed_dataset_folder)
        patch_size = self.configuration_manager.patch_size            # D011 patch = UNIFIED patch
        ds_scales = self._get_deep_supervision_scales()
        rotation, dummy2d, init_patch, mirror = \
            self.configure_rotation_dummyDA_mirroring_and_inital_patch_size()

        # ---- T1 (primary = D011) ----
        t1_lm = self.label_manager
        t1_tr_ds, t1_val_ds = self.get_tr_and_val_datasets()
        # ---- T2 (D012, read directly; per-modality norm preserved) ----
        # VERIFY V3: PlansManager API + paths
        t2_pm = PlansManager(D012_PLANS)
        t2_cm = t2_pm.get_configuration('3d_fullres')
        t2_lm = t2_pm.get_label_manager(load_json(D012_DATASET_JSON))
        sp = load_json(D012_SPLITS)[self.fold]
        DSClass = infer_dataset_class(D012_PREP)
        t2_tr_ds = DSClass(D012_PREP, sp['train'], folder_with_segs_from_previous_stage=None)
        t2_val_ds = DSClass(D012_PREP, sp['val'], folder_with_segs_from_previous_stage=None)

        nproc = max(1, get_allowed_n_proc_DA() // 4)                  # 4 augmenters share the CPU budget
        # train loaders
        dl_t1 = self._build_one(t1_tr_ds, t1_lm, self.configuration_manager.use_mask_for_norm,
                                t1_lm.foreground_labels, t1_lm.ignore_label, patch_size, init_patch,
                                ds_scales, rotation, mirror, dummy2d, is_train=True)
        dl_t2 = self._build_one(t2_tr_ds, t2_lm, t2_cm.use_mask_for_norm, t2_lm.foreground_labels,
                                t2_lm.ignore_label, patch_size, init_patch, ds_scales, rotation,
                                mirror, dummy2d, is_train=True)
        # val loaders
        dv_t1 = self._build_one(t1_val_ds, t1_lm, self.configuration_manager.use_mask_for_norm,
                                t1_lm.foreground_labels, t1_lm.ignore_label, patch_size, None,
                                ds_scales, rotation, mirror, dummy2d, is_train=False)
        dv_t2 = self._build_one(t2_val_ds, t2_lm, t2_cm.use_mask_for_norm, t2_lm.foreground_labels,
                                t2_lm.ignore_label, patch_size, None, ds_scales, rotation, mirror,
                                dummy2d, is_train=False)

        # warm up the FOUR underlying augmenters (start background workers) WITHOUT consuming a
        # wrapped batch (VERIFY V4: a plain `next(g_tr)` would discard the first T1 batch). The
        # alternating wrappers then yield from step 0 (T1 first).
        a_t1, a_t2 = self._augment(dl_t1, nproc), self._augment(dl_t2, nproc)
        v_t1, v_t2 = self._augment(dv_t1, max(1, nproc // 2)), self._augment(dv_t2, max(1, nproc // 2))
        g_tr = _alternating({TASK_T1: a_t1, TASK_T2: a_t2}, self.task_pattern)
        g_val = _alternating({TASK_T1: v_t1, TASK_T2: v_t2}, [TASK_T1, TASK_T2])   # val stays balanced
        return g_tr, g_val

    # ---- task-routed train / val steps ----
    # LOSS across the two tasks' DIFFERENT class counts (T1=2 {bg,valve}, T2=3 {bg,ant,post}):
    #   - self.loss = DeepSupervisionWrapper(DC_and_CE_loss(do_bg=False, ignore_label=None)),
    #     built ONCE by the inherited nnUNetTrainer._build_loss from the (T1) label_manager.
    #   - It is CLASS-COUNT-AGNOSTIC, so the SAME loss object is correct for both tasks:
    #       * the network emits the per-task head's channels (T1->2ch, T2->3ch);
    #       * SoftDice applies softmax over the CHANNEL dim + do_bg=False -> dice on the fg
    #         channels only (T1: 1 fg = valve; T2: 2 fg = ant,post), adapting to the channel count;
    #       * RobustCrossEntropyLoss infers #classes from net_output's channel dim vs the
    #         class-index target (T1 target in {0,1}, T2 in {0,1,2});
    #       * ignore_label=None and no regions for BOTH D011/D012, and identical deep-sup scales
    #         (same patch/arch) -> the loss-relevant config is the same for both tasks.
    #   - NO cross-task imbalance in a step: batches are SINGLE-TASK and ALTERNATING (not summed),
    #     so each task's gradient is its own; task balance is enforced by equal step count
    #     (num_iterations_per_epoch=500 -> ~250 each). Magnitudes are comparable (dice averages fg
    #     classes; standard CE). Verified against the nnU-Net DC_and_CE_loss source.
    def _forward_loss(self, batch):
        data = batch['data']; target = batch['target']; task_id = int(batch['task_id'])
        data = data.to(self.device, non_blocking=True)
        target = [i.to(self.device, non_blocking=True) for i in target] if isinstance(target, list) \
            else target.to(self.device, non_blocking=True)
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data, task_id)                    # <-- task-routed (per-task head channels)
            l = self.loss(output, target)                           # class-count-agnostic (see note above)
        return output, target, l, task_id

    def train_step(self, batch):
        self.optimizer.zero_grad(set_to_none=True)
        output, target, l, _ = self._forward_loss(batch)
        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer); self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return {'loss': l.detach().cpu().numpy()}

    def validation_step(self, batch):
        from nnunetv2.training.loss.dice import get_tp_fp_fn_tn
        output, target, l, task_id = self._forward_loss(batch)
        if self.enable_deep_supervision:
            output = output[0]; target = target[0]
        axes = [0] + list(range(2, output.ndim))
        output_seg = output.argmax(1)[:, None]
        pred_onehot = torch.zeros(output.shape, device=output.device, dtype=torch.float16)
        pred_onehot.scatter_(1, output_seg, 1)
        tp, fp, fn, _ = get_tp_fp_fn_tn(pred_onehot, target, axes=axes, mask=None)
        tp = tp.detach().cpu().numpy()[1:]; fp = fp.detach().cpu().numpy()[1:]; fn = fn.detach().cpu().numpy()[1:]
        # PER-TASK keys (consistent across ALL batches; the inactive task contributes zeros so the
        # epoch-end sum is unaffected) — clean per-task monitoring, not a mixed slot (VERIFY V6).
        # T1 has 1 fg (valve); T2 has 2 fg (ant, post). (No ignore label/regions in D011/D012.)
        res = {'loss': l.detach().cpu().numpy(),
               'tp_t1': np.zeros(1), 'fp_t1': np.zeros(1), 'fn_t1': np.zeros(1),
               'tp_t2': np.zeros(2), 'fp_t2': np.zeros(2), 'fn_t2': np.zeros(2)}
        s = 't1' if task_id == TASK_T1 else 't2'
        res[f'tp_{s}'] = tp; res[f'fp_{s}'] = fp; res[f'fn_{s}'] = fn
        return res

    def on_validation_epoch_end(self, val_outputs):
        from nnunetv2.utilities.collate_outputs import collate_outputs
        o = collate_outputs(val_outputs)

        def dice(s):
            tp = np.sum(o[f'tp_{s}'], 0); fp = np.sum(o[f'fp_{s}'], 0); fn = np.sum(o[f'fn_{s}'], 0)
            return [2 * tp[i] / (2 * tp[i] + fp[i] + fn[i] + 1e-8) for i in range(len(tp))]
        d1, d2 = dice('t1'), dice('t2')
        m1, m2 = float(np.mean(d1)), float(np.mean(d2)); mm = (m1 + m2) / 2.0
        # log the standard keys nnU-Net uses (ckpt_best is the EMA of 'mean_fg_dice')
        self.logger.log('val_losses', np.mean(o['loss']), self.current_epoch)
        self.logger.log('mean_fg_dice', mm, self.current_epoch)
        self.logger.log('dice_per_class_or_region', d1 + d2, self.current_epoch)
        self.print_to_log_file(f'[MVAAUniSeg] val_t1 {m1:.4f}  val_t2 {m2:.4f}  mean {mm:.4f}')

    # ---- skip nnU-Net's built-in predictor validation (it calls network(x) w/o task_id) ----
    def perform_actual_validation(self, save_probabilities: bool = False):
        # VERIFY V7: final per-task DSC is produced by a SEPARATE per-task inference script that sets
        # the network's task_id; the built-in predictor cannot pass task_id, so we skip it here.
        self.print_to_log_file("[MVAAUniSeg] skipping built-in perform_actual_validation "
                               "(per-task inference is run separately).")
        return
