"""
Shared setup for the task-conditioning ablation: DoDNet vs UniSeg vs MVAA-UniSeg.

The question the ablation answers is WHERE the task identity should enter a cross-modal universal
model. The three arms live in trainer_dodnet.py, trainer_uniseg.py and trainer_mvaa_uniseg.py, and
each of them overrides exactly one method — `build_network_architecture`. Everything else is
inherited from the same parent (the warm-started selective-KD trainer): the dual selective knowledge
distillation, the [t1lab, t2, t1u, t2] 1:1 stream schedule, the DA5 augmentation, the losses, and the
supplemented TEE dataset. The three arms therefore differ ONLY in the network.

Two deviations from the production recipe, applied identically to all three arms by
`FromScratchNoFreeze` below, because a comparison of architectures must not be confounded by a warm
start that only one of them can consume:

  * FROM SCRATCH — no warm-start checkpoint is loaded; every arm starts from random init.
  * NO FREEZE SCHEDULE — the production trainer freezes the per-task stems and the early shared
    stages to protect a warm-started CT function. With random init there is nothing to protect, so
    all parameters are trainable from epoch 0.

The epoch budget is read from ONE environment variable, `MVAA_ABLATION_EPOCHS` (default 500), so
the three arms cannot silently diverge on training length:

    export MVAA_ABLATION_EPOCHS=500
    nnUNetv2_train 11 3d_fullres <FOLD> -tr nnUNetTrainerDoDNet     -p nnUNetResEncUNetMPlans --npz
    nnUNetv2_train 11 3d_fullres <FOLD> -tr nnUNetTrainerUniSeg     -p nnUNetResEncUNetMPlans --npz
    nnUNetv2_train 11 3d_fullres <FOLD> -tr nnUNetTrainerMVAAUniSeg -p nnUNetResEncUNetMPlans --npz

The distillation teachers and the TEE dataset are configured exactly as for the production trainer
(see trainer_warmstart_kd.py); only the warm-start checkpoint is not needed.
"""
import os

from trainers.trainer_warmstart_kd import nnUNetTrainerMVAAUniSeg_v3_150epochs

ABLATION_EPOCHS_ENV = "MVAA_ABLATION_EPOCHS"
ABLATION_EPOCHS_DEFAULT = 500

# the plan entries that define the ResEnc-M trunk; all three arms build their net from this same set
ARCH_KEYS = ("n_stages", "features_per_stage", "kernel_sizes", "strides", "n_blocks_per_stage",
             "n_conv_per_stage_decoder", "bottleneck_channels", "stem_channels")

# the parent every arm extends — one place to change if the shared recipe is ever re-based
ABLATION_PARENT = nnUNetTrainerMVAAUniSeg_v3_150epochs


def ablation_epochs():
    """The single shared epoch budget. Set at launch; deliberately not hardcoded per arm."""
    return int(os.environ.get(ABLATION_EPOCHS_ENV, str(ABLATION_EPOCHS_DEFAULT)))


def arch_kwargs_from_plan(configuration_manager):
    """The ResEnc-M architecture kwargs, read from the plan the run was launched with.

    Launch with `-p nnUNetResEncUNetMPlans` so these are the residual-encoder values. Every arm
    calls this, so the trunk geometry is provably identical across the three.
    """
    arch = dict(configuration_manager.network_arch_init_kwargs)
    return {k: arch[k] for k in ARCH_KEYS if k in arch}


class FromScratchNoFreeze:
    """Random init (skip the warm start) + no freeze schedule (all params trainable from ep0).

    MRO note: mix this in BEFORE the production trainer so these overrides win. The parent's
    initialize() calls self._register_freeze() and on_train_epoch_start() calls self._apply_phase();
    both resolve here.
    """

    def __init__(self, plans, configuration, fold, dataset_json, device=None):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = ablation_epochs()
        self.freeze_epochs = 0

    def initialize(self):
        self._selective_init_loaded = True     # short-circuit the parent's strict warm-start load
        super().initialize()                   # builds the net (random init)

    def _register_freeze(self):
        # from scratch: nothing to protect -> no param classify, no reduced-LR hook, no assert.
        self._freeze_hooks_done = True
        self._freeze_names = None              # -> _collect_freeze_gnorm() short-circuits (guards on None)
        for p in self.network.parameters():
            p.requires_grad_(True)
        self.print_to_log_file(
            "[ABLATION] freeze schedule DISABLED — all params trainable from ep0; no warm start")

    def _apply_phase(self):
        pass                                   # never freeze anything


class TwoEpochSmokeMixin:
    """Non-gating 2-epoch smoke: validates that an arm initialises and iterates end to end."""

    def __init__(self, plans, configuration, fold, dataset_json, device=None):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 2
        self.num_iterations_per_epoch = 20
        self.num_val_iterations_per_epoch = 4
        self.t1_rampup = 0
        self.kd_rampup = 0
        self._dbg = 0

    def train_step(self, batch):
        if self._dbg < 12:
            self.print_to_log_file(f"[smoke] step {self._dbg} stream={batch.get('stream')} "
                                   f"task_id={int(batch['task_id'])}")
            self._dbg += 1
        return super().train_step(batch)
