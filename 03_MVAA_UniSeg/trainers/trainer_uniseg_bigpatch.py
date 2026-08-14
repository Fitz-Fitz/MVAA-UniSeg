"""
MVAA-UniSeg ResEnc-M + BIG-PATCH trainer (the `rbp` member) — joint T1+T2 UniSeg on the
residual-encoder backbone, trained at a LARGER patch for more global context.

IDENTICAL to nnUNetTrainerMVAAUniSeg_ResEncM_250epochs (the Round-1 winner B: ResEnc-M UniSeg net,
per-task encoder stem K=1 + per-task seg head + UniSeg dynamic prompt; DA5 aug; per-modality norm;
class-count-agnostic loss; alternating single-task batches; per-task val; perform_actual_validation
no-op) EXCEPT the training/inference patch is enlarged from the ResEnc-M plan's [112,128,160] to
BIG_PATCH (default [128,160,192]). Goal: push universal-T2 toward the expert FUSION (ResEnc-M ⊕
big-patch, 0.8571) inside ONE joint net while holding T1. Big-patch is the documented
T2 lever (more global TEE context: D012 TEE fields are ~206x272, far larger than the base 128x160
crop; D011 CT is ~<=118x170x192, so big-patch ~= whole-organ context for T1 too).

HOW the patch change works (single-point, no net edit):
  * The ResEnc-M UniSeg net (MVAAUniSegResEncNet) is patch-AGNOSTIC: its conv strides/features are
    fixed, so the receptive field/topology just grows with the patch (FOV up, deeper bottleneck
    grid). The net recomputes its UniSeg prompt grid via a dummy pass at patch=configuration_manager
    .patch_size. The dataloader crop and the initial-patch-size DA also read configuration_manager
    .patch_size. ConfigurationManager.patch_size is a LIVE read of configuration['patch_size'].
  * Therefore overriding self.configuration_manager.configuration['patch_size'] = BIG_PATCH ONCE in
    __init__ (before get_dataloaders / build_network_architecture run) propagates EVERYWHERE: the
    net build (prompt grid + decoder topology via dummy pass), the T1/T2 data crop, and the
    rotation/initial-patch DA. No hardcoded shapes anywhere.

PATCH divisibility (ResEnc-M strides per axis: z x16, y x32, x x32):
  BIG_PATCH = [128,160,192]: 128/16=8, 160/32=5, 192/32=6 -> clean topology (verified by smoke).
  Fallback (if 80G OOM): [112,160,160] (112/16=7, 160/32=5, 160/32=5) also clean.

LAUNCH (primary dataset = D011, ResEnc-M plans):
    nnUNetv2_train 11 3d_fullres 0 -tr nnUNetTrainerMVAAUniSeg_ResEncMBigPatch_250epochs -p nnUNetResEncUNetMPlans --npz
The `-p nnUNetResEncUNetMPlans` makes configuration_manager.network_arch_init_kwargs carry the
ResEnc-M arch_kwargs (consumed unchanged by the net); we ONLY swap configuration['patch_size'].
"""
# Parent (the Round-1 ResEnc-M winner trainer) lives ONLY in the shadow pylib package -> import it by
# its FULL package path (mirrors how nnU-Net auto-discovery resolves it). We inherit its
# build_network_architecture verbatim (it reads patch=configuration_manager.patch_size, now BIG_PATCH);
# we ONLY override __init__ to swap the configured patch_size.
from trainers.trainer_uniseg_resenc import \
    nnUNetTrainerMVAAUniSeg_ResEncM_250epochs


class nnUNetTrainerMVAAUniSeg_ResEncMBigPatch_250epochs(nnUNetTrainerMVAAUniSeg_ResEncM_250epochs):

    # bigger training/inference patch (more global TEE context = the documented T2 lever).
    # MUST satisfy ResEnc-M stride divisibility: z%16==0, y%32==0, x%32==0. Smoke confirms 80G fit.
    BIG_PATCH = [128, 160, 192]

    def __init__(self, plans, configuration, fold, dataset_json, device=None):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # Single-point patch override: live-read property -> propagates to net build, both task
        # dataloaders (crop), and the rotation/initial-patch DA. Done here (post-super) so every
        # later get_dataloaders/build_network_architecture call sees BIG_PATCH.
        self.configuration_manager.configuration['patch_size'] = list(self.BIG_PATCH)
        self.print_to_log_file(
            f"[RBP] patch_size overridden -> {self.BIG_PATCH} "
            f"(ResEnc-M big-patch; net/loaders/DA all read configuration_manager.patch_size)")

    # network build is inherited verbatim from the ResEnc-M trainer: it reads
    # patch=tuple(configuration_manager.patch_size) -> now BIG_PATCH -> the net's dummy pass
    # recomputes the prompt grid + decoder topology at the bigger patch. arch_kwargs unchanged.
