"""
MVAA-UniSeg ResEnc-M + BIG-PATCH + K=3 PER-TASK STEM trainer (the `u14` member) — joint T1+T2 UniSeg on the
residual-encoder backbone, trained at a LARGER patch, with THREE per-task encoder stages per task.

This is the COMPOSITION of two already-validated, INDEPENDENT levers onto the Round-1 ResEnc-M winner:
  * BIG-PATCH  (variant RBP, trained 5/5, CV T1 0.8577 / T2 0.8438) — inherited verbatim from
    nnUNetTrainerMVAAUniSeg_ResEncMBigPatch_250epochs (patch -> BIG_PATCH=[128,160,192]).
  * K=3 per-task encoder stem (variant PT3, our best universal-T1 family) — an INDEPENDENT
    class-attr toggle N_PER_TASK_STAGES that flows to the ResEnc net ctor as n_per_task_stages.

The ResEnc-M UniSeg net (MVAAUniSegResEncNet) ALREADY honours n_per_task_stages (K>1 builds a nested
per-task stem = encoder-stem + stages[0..K-1] copies PER TASK, shared enc_rest = stages[K:]) — see
net_uniseg.py. So this variant needs NO net edit; we only subclass the validated big-patch
trainer and flip N_PER_TASK_STAGES 1 -> 3. The big-patch override (configuration['patch_size']) and
the ResEnc arch_kwargs plumbing are inherited unchanged from the parent chain.

GOAL: stack the universal-T1 lever (K=3 private early stages) on top of the universal-T2 lever
(ResEnc-M + big-patch global context) inside ONE joint net — aim to beat BOTH the T1 expert (DA5
and the T2 expert (per-task fusion) with a single universal model.

LAUNCH (primary dataset = D011, ResEnc-M plans):
    nnUNetv2_train 11 3d_fullres <FOLD> -tr nnUNetTrainerMVAAUniSeg_ResEncMBigPatchPT3_250epochs -p nnUNetResEncUNetMPlans --npz
The `-p nnUNetResEncUNetMPlans` makes configuration_manager.network_arch_init_kwargs carry the
ResEnc-M arch_kwargs (consumed unchanged by the net); the parent swaps configuration['patch_size']
-> BIG_PATCH; this class only adds N_PER_TASK_STAGES=3 (K=3 per-task stem).

NOTE (state_dict): K=3 builds a NEW per-task stem topology (nested stages) -> this variant has its
OWN checkpoints; it is NOT load-compatible with the K=1 RBP/ResEnc-M checkpoints (by design).
"""
# Parent (the validated ResEnc-M big-patch trainer) is importable both flat and as a package; import
# it by its FULL package path (mirrors how nnU-Net auto-discovery resolves it). We inherit its
# __init__ (big-patch override) AND its build_network_architecture (reads cls.N_PER_TASK_STAGES ->
# passes n_per_task_stages to the ResEnc net) verbatim; we ONLY flip the K toggle.
from trainers.trainer_uniseg_bigpatch import \
    nnUNetTrainerMVAAUniSeg_ResEncMBigPatch_250epochs


class nnUNetTrainerMVAAUniSeg_ResEncMBigPatchPT3_250epochs(nnUNetTrainerMVAAUniSeg_ResEncMBigPatch_250epochs):

    # K=3 per-task encoder stem (each task owns encoder-stem + stages[0..2]; shared enc_rest =
    # stages[3:]). The ResEnc net builds the nested per-task stem from this; the big-patch override
    # and ResEnc arch_kwargs plumbing are inherited unchanged from the parent.
    N_PER_TASK_STAGES = 3

    # __init__ inherited verbatim (big-patch override -> configuration['patch_size'] = BIG_PATCH).
    # build_network_architecture inherited verbatim: it passes n_per_task_stages=cls.N_PER_TASK_STAGES
    # to MVAAUniSegResEncNet, which now builds the K=3 nested per-task stem on the ResEnc backbone.
