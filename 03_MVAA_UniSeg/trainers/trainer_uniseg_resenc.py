"""
MVAA-UniSeg ResEnc-M trainer — joint T1+T2 UniSeg on the residual-encoder backbone.

IDENTICAL training recipe to nnUNetTrainerMVAAUniSeg_250epochs (the K=1 PlainConv base U01:
per-task encoder stem + per-task seg head + UniSeg dynamic prompt; alternating single-task batches;
DA5 aug; per-modality norm; unified D011 patch; class-count-agnostic DC_and_CE loss; per-task val;
perform_actual_validation no-op) EXCEPT the network trunk is the ResEnc-M ResidualEncoder
(nets.net_uniseg.MVAAUniSegResEncNet) instead of PlainConv. Goal: close T2 (ResEnc-M
single-task expert) inside the joint net while keeping T1.

LAUNCH (primary dataset = D011, ResEnc-M plans):
    nnUNetv2_train 11 3d_fullres 0 -tr nnUNetTrainerMVAAUniSeg_ResEncM_250epochs -p nnUNetResEncUNetMPlans --npz
The `-p nnUNetResEncUNetMPlans` makes configuration_manager.network_arch_init_kwargs already carry
the ResEnc-M arch_kwargs (features_per_stage, strides, n_blocks_per_stage, n_conv_per_stage_decoder,
block); build_network_architecture below passes them straight to the ResEnc net (NO hardcoding).

NOTE the patch_size and batch_size of D011's nnUNetResEncUNetMPlans 3d_fullres are the SAME as
nnUNetPlans ([112,128,160], bs 2), so the UniSeg prompt grid is unchanged and the joint-data /
unified-patch machinery (incl. the T2/D012 loader, which is read from its OWN nnUNetPlans) is
untouched. (T2 is still cropped to the unified D011 patch as in the base trainer.)
"""
from trainers.trainer_uniseg_plainconv import nnUNetTrainerMVAAUniSeg_250epochs
from nets.net_uniseg import MVAAUniSegResEncNet, TASK_OUT_CH


class nnUNetTrainerMVAAUniSeg_ResEncM_250epochs(nnUNetTrainerMVAAUniSeg_250epochs):

    N_PER_TASK_STAGES = 1                # K=1 (per-task = encoder stem + stages[0]); inherits task_pattern [T1,T2]

    # ---- network: the partially-shared UniSeg net on the ResEnc-M residual trunk ----
    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        # Pass the ResEnc-M plan's EXACT arch_kwargs (must be launched with -p nnUNetResEncUNetMPlans
        # so configuration_manager.network_arch_init_kwargs are the ResEnc-M ones). num_input_channels=1
        # for both tasks; per-task seg heads define their own #classes -> num_output_channels ignored.
        # cls.N_PER_TASK_STAGES lets an L3 variant give each task more private early stages.
        arch = dict(configuration_manager.network_arch_init_kwargs)
        keep = {k: arch[k] for k in ("n_stages", "features_per_stage", "kernel_sizes", "strides",
                                     "n_blocks_per_stage", "n_conv_per_stage_decoder",
                                     "bottleneck_channels", "stem_channels") if k in arch}
        net = MVAAUniSegResEncNet(n_task=2, task_out_ch=TASK_OUT_CH, input_channels=1,
                                  patch=tuple(configuration_manager.patch_size),
                                  deep_supervision=enable_deep_supervision, arch=keep,
                                  n_per_task_stages=cls.N_PER_TASK_STAGES)
        return net
