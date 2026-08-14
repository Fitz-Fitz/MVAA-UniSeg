"""
Task-conditioning ablation, arm 2 of 3: UniSeg — the task signal enters at the BOTTLENECK.

A learnable prompt bank holds one map per task; a fusion block turns it into a discriminative
prompt that is selected by task index and concatenated to the bottleneck feature. The input stem is
additionally kept private per task. See nets/net_uniseg.py for the architecture and
ablation_base.py for the protocol the three arms share.

    nnUNetv2_train 11 3d_fullres <FOLD> -tr nnUNetTrainerUniSeg -p nnUNetResEncUNetMPlans --npz
"""
from nets.net_uniseg import MVAAUniSegResEncNet, TASK_OUT_CH
from trainers.ablation_base import (
    ABLATION_PARENT, FromScratchNoFreeze, TwoEpochSmokeMixin, arch_kwargs_from_plan)


class nnUNetTrainerUniSeg(FromScratchNoFreeze, ABLATION_PARENT):

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        return MVAAUniSegResEncNet(
            n_task=2, task_out_ch=TASK_OUT_CH, input_channels=1,
            patch=tuple(configuration_manager.patch_size),
            deep_supervision=enable_deep_supervision,
            arch=arch_kwargs_from_plan(configuration_manager),
            n_per_task_stages=cls.N_PER_TASK_STAGES)


class nnUNetTrainerUniSeg_2epoch(TwoEpochSmokeMixin, nnUNetTrainerUniSeg):
    pass
