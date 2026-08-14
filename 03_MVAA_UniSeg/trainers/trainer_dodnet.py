"""
Task-conditioning ablation, arm 1 of 3: DoDNet — the task signal enters at the LAST LAYER.

A controller reads the task encoding together with an image-level descriptor of the bottleneck and
generates the weights of the segmentation head. The stem, encoder, bottleneck and decoder are one
shared, task-agnostic network. See nets/net_dodnet.py for the architecture and ablation_base.py for
the protocol the three arms share.

    nnUNetv2_train 11 3d_fullres <FOLD> -tr nnUNetTrainerDoDNet -p nnUNetResEncUNetMPlans --npz
"""
import os

from nets.net_uniseg import TASK_OUT_CH
from nets.net_dodnet import MVAADoDNet, HEAD_HIDDEN
from trainers.ablation_base import (
    ABLATION_PARENT, FromScratchNoFreeze, TwoEpochSmokeMixin, arch_kwargs_from_plan)


class nnUNetTrainerDoDNet(FromScratchNoFreeze, ABLATION_PARENT):

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        # Same trunk as the other two arms (the plan's ResEnc-M arch kwargs); the per-task heads
        # define their own class counts, so num_output_channels is ignored.
        return MVAADoDNet(
            n_task=2, task_out_ch=TASK_OUT_CH, input_channels=1,
            patch=tuple(configuration_manager.patch_size),
            deep_supervision=enable_deep_supervision,
            arch=arch_kwargs_from_plan(configuration_manager),
            n_per_task_stages=cls.N_PER_TASK_STAGES,
            head_hidden=int(os.environ.get("MVAA_DODNET_HEAD_HIDDEN", str(HEAD_HIDDEN))))


class nnUNetTrainerDoDNet_2epoch(TwoEpochSmokeMixin, nnUNetTrainerDoDNet):
    pass
