"""
Task-conditioning ablation, arm 3 of 3: MVAA-UniSeg — the task signal enters at BOTH ENDS.

Two learned per-task query vectors are the only task-identity carriers in the network. The same
query drives a CondConv input stem (a mixture of learnable basis kernels, so one shared stem
specialises per task) and a cross-attention bottleneck prompt. This is the model described in the
paper. See nets/net_mvaa_uniseg.py for the architecture and ablation_base.py for the protocol the
three arms share.

    nnUNetv2_train 11 3d_fullres <FOLD> -tr nnUNetTrainerMVAAUniSeg -p nnUNetResEncUNetMPlans --npz
"""
import os

from nets.net_uniseg import TASK_OUT_CH
from nets.net_mvaa_uniseg import (
    MVAAUniSegQueryNet, QUERY_DIM, CONDCONV_R, PROMPT_CH, XATTN_DIM, XATTN_HEADS)
from trainers.ablation_base import (
    ABLATION_PARENT, FromScratchNoFreeze, TwoEpochSmokeMixin, arch_kwargs_from_plan)


class nnUNetTrainerMVAAUniSeg(FromScratchNoFreeze, ABLATION_PARENT):

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager, num_input_channels,
                                   num_output_channels, enable_deep_supervision=True):
        return MVAAUniSegQueryNet(
            n_task=2, task_out_ch=TASK_OUT_CH, input_channels=1,
            patch=tuple(configuration_manager.patch_size),
            deep_supervision=enable_deep_supervision,
            arch=arch_kwargs_from_plan(configuration_manager),
            n_per_task_stages=cls.N_PER_TASK_STAGES,
            query_dim=int(os.environ.get("MVAA_QUERY_DIM", str(QUERY_DIM))),
            condconv_r=int(os.environ.get("MVAA_CONDCONV_R", str(CONDCONV_R))),
            prompt_ch=int(os.environ.get("MVAA_PROMPT_CH", str(PROMPT_CH))),
            xattn_dim=int(os.environ.get("MVAA_XATTN_DIM", str(XATTN_DIM))),
            xattn_heads=int(os.environ.get("MVAA_XATTN_HEADS", str(XATTN_HEADS))))


class nnUNetTrainerMVAAUniSeg_2epoch(TwoEpochSmokeMixin, nnUNetTrainerMVAAUniSeg):
    pass
