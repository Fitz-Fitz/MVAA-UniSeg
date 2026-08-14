"""Network definitions for the MVAA joint CT+TEE universal model.

The three files below are the three arms of the task-conditioning ablation. They share the same
ResEnc-M trunk, the same decoder and the same per-task output channels, and differ ONLY in where
the task identity enters the network:

    net_dodnet.py       LAST LAYER   — a controller generates the segmentation head's weights
    net_uniseg.py       BOTTLENECK   — a learnable prompt bank, plus per-task input stems
    net_mvaa_uniseg.py  BOTH ENDS    — two learned per-task query vectors drive a CondConv input
                                        stem and a cross-attention bottleneck prompt (ours)

net_uniseg_plainconv.py is the same UniSeg design on a PlainConv trunk (the earlier backbone).
"""
