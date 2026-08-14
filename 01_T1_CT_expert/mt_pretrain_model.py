"""
nnU-Net-NATIVE universal pretrainer model for the MVAA T1(CT)+T2(TEE) cross-task probe.

DECISIVE DIFFERENCE vs the patch-space probe (`mt_model_film.py`): the SHARED encoder
here is built with the EXACT Dataset011_MVAACT (T1) nnUNetPlans 3d_fullres architecture
(n_stages / features_per_stage / kernel_sizes / strides / n_conv_per_stage), so its
`state_dict()` loads 1:1 into a real nnU-Net `PlainConvUNet.encoder` (the DA5 trainer's
network) with STRICT key + shape match. The previous probe used a different stride/kernel
geometry (last stride [2,2,2], not D011's [1,2,2]) and so was NOT loadable into DA5 -- its
absolute numbers are patch-space and not comparable. This model exists so STAGE-1 produces
an encoder usable as a real nnU-Net init.

The encoder is task/modality AGNOSTIC (one shared 3D encoder). Cross-task conditioning is
factored task x modality FiLM on the bottleneck grid (FiLM-MV-lite, identical math to the
probe's `FiLMBottleneck`). Decoder body is shared; per-structure binary heads {whole,ant,post}
(DoDNet/MultiTalent style). Partial-label supervision handled in the train loop:
  - CT (modality 0) supervises ONLY `whole`.
  - TEE (modality 1) supervises `ant`+`post` (and `whole` via the intra-TEE union aux only).

The ONLY artifact STAGE-2 consumes is `model.encoder.state_dict()` -> loadable into
nnU-Net's `network.encoder`. The FiLM/decoder/heads are pretraining scaffolding, discarded.
"""
import json
import torch
import torch.nn as nn

from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder

# reuse the exact FiLM math + ids from the probe (factored task x modality FiLM, single gate)
from mt_model_film import (
    FiLMBottleneck, HEAD_NAMES,
    STRUCT_WHOLE, STRUCT_ANT, STRUCT_POST, MOD_CT, MOD_TEE,
)

# ---------------------------------------------------------------------------
# D011 (Dataset011_MVAACT) nnUNetPlans 3d_fullres architecture -- the SHARED encoder
# is built with these EXACT params so its state_dict loads 1:1 into DA5's PlainConvUNet
# `network.encoder` (verified by the smoke's strict load). These are READ from the plans
# at build time (D011_PLANS); the literals below are the documented expected values.
# n_stages=6  features=[32,64,128,256,320,320]
# kernel_sizes=[[3,3,3]]*6
# strides=[[1,1,1],[2,2,2],[2,2,2],[2,2,2],[2,2,2],[1,2,2]]   <-- last stage [1,2,2] (NOT [2,2,2])
# n_conv_per_stage=[2,2,2,2,2,2] ; n_conv_per_stage_decoder=[2,2,2,2,2]
# ---------------------------------------------------------------------------
D011_PLANS = ("/path/to/mvaa_root/20_nnunet/preprocessed/"
              "Dataset011_MVAACT/nnUNetPlans.json")
BOTTLENECK_CH = 320


def load_d011_arch(plans_path=D011_PLANS):
    """Read the EXACT D011 3d_fullres encoder arch kwargs from the nnUNetPlans."""
    p = json.load(open(plans_path))
    kw = p["configurations"]["3d_fullres"]["architecture"]["arch_kwargs"]
    return dict(
        n_stages=kw["n_stages"],
        features_per_stage=kw["features_per_stage"],
        kernel_sizes=[list(k) for k in kw["kernel_sizes"]],
        strides=[list(s) for s in kw["strides"]],
        n_conv_per_stage=kw["n_conv_per_stage"],
        n_conv_per_stage_decoder=kw["n_conv_per_stage_decoder"],
    )


def build_encoder(arch, input_channels=1):
    """SHARED 3D PlainConvEncoder with the EXACT D011 geometry (DA5-loadable)."""
    return PlainConvEncoder(
        input_channels=input_channels,
        n_stages=arch["n_stages"],
        features_per_stage=arch["features_per_stage"],
        conv_op=nn.Conv3d,
        kernel_sizes=arch["kernel_sizes"],
        strides=arch["strides"],
        n_conv_per_stage=arch["n_conv_per_stage"],
        conv_bias=True,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"affine": True, "eps": 1e-5},
        dropout_op=None,
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        return_skips=True,
    )


class SharedDecoderMultiHead(nn.Module):
    """ONE shared UNetDecoder body + 3 per-structure 1x1x1 head banks (whole/ant/post).

    Identical structure to the probe's decoder, but built against the D011-geometry encoder
    so the decoder stages match the encoder skip channels. Pretraining-only scaffolding
    (discarded at STAGE-2 -- the finetune builds nnU-Net's own random decoder)."""

    def __init__(self, encoder, n_conv_per_stage_decoder):
        super().__init__()
        dec = UNetDecoder(
            encoder=encoder,
            num_classes=1,                      # placeholder; real heads built below
            n_conv_per_stage=n_conv_per_stage_decoder,
            deep_supervision=True,
            norm_op=nn.InstanceNorm3d,
            norm_op_kwargs={"affine": True, "eps": 1e-5},
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={"inplace": True},
            conv_bias=True,
        )
        self.stages = dec.stages
        self.transpconvs = dec.transpconvs
        stage_feats = [sl.in_channels for sl in dec.seg_layers]
        self.heads = nn.ModuleDict({
            name: nn.ModuleList([nn.Conv3d(c, 1, 1, 1, 0, bias=True) for c in stage_feats])
            for name in HEAD_NAMES
        })

    def decode_features(self, skips):
        lres = skips[-1]
        feats = []
        for s in range(len(self.stages)):
            x = self.transpconvs[s](lres)
            x = torch.cat((x, skips[-(s + 2)]), 1)
            x = self.stages[s](x)
            feats.append(x)
            lres = x
        return feats  # coarsest -> finest

    def forward(self, skips, struct_names):
        feats = self.decode_features(skips)
        out = {}
        for name in struct_names:
            bank = self.heads[name]
            seg = [bank[s](feats[s]) for s in range(len(feats))]
            out[name] = seg[::-1]   # finest first (nnU-Net convention)
        return out


class UniversalPretrainNet(nn.Module):
    """Shared D011-geometry encoder + factored FiLM bottleneck + shared decoder + per-struct heads.

    mode in {joint, t1_only}:
      - joint   : pretrain the shared encoder on D011(CT) + D012(TEE) jointly (universal).
      - t1_only : pretrain the SAME arch on D011(CT) alone (attribution control).
    forward(x, task, mod_id=None) -> dict {struct -> deep-supervision logit list}.
    """

    def __init__(self, mode="joint", input_channels=1, plans_path=D011_PLANS):
        super().__init__()
        assert mode in ("joint", "t1_only")
        self.mode = mode
        self.arch = load_d011_arch(plans_path)
        self.encoder = build_encoder(self.arch, input_channels)        # SHARED, D011-exact
        self.film = FiLMBottleneck(dim=BOTTLENECK_CH)                   # SHARED
        self.decoder = SharedDecoderMultiHead(self.encoder, self.arch["n_conv_per_stage_decoder"])

    def _heads_for(self, task):
        if task == "t1":
            return [("whole", STRUCT_WHOLE)]
        return [("ant", STRUCT_ANT), ("post", STRUCT_POST), ("whole", STRUCT_WHOLE)]

    def forward(self, x, task, mod_id=None):
        assert task in ("t1", "t2")
        if mod_id is None:
            mod_id = MOD_CT if task == "t1" else MOD_TEE
        skips = self.encoder(x)
        deep = skips[-1]
        out = {}
        for name, sid in self._heads_for(task):
            mod_deep = self.film(deep, sid, mod_id)
            mod_skips = skips[:-1] + [mod_deep]
            seg = self.decoder(mod_skips, [name])[name]
            out[name] = seg
        return out


def build_model(mode, input_channels=1, plans_path=D011_PLANS):
    return UniversalPretrainNet(mode=mode, input_channels=input_channels, plans_path=plans_path)


if __name__ == "__main__":
    import sys
    m = build_model("joint")
    print("encoder arch:", m.arch)
    print("encoder state_dict keys:", len(m.encoder.state_dict()))
    x = torch.randn(1, 1, 112, 128, 160)   # D011 patch geometry
    o1 = m(x, "t1"); o2 = m(x, "t2")
    print("T1 heads:", {k: [tuple(t.shape) for t in v] for k, v in o1.items()})
    print("T2 heads:", {k: [tuple(t.shape) for t in v] for k, v in o2.items()})
