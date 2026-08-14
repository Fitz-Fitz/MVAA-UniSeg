"""
MVAA-UniSeg (nnU-Net v2) network — ResEnc-M backbone.

Identical UniSeg design to nets.net_uniseg_plainconv.MVAAUniSegNet (per-task encoder stem K=1 + shared
deep encoder + UniSeg dynamic prompt @ bottleneck + per-task seg heads), but the PlainConvEncoder
trunk is swapped for the residual-encoder (ResidualEncoder, BasicBlockD blocks) fed with the
D011 nnUNetResEncUNetMPlans 3d_fullres arch_kwargs. The point: the ResEnc-M backbone (T2 expert
backbone) inside the joint net, to close the gap to the T2 expert while keeping T1.

KEY STRUCTURAL DIFFERENCE vs the PlainConv net (handled below, all verified by dummy forward):
  * ResidualEncoder has a SEPARATE `stem` (StackedConvBlocks, NO stride) executed BEFORE `stages`.
    PlainConv had no separate stem — its stage[0] WAS the full-res stem. So here the "per-task
    early processing" (UniSeg K=1) = the encoder STEM + stages[0] (both run at full resolution
    before the first downsample). enc.forward returns ONE skip per stage (stem output is consumed
    internally, NOT in the skip list) -> skip list length == n_stages == 6, identical to PlainConv,
    so the decoder's skip indexing (skips[-(s+2)]) transfers verbatim.
  * stages[0] is a StackedResidualBlocks with stride [1,1,1] (the downsample lives inside stages
    1..5). enc.output_channels / enc.strides / enc.kernel_sizes / enc.conv_op are all provided ->
    UNetDecoder reads them and builds the matching residual-encoder decoder.

forward(x, task_id:int) -> deep-supervision list of that task's seg logits (finest first),
matching the DA5 trainer contract. Arch-only; the trainer (nnUNetTrainerMVAAUniSeg_ResEncM_*)
wires it to the nnUNetResEncUNetMPlans arch_kwargs, the combined CT+TEE dataset, partial-label
routing. DO NOT hardcode channels — every shape is recomputed via the dummy pass.
"""
import copy
import torch
import torch.nn as nn

from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder
from dynamic_network_architectures.building_blocks.residual import BasicBlockD, BottleneckD
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder

# ---- D011 nnUNetResEncUNetMPlans 3d_fullres ResidualEncoder config (the T2-expert backbone) ----
# EXACT values read from the cluster nnUNetResEncUNetMPlans.json 3d_fullres.architecture.arch_kwargs:
#   features_per_stage [32,64,128,256,320,320], n_blocks_per_stage [1,3,4,6,6,6] (ResEnc-M depth),
#   last stride [1,2,2] (NOT [2,2,2]; a [2,2,2] default makes the [112,128,160] decoder crash),
#   n_conv_per_stage_decoder [1,1,1,1,1], BasicBlockD. The trainer passes the plan's arch_kwargs at
#   build time; these are the fallback defaults so the standalone smoke also uses correct geometry.
FEATURES_PER_STAGE = [32, 64, 128, 256, 320, 320]
N_STAGES = 6
KERNEL_SIZES = [[3, 3, 3]] * N_STAGES
STRIDES = [[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [1, 2, 2]]
N_BLOCKS_PER_STAGE = [1, 3, 4, 6, 6, 6]               # ResEnc-M residual depth per stage
N_CONV_PER_STAGE_DECODER = [1, 1, 1, 1, 1]            # ResEnc-M decoder (1 conv/stage)
BOTTLENECK_CH = FEATURES_PER_STAGE[-1]                # 320
D011_PATCH = (112, 128, 160)                           # D011 3d_fullres patch (for the prompt grid)

# task ids + per-task output channels (partial-label heads)
TASK_T1, TASK_T2 = 0, 1
N_TASK = 2
TASK_OUT_CH = {TASK_T1: 2, TASK_T2: 3}                 # T1 {bg,valve}; T2 {bg,ant,post}

_BLOCKS = {"BasicBlockD": BasicBlockD, "BottleneckD": BottleneckD}


def _build_encoder(input_channels=1, arch=None):
    a = arch or {}
    block = a.get("block", BasicBlockD)
    if isinstance(block, str):
        block = _BLOCKS.get(block.split(".")[-1], BasicBlockD)
    return ResidualEncoder(
        input_channels=input_channels, n_stages=a.get("n_stages", N_STAGES),
        features_per_stage=a.get("features_per_stage", FEATURES_PER_STAGE), conv_op=nn.Conv3d,
        kernel_sizes=a.get("kernel_sizes", KERNEL_SIZES), strides=a.get("strides", STRIDES),
        n_blocks_per_stage=a.get("n_blocks_per_stage", N_BLOCKS_PER_STAGE), conv_bias=True,
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={"affine": True, "eps": 1e-5}, dropout_op=None,
        nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True}, block=block,
        bottleneck_channels=a.get("bottleneck_channels", None),
        stem_channels=a.get("stem_channels", None), return_skips=True)


def _conv_norm_nonlin(ci, co):
    """One UniSeg StackedFusionConvLayers block = Conv3x3 -> InstanceNorm -> LeakyReLU."""
    return [nn.Conv3d(ci, co, 3, 1, 1, bias=True),
            nn.InstanceNorm3d(co, affine=True, eps=1e-5), nn.LeakyReLU(inplace=True)]


class UniSegPrompt(nn.Module):
    """Faithful UniSeg dynamic prompt (Prompt_generic_UNet.py). bottleneck [B,C,*g] -> [B,C+1,*g]."""

    def __init__(self, dim, bottleneck_spatial, n_task=N_TASK):
        super().__init__()
        self.dim, self.n_task = dim, n_task
        gz, gy, gx = bottleneck_spatial
        # learnable universal prompt bank: one spatial map per task, randn-init (UniSeg L228)
        self.intermedia_prompt = nn.Parameter(torch.randn(1, n_task, gz, gy, gx))
        # StackedFusionConvLayers: 3 ConvNormNonlin, (C+T) -> (C+T)//4 -> (C+T)//4 -> T  (UniSeg L229)
        hid = max((dim + n_task) // 4, n_task)
        self.fusion_layer = nn.Sequential(
            *_conv_norm_nonlin(dim + n_task, hid), *_conv_norm_nonlin(hid, hid), *_conv_norm_nonlin(hid, n_task))

    def forward(self, feat, task_id):
        B = feat.shape[0]
        now_prompt = self.intermedia_prompt.repeat(B, 1, 1, 1, 1)                 # [B,T,*g]
        dynamic_prompt = self.fusion_layer(torch.cat([feat, now_prompt], dim=1))  # [B,T,*g]
        idx = torch.as_tensor([task_id], device=feat.device, dtype=torch.long)
        task_prompt = torch.index_select(dynamic_prompt, 1, idx)                  # [B,1,*g]
        return torch.cat([feat, task_prompt], dim=1)                              # [B,C+1,*g]


class MVAAUniSegResEncNet(nn.Module):
    """ResEnc-M trunk, per-task encoder stem (= encoder STEM + stages[0], K=1) + per-task seg head,
    UniSeg prompt bottleneck. Shared = stages[1:] + decoder + prompt."""

    def __init__(self, n_task=N_TASK, task_out_ch=None, input_channels=1, patch=D011_PATCH,
                 deep_supervision=True, arch=None, n_per_task_stages=1):
        super().__init__()
        self.n_task = n_task
        self.task_out_ch = dict(task_out_ch or TASK_OUT_CH)
        self.do_ds = deep_supervision
        # at INFERENCE the nnU-Net predictor calls network(x) with no task_id; set this attribute
        # (0=T1 / 1=T2) before predicting that task's cases. Training always passes task_id explicitly.
        self.infer_task_id = TASK_T1
        a = arch or {}

        enc = _build_encoder(input_channels, arch)           # ResidualEncoder from D011 ResEnc-M plan
        # --- per-task encoder STEM = encoder STEM + first K residual stages (own copy per task);
        # shared encoder REST = stages[K:]. ResEnc's `stem` (StackedConvBlocks, no stride) runs at
        # full-res BEFORE stages, so the per-task early-processing block = stem + stages[0..K-1]
        # (all the full-res / shallow stages each task owns; shared = the deep stages + decoder +
        # prompt). K=1 = original UniSeg (stem + stage0 per task). (lever L3 if K>1.)
        K = max(1, int(n_per_task_stages))
        self.n_per_task_stages = K
        # per task: a Sequential( stem_copy, stages[0..K-1] copies ). The skip emitted by this block
        # is stages[K-1]'s output (the stem output is internal, never a skip) -> matches skips[K-1].
        def _make_stem(t):
            mods = [copy.deepcopy(enc.stem)] + [copy.deepcopy(enc.stages[s]) for s in range(K)]
            return nn.Sequential(*mods)
        self.stem = nn.ModuleList([_make_stem(t) for t in range(n_task)])
        self.enc_rest = enc.stages[K:]                       # shared (deepest stages)
        self._enc_ref = enc                                  # kept for decoder construction

        # --- UniSeg prompt at the bottleneck (compute grid + channels via a dummy pass) ---
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, *patch)
            skips = self._encode(dummy, TASK_T1)
            bneck = skips[-1]
        self.prompt = UniSegPrompt(bneck.shape[1], tuple(bneck.shape[2:]), n_task)   # dim from actual bottleneck

        # --- shared decoder body; widen first transpconv by +1 (prompt channel); per-task heads ---
        dec = UNetDecoder(encoder=enc, num_classes=1,
                          n_conv_per_stage=a.get("n_conv_per_stage_decoder", N_CONV_PER_STAGE_DECODER),
                          deep_supervision=True, norm_op=nn.InstanceNorm3d,
                          norm_op_kwargs={"affine": True, "eps": 1e-5}, nonlin=nn.LeakyReLU,
                          nonlin_kwargs={"inplace": True}, conv_bias=True)
        t0 = dec.transpconvs[0]
        dec.transpconvs[0] = nn.ConvTranspose3d(
            t0.in_channels + 1, t0.out_channels, kernel_size=t0.kernel_size, stride=t0.stride,
            padding=t0.padding, output_padding=t0.output_padding, dilation=t0.dilation,
            groups=t0.groups, bias=(t0.bias is not None), padding_mode=t0.padding_mode)
        self.dec_stages = dec.stages
        self.dec_transpconvs = dec.transpconvs
        stage_feats = [sl.in_channels for sl in dec.seg_layers]      # input ch per deep-sup stage
        # PER-TASK seg head bank (the per-task LAST decoder layer): one 1x1x1 conv per stage per task
        self.seg_heads = nn.ModuleDict({
            str(t): nn.ModuleList([nn.Conv3d(c, self.task_out_ch[t], 1, 1, 0, bias=True) for c in stage_feats])
            for t in range(n_task)})

    def _encode(self, x, task_id):
        skips = []
        # per-task stem = Sequential(stem, stages[0..K-1]); the FULL block emits one skip per
        # contained residual stage. We run the contained modules so each residual stage's output is
        # captured as a skip (stem output is NOT a skip), matching ResidualEncoder.forward semantics.
        seq = self.stem[task_id]
        x = seq[0](x)                                # encoder STEM (no stride, not a skip)
        for s in range(self.n_per_task_stages):
            x = seq[s + 1](x)                        # per-task residual stage -> skip
            skips.append(x)
        for st in self.enc_rest:
            x = st(x)                                # shared deep residual stage -> skip
            skips.append(x)
        return skips

    def _decode(self, skips, task_id):
        lres = skips[-1]
        feats = []
        for s in range(len(self.dec_stages)):
            x = self.dec_transpconvs[s](lres)
            x = torch.cat((x, skips[-(s + 2)]), 1)
            x = self.dec_stages[s](x)
            feats.append(x)
            lres = x
        bank = self.seg_heads[str(task_id)]
        seg = [bank[s](feats[s]) for s in range(len(feats))]
        seg = seg[::-1]                                  # finest first (nnU-Net convention)
        # deep-sup list in BOTH train & val (nnU-Net keeps DS on for val, does output[0] itself);
        # single finest tensor only when DS disabled (inference). The trainer toggles self.do_ds
        # via set_deep_supervision_enabled (mirrors nnU-Net's mod.decoder.deep_supervision).
        return seg if self.do_ds else seg[0]

    def forward(self, x, task_id=None):
        tid = self.infer_task_id if task_id is None else int(task_id)   # predictor passes none
        skips = self._encode(x, tid)
        skips[-1] = self.prompt(skips[-1], tid)            # UniSeg prompt: bottleneck +1
        return self._decode(skips, tid)


def build_net(n_task=N_TASK, task_out_ch=None, deep_supervision=True, patch=D011_PATCH, arch=None,
              n_per_task_stages=1):
    return MVAAUniSegResEncNet(n_task=n_task, task_out_ch=task_out_ch, deep_supervision=deep_supervision,
                               patch=patch, arch=arch, n_per_task_stages=n_per_task_stages)


if __name__ == "__main__":
    m = build_net(); m.train()
    x = torch.randn(1, 1, 112, 128, 160)
    for t, name in [(0, "T1"), (1, "T2")]:
        o = m(x, t)
        print(name, "ds-list", [tuple(v.shape) for v in o])
