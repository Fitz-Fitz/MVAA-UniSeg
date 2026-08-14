"""
MVAA-UniSeg (nnU-Net v2) network — faithful UniSeg prompt + partially-shared trunk.

Design decisions:
  1. Base trunk = nnU-Net v2 PlainConvUNet (matches the DA5 T1 expert, so the two are comparable).
  2. PARTIALLY shared (NOT fully shared):
       - encoder FIRST stage is PER-TASK (own conv stem per task_id), the rest of the
         encoder is SHARED. ← targets the diagnosed early-layer CT-HU vs TEE-speckle collision.
         (UniSeg dispatches its first conv by input ARITY 1/2/4; our T1/T2 are both 1-channel,
          so we dispatch by TASK_ID instead — same idea, keyed on task not arity.)
       - decoder TRUNK is SHARED; the LAST layer (seg head) is PER-TASK
         (T1 head -> 2ch {bg,valve}; T2 head -> 3ch {bg,ant,post}).
  3. UniSeg dynamic prompt at the bottleneck, designed EXACTLY as the UniSeg code/paper:
       intermedia_prompt = nn.Parameter(randn(1, n_task, *bottleneck_spatial))
       dynamic_prompt   = StackedFusionConvLayers( cat([feat, prompt.repeat(B)] ) )  # 3 ConvNormNonlin, (C+T)->(C+T)//4->..->T
       task_prompt      = index_select(dynamic_prompt, 1, task_id)
       feat'            = cat([feat, task_prompt])    # bottleneck +1 channel
     (Prompt_generic_UNet.py:228-234,318-324. Faithful: final fusion block keeps norm+nonlin;
      first decoder transpose-conv widened by +1 to accept the prompt channel.)

forward(x, task_id:int) -> deep-supervision list of that task's seg logits (finest first),
matching nnU-Net's DA5 trainer contract (the trainer passes task_id and routes the per-task head).

This module is arch-only (parameterized by the D011 PlainConv/nnUNetPlans 3d_fullres config so
it is loadable/comparable with DA5). The trainer (trainers.trainer_uniseg_plainconv) wires it to plans, the
combined CT+TEE dataset (per-modality norm, unified voxel patch), and partial-label routing.
"""
import copy
import torch
import torch.nn as nn

from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder

# ---- D011 nnUNetPlans 3d_fullres PlainConv config (the DA5/T1 trunk) ----------------------
# EXACT values read from the D011 nnUNetPlans.json (VERIFY: the last stride is
# [1,2,2] NOT [2,2,2]; a [2,2,2] default makes the real-patch [112,128,160] decoder crash with
# "Expected size 8 but got size 7"). The trainer passes the plan's arch_kwargs at build time;
# these are the fallback defaults so the standalone smoke also uses the correct geometry.
FEATURES_PER_STAGE = [32, 64, 128, 256, 320, 320]
N_STAGES = 6
KERNEL_SIZES = [[3, 3, 3]] * N_STAGES
STRIDES = [[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [1, 2, 2]]
N_CONV_PER_STAGE = [2, 2, 2, 2, 2, 2]
N_CONV_PER_STAGE_DECODER = [2, 2, 2, 2, 2]
BOTTLENECK_CH = FEATURES_PER_STAGE[-1]            # 320
D011_PATCH = (112, 128, 160)                       # D011 3d_fullres patch (for the prompt grid)

# task ids + per-task output channels (partial-label heads)
TASK_T1, TASK_T2 = 0, 1
N_TASK = 2
TASK_OUT_CH = {TASK_T1: 2, TASK_T2: 3}             # T1 {bg,valve}; T2 {bg,ant,post}


def _build_encoder(input_channels=1, arch=None):
    a = arch or {}
    return PlainConvEncoder(
        input_channels=input_channels, n_stages=a.get("n_stages", N_STAGES),
        features_per_stage=a.get("features_per_stage", FEATURES_PER_STAGE), conv_op=nn.Conv3d,
        kernel_sizes=a.get("kernel_sizes", KERNEL_SIZES), strides=a.get("strides", STRIDES),
        n_conv_per_stage=a.get("n_conv_per_stage", N_CONV_PER_STAGE), conv_bias=True,
        norm_op=nn.InstanceNorm3d, norm_op_kwargs={"affine": True, "eps": 1e-5}, dropout_op=None,
        nonlin=nn.LeakyReLU, nonlin_kwargs={"inplace": True}, return_skips=True)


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


class MVAAUniSegNet(nn.Module):
    """PlainConv trunk, per-task encoder stem + per-task seg head, UniSeg prompt bottleneck."""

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

        enc = _build_encoder(input_channels, arch)           # arch from D011 plan (trainer) or defaults
        # --- per-task encoder STEM = first K stages (own copy per task), shared encoder REST = K..N.
        # K=1 = original (only stage-0 per task). K>1 gives each modality private EARLY/MID encoder
        # capacity to defuse the diagnosed CT-HU vs TEE-speckle collision, sharing only the deepest
        # (high-level valve-anatomy) stages + decoder + prompt. (lever L3)
        K = max(1, int(n_per_task_stages))
        self.n_per_task_stages = K
        if K == 1:
            # FLAT stem (stem[t] = one block): IDENTICAL state-dict keys to the original net
            # (`stem.<t>.convs.*`) so already-trained K=1 checkpoints (baseline/500ep/T1favor) load.
            self.stem = nn.ModuleList([copy.deepcopy(enc.stages[0]) for _ in range(n_task)])
        else:
            # NESTED stem (stem[t] = ModuleList of K stages, keys `stem.<t>.<s>.convs.*`):
            # the L3 PT-K variant — its own new checkpoints, no backward-compat needed.
            self.stem = nn.ModuleList([nn.ModuleList([copy.deepcopy(enc.stages[s]) for s in range(K)])
                                       for _ in range(n_task)])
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
        if self.n_per_task_stages == 1:
            x = self.stem[task_id](x)                # flat stem (backward-compat with old ckpts)
            skips.append(x)
        else:
            for s in range(self.n_per_task_stages):
                x = self.stem[task_id][s](x)         # per-task early/mid stage
                skips.append(x)
        for st in self.enc_rest:
            x = st(x)                                # shared deep stage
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
    return MVAAUniSegNet(n_task=n_task, task_out_ch=task_out_ch, deep_supervision=deep_supervision,
                         patch=patch, arch=arch, n_per_task_stages=n_per_task_stages)


if __name__ == "__main__":
    m = build_net(); m.train()
    x = torch.randn(1, 1, 112, 128, 160)
    for t, name in [(0, "T1"), (1, "T2")]:
        o = m(x, t)
        print(name, "ds-list", [tuple(v.shape) for v in o])
