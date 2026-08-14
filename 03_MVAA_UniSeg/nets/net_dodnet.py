"""
DoDNet-style task conditioning — the LAST-LAYER arm of the task-conditioning ablation.

Existing universal models differ mainly in WHERE the task signal is injected. This file is the
"at the last layer" arm (DoDNet, Zhang et al., CVPR 2021): a controller reads the task encoding
together with an image-level descriptor of the bottleneck and GENERATES the weights of a small
dynamic segmentation head. Everything upstream of that head — input stem, encoder, bottleneck,
decoder — is one shared, completely task-agnostic network.

The three arms, on an identical ResEnc-M trunk and an identical training recipe:

    net_dodnet.py       LAST LAYER  — controller-generated dynamic head          (this file)
    net_uniseg.py       BOTTLENECK  — learnable prompt bank + per-task input stems
    net_mvaa_uniseg.py  BOTH ENDS   — two learned per-task queries drive a CondConv stem and a
                                       cross-attention bottleneck prompt         (ours)

WHAT THIS ARM REMOVES relative to the base net (nets.net_uniseg.MVAAUniSegResEncNet), so that the
last layer really is the only task-conditioned point:

  (1) INPUT — the base keeps one deep-copied stem block PER TASK. Here there is ONE shared copy.
      The block itself (encoder stem + the first K residual stages) is structurally unchanged, so
      the trunk stays comparable across the three arms; only its per-task duplication is dropped.
  (2) BOTTLENECK — the UniSeg prompt module is removed. The bottleneck feature is passed to the
      decoder untouched, and the decoder's first transposed convolution is narrowed back from
      C_b + 1 to C_b (the base widens it by one channel to carry the prompt).
  (3) HEAD — the base has a static 1x1x1 convolution per task per deep-supervision stage. Here a
      task-agnostic pre-classification convolution narrows the stage to `head_hidden` channels and
      a controller then generates the weights of the 1x1x1 head applied on top of it.

DYNAMIC HEAD, following DoDNet. Each deep-supervision stage is first reduced to `head_hidden`
channels by a static, task-agnostic norm-act-1x1x1 block (DoDNet's `precls_conv`), which keeps the
generated parameter vector small and independent of the decoder width. The controller input is
[GAP(bottleneck) ; task one-hot], so the generated weights are per-SAMPLE, not merely per-task, and
the head is applied with a grouped convolution that folds the batch into the group dimension. The
head is 3 stacked 1x1x1 convolutions with ReLU between them. DoDNet conditions a single output
scale; the decoder here is deep-supervised, so there is one controller per scale.

PARTIAL LABELS. The two tasks have different class counts (T1 {bg, valve} = 2, T2 {bg, ant, post}
= 3). The generated last layer always produces `max(task_out_ch)` = 3 channels and the forward
slices the leading `task_out_ch[task_id]` of them, which is exactly equivalent to generating a
narrower layer for T1 and keeps a single code path. Channel 0 is background in both tasks.

forward(x, task_id) -> deep-supervision list of that task's seg logits (finest first), the same
contract as the other two arms. Subclasses MVAAUniSegResEncNet; `_decode`'s skip arithmetic and the
encoder are inherited unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from nets.net_uniseg import (
    MVAAUniSegResEncNet, TASK_OUT_CH, TASK_T1, TASK_T2, N_TASK, D011_PATCH,
)

HEAD_HIDDEN = 8       # width of the generated 1x1x1 head (DoDNet uses 8)


class MVAADoDNet(MVAAUniSegResEncNet):
    """Shared task-agnostic trunk + a controller-generated dynamic segmentation head."""

    def __init__(self, *args, head_hidden=HEAD_HIDDEN, **kwargs):
        # The base builds the full UniSeg net (per-task stems, prompt, +1-widened decoder, per-task
        # heads) and sizes the bottleneck grid with a dummy _encode pass. Our _encode override is
        # guarded on `use_dynamic_head`, which is not set yet, so that dummy pass takes the base
        # path and the geometry is sized EXACTLY as in the other two arms.
        super().__init__(*args, **kwargs)

        # ---- geometry read from the BUILT base, never hardcoded ----
        C_b = int(self.prompt.dim)                                     # bottleneck channels
        base_bank = self.seg_heads[str(TASK_T1)]
        stage_feats = [int(h.in_channels) for h in base_bank]          # decoder width per DS stage
        self._bneck_ch = C_b
        self._stage_feats = stage_feats
        self.head_hidden = int(head_hidden)
        self.n_out = max(int(c) for c in self.task_out_ch.values())    # 3

        # ---- (1) INPUT: one SHARED stem block; drop the per-task duplication ----
        self.shared_stem = self.stem[TASK_T1]
        del self.stem

        # ---- (2) BOTTLENECK: no prompt, and narrow the decoder's first transpconv back to C_b ----
        del self.prompt
        t0 = self.dec_transpconvs[0]
        if int(t0.in_channels) != C_b:
            self.dec_transpconvs[0] = nn.ConvTranspose3d(
                C_b, t0.out_channels, kernel_size=t0.kernel_size, stride=t0.stride,
                padding=t0.padding, output_padding=t0.output_padding, dilation=t0.dilation,
                groups=t0.groups, bias=(t0.bias is not None), padding_mode=t0.padding_mode)

        # ---- (3) HEAD: static per-stage reduction to H channels + a controller-generated head ----
        del self.seg_heads
        H = self.head_hidden
        self.precls = nn.ModuleList([                                  # task-AGNOSTIC, like DoDNet
            nn.Sequential(nn.InstanceNorm3d(c, affine=True, eps=1e-5), nn.LeakyReLU(inplace=True),
                          nn.Conv3d(c, H, 1, 1, 0, bias=True))
            for c in stage_feats])
        self.controllers = nn.ModuleList(
            [nn.Linear(C_b + self.n_task, self._n_head_params()) for _ in stage_feats])

        self.use_dynamic_head = True

    # ---------- parameter budget of one generated head (independent of the decoder width) ----------
    def _n_head_params(self):
        H, O = self.head_hidden, self.n_out
        return (H * H + H) + (H * H + H) + (O * H + O)

    # ---------- encode: ONE shared stem for both tasks (no task branching anywhere) ----------
    def _encode(self, x, task_id):
        # During the base __init__'s dummy-sizing pass neither flag nor shared_stem exists yet ->
        # fall back to the base per-task stem path so the bottleneck grid matches the other arms.
        if not getattr(self, "use_dynamic_head", False):
            return super()._encode(x, task_id)
        seq = self.shared_stem
        x = seq[0](x)                                # encoder stem (no stride, not a skip)
        skips = []
        for s in range(self.n_per_task_stages):
            x = seq[s + 1](x)                        # full-res residual stage -> skip
            skips.append(x)
        for st in self.enc_rest:
            x = st(x)                                # shared deep residual stage -> skip
            skips.append(x)
        return skips

    # ---------- controller input: image descriptor + task encoding ----------
    def _controller_input(self, f_bot, task_id):
        gap = F.adaptive_avg_pool3d(f_bot, 1).flatten(1)               # [B, C_b]
        onehot = torch.zeros(gap.shape[0], self.n_task, device=gap.device, dtype=gap.dtype)
        onehot[:, int(task_id)] = 1.0
        return torch.cat([gap, onehot], dim=1)                         # [B, C_b + n_task]

    # ---------- apply one generated head via a batch-as-groups convolution ----------
    def _dynamic_head(self, feat, params, task_id):
        """feat is already narrowed to H channels by the stage's precls block."""
        B, sp = feat.shape[0], feat.shape[2:]
        H, O = self.head_hidden, self.n_out
        i = 0

        def take(n, shape):
            nonlocal i
            v = params[:, i:i + n].reshape(*shape)
            i += n
            return v

        w1 = take(H * H, (B * H, H, 1, 1, 1)); b1 = take(H, (B * H,))
        w2 = take(H * H, (B * H, H, 1, 1, 1)); b2 = take(H, (B * H,))
        w3 = take(O * H, (B * O, H, 1, 1, 1)); b3 = take(O, (B * O,))

        x = feat.reshape(1, B * H, *sp)                                # fold batch into channels
        x = F.relu(F.conv3d(x, w1, b1, groups=B))
        x = F.relu(F.conv3d(x, w2, b2, groups=B))
        x = F.conv3d(x, w3, b3, groups=B)
        x = x.reshape(B, O, *sp)
        return x[:, :int(self.task_out_ch[int(task_id)])]               # partial-label slice

    # ---------- decode: identical to the base, except the heads are generated ----------
    def _decode_dynamic(self, skips, task_id, ctrl_in):
        lres = skips[-1]
        feats = []
        for s in range(len(self.dec_stages)):
            x = self.dec_transpconvs[s](lres)
            x = torch.cat((x, skips[-(s + 2)]), 1)
            x = self.dec_stages[s](x)
            feats.append(x)
            lres = x
        seg = [self._dynamic_head(self.precls[s](feats[s]), self.controllers[s](ctrl_in), task_id)
               for s in range(len(feats))]
        seg = seg[::-1]                                                # finest first
        return seg if self.do_ds else seg[0]

    def forward(self, x, task_id=None):
        tid = self.infer_task_id if task_id is None else int(task_id)   # predictor passes none
        skips = self._encode(x, tid)
        ctrl_in = self._controller_input(skips[-1], tid)                # task signal enters HERE only
        return self._decode_dynamic(skips, tid, ctrl_in)


def build_dodnet(n_task=N_TASK, task_out_ch=None, deep_supervision=True, patch=D011_PATCH, arch=None,
                 n_per_task_stages=1, head_hidden=HEAD_HIDDEN):
    return MVAADoDNet(n_task=n_task, task_out_ch=task_out_ch, deep_supervision=deep_supervision,
                      patch=patch, arch=arch, n_per_task_stages=n_per_task_stages,
                      head_hidden=head_hidden)


if __name__ == "__main__":
    m = build_dodnet(); m.train()
    print("C_b", m._bneck_ch, "stage widths", m._stage_feats, "H", m.head_hidden, "O", m.n_out)
    x = torch.randn(2, 1, 112, 128, 160)
    for t, name in [(TASK_T1, "T1"), (TASK_T2, "T2")]:
        o = m(x, t)
        print(name, "ds-list", [tuple(v.shape) for v in o])
