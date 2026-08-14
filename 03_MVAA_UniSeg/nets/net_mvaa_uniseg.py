"""
MVAA-UniSeg "Query" net — a redesign of the joint T1+T2 UniSeg ResEnc-M net
(nets.net_uniseg.MVAAUniSegResEncNet) that replaces the two hand-wired task-specialization
points (per-modality input STEMS + the discriminative UniSeg bottleneck PROMPT P[m]) with TWO learned
per-task QUERY vectors q in R^{2 x D} that drive BOTH ends of the net:

  (1) INPUT — ONE shared stem+stage0 whose FIRST conv is a CondConv: R learnable basis kernels are mixed
      by softmax(Linear(D->R)(q_m)) into a per-task effective kernel W_eff (single-task batch => one
      W_eff / batch, a plain F.conv3d). Replaces v3's TWO deep-copied per-modality stems with ONE shared
      stem that specialises per task through the query, at a FEW-K param cost (basis + mixer), NOT a naive
      ~114k weight generator.

  (2) BOTTLENECK — a small cross-attention: q_m is the QUERY, the flattened bottleneck voxels
      (N = d*h*w tokens of width C_b) are the keys/values; the attended context vector is projected to
      C_p channels and BROADCAST over the bottleneck grid, then concatenated to f_bot. Replaces v3's
      discriminative UniSeg prompt (the intermedia_prompt bank + fusion conv + task index-select).

Because BOTH task-conditioning points read the SAME q_m, the two per-task query vectors are the ONLY
task-identity carriers in the net; everything else (shared stem rest, shared deep encoder, decoder,
per-task seg heads) is IDENTICAL to v3.

DECODER CONTRACT (why C_p defaults to 1): the base net builds its decoder with transpconvs[0] widened by
EXACTLY +1 (v3's UniSeg prompt appends a SINGLE task_prompt channel -> bottleneck width C_b+1). To keep
the decoder BYTE-IDENTICAL to v3 (a clean A/B where the ONLY differences are the stem + prompt mechanisms),
the cross-attn prompt must also append exactly C_p=1 channel. (The task brief's "C_p~7" is the bottleneck
spatial extent gz=7, NOT the prompt width; the real v3 prompt width is 1.) For flexibility C_p is a build
arg: if C_p!=1 the decoder's first transpconv is rebuilt to accept C_b+C_p (that WOULD change the decoder);
the default C_p=1 leaves it untouched.

forward(x, task_id) -> deep-supervision list of that task's seg logits (finest first), exactly like v3.
Subclasses MVAAUniSegResEncNet; overrides __init__ (swap stems+prompt), _encode (CondConv shared stem),
forward (cross-attn prompt). _decode + per-task seg heads are inherited VERBATIM.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from nets.net_uniseg import (
    MVAAUniSegResEncNet, TASK_OUT_CH, TASK_T1, TASK_T2, N_TASK, D011_PATCH,
)

QUERY_DIM = 64        # D  — per-task query width
CONDCONV_R = 4        # R  — number of CondConv basis kernels
XATTN_DIM = 128       # cross-attn embed dim (a SMALL MHA)
XATTN_HEADS = 4       # cross-attn heads
PROMPT_CH = 1         # C_p — appended prompt channels (=1 keeps the v3 decoder byte-identical)


class BottleneckCrossAttn(nn.Module):
    """Task-query cross-attention prompt. query = q_m (this batch's single task); keys/values = the
    flattened bottleneck voxels; the attended context is projected to C_p channels and BROADCAST over the
    bottleneck grid, then concatenated to f_bot -> [B, C_b + C_p, *grid]. Replaces the discriminative
    UniSeg prompt P[m]."""

    def __init__(self, c_b, d_query, c_p=PROMPT_CH, embed_dim=XATTN_DIM, n_heads=XATTN_HEADS):
        super().__init__()
        self.c_b, self.c_p, self.embed_dim = int(c_b), int(c_p), int(embed_dim)
        self.q_proj = nn.Linear(d_query, embed_dim)        # q_m [D]        -> query [embed_dim]
        self.kv_proj = nn.Linear(c_b, embed_dim)           # tokens [C_b]   -> [embed_dim]
        self.attn = nn.MultiheadAttention(embed_dim, n_heads, batch_first=True)
        self.ctx_norm = nn.LayerNorm(embed_dim)
        self.out_proj = nn.Linear(embed_dim, self.c_p)     # attended context -> C_p prompt channels

    def forward(self, f_bot, q_row):
        # f_bot [B, C_b, gz, gy, gx];  q_row [D]  (this batch's single task)
        B, C, gz, gy, gx = f_bot.shape
        tokens = f_bot.flatten(2).transpose(1, 2)          # [B, N, C_b], N = gz*gy*gx
        kv = self.kv_proj(tokens)                          # [B, N, embed_dim]
        q = self.q_proj(q_row).unsqueeze(0).expand(B, -1).unsqueeze(1)   # [B, 1, embed_dim]
        ctx, _ = self.attn(q, kv, kv, need_weights=False)  # [B, 1, embed_dim]
        p = self.out_proj(self.ctx_norm(ctx.squeeze(1)))   # [B, C_p]
        prompt = p.view(B, self.c_p, 1, 1, 1).expand(B, self.c_p, gz, gy, gx)  # broadcast over grid
        return torch.cat([f_bot, prompt], dim=1)           # [B, C_b + C_p, gz, gy, gx]


class MVAAUniSegQueryNet(MVAAUniSegResEncNet):
    """v3 ResEnc-M UniSeg net with the two per-task stems + discriminative prompt REPLACED by two learned
    queries driving a shared CondConv stem (input) and a cross-attn bottleneck prompt (bottleneck)."""

    def __init__(self, *args, query_dim=QUERY_DIM, condconv_r=CONDCONV_R, prompt_ch=PROMPT_CH,
                 xattn_dim=XATTN_DIM, xattn_heads=XATTN_HEADS, **kwargs):
        # super().__init__ builds the v3 net (per-task stems, UniSeg prompt, decoder widened +1, heads) and
        # sizes the bottleneck grid via a dummy self._encode pass. Our overridden _encode is guarded by
        # getattr(self,"use_condconv",...) which is NOT set yet -> it falls back to the base per-task stem
        # path, so the bottleneck grid is sized EXACTLY as v3.
        super().__init__(*args, **kwargs)
        D = int(query_dim); R = int(condconv_r)
        self.query_dim, self.condconv_r, self.prompt_ch = D, R, int(prompt_ch)

        # ---- bottleneck geometry read from the BUILT base prompt (never hardcoded) ----
        C_b = int(self.prompt.dim)                                     # 320
        self._bneck_ch = C_b
        self._bneck_grid = tuple(int(s) for s in self.prompt.intermedia_prompt.shape[2:])  # (7,4,5)

        # ---- (1) two per-task queries: the ONLY task-identity carriers in the net ----
        self.q = nn.Parameter(torch.randn(self.n_task, D) * 0.02)      # [2, D]

        # ---- (2) ONE shared stem+stage0: reuse stem[0]'s Sequential, drop the 2nd per-task copy ----
        self.shared_stem = self.stem[TASK_T1]                          # Sequential(StackedConvBlocks, stage0)
        del self.stem                                                  # remove the per-task stem ModuleList

        # ---- CondConv on the shared stem's FIRST conv (1->32, k3): a learnable basis MIXTURE ----
        cdnr0 = self.shared_stem[0].convs[0]                           # first ConvDropoutNormReLU
        conv0 = cdnr0.conv
        assert isinstance(conv0, nn.Conv3d), f"stem first module not Conv3d: {type(conv0)}"
        self._stem_out = int(conv0.out_channels)                      # 32
        self._stem_in = int(conv0.in_channels)                        # 1
        self._stem_k = tuple(int(x) for x in conv0.kernel_size)       # (3,3,3)
        self._stem_stride = tuple(int(x) for x in conv0.stride)       # (1,1,1)
        self._stem_pad = tuple(int(x) for x in conv0.padding)         # (1,1,1)
        self._stem_dil = tuple(int(x) for x in conv0.dilation)        # (1,1,1)
        self._stem_has_bias = conv0.bias is not None                  # True
        # R learnable basis kernels (+ biases); init each from a fresh Conv3d so the init mixture is a
        # healthy random conv (good from-scratch variance), not degenerate.
        basis = torch.stack([nn.Conv3d(self._stem_in, self._stem_out, self._stem_k).weight.detach()
                             for _ in range(R)], dim=0)                # [R, 32, 1, 3,3,3]
        self.cc_basis = nn.Parameter(basis.clone())
        self.cc_bias = nn.Parameter(torch.zeros(R, self._stem_out)) if self._stem_has_bias else None
        self.cc_mix = nn.Linear(D, R)                                 # q_m -> R mixing logits
        # REMOVE the original conv0 params (W_eff fully REPLACES them) while keeping norm/act: cdnr0.forward
        # = all_modules(x) = [conv, norm, act]; set conv AND all_modules[0] (the SAME object) to Identity so
        # cdnr0(h0) = Identity -> norm -> act applied to our externally-computed h0.
        cdnr0.conv = nn.Identity()
        cdnr0.all_modules[0] = nn.Identity()

        # ---- (3) cross-attn prompt REPLACES the discriminative UniSeg prompt P[m] ----
        self.xattn = BottleneckCrossAttn(C_b, D, c_p=self.prompt_ch, embed_dim=int(xattn_dim),
                                         n_heads=int(xattn_heads))
        del self.prompt                                               # remove the UniSeg prompt module

        # ---- decoder: default C_p=1 keeps transpconvs[0] BYTE-IDENTICAL to v3; widen only if C_p!=1 ----
        cur_in = int(self.dec_transpconvs[0].in_channels)             # C_b + 1 (base widened by +1)
        target_in = (cur_in - 1) + self.prompt_ch                     # C_b + C_p
        if target_in != cur_in:
            t0 = self.dec_transpconvs[0]
            self.dec_transpconvs[0] = nn.ConvTranspose3d(
                target_in, t0.out_channels, kernel_size=t0.kernel_size, stride=t0.stride,
                padding=t0.padding, output_padding=t0.output_padding, dilation=t0.dilation,
                groups=t0.groups, bias=(t0.bias is not None), padding_mode=t0.padding_mode)

        self.use_condconv = True

    # ---------- CondConv: per-task effective first-conv kernel/bias (ONE per single-task batch) ----------
    def _condconv_weight(self, task_id, device):
        q_m = self.q[int(task_id)]                                    # [D]
        mix = torch.softmax(self.cc_mix(q_m), dim=-1)                # [R], sums to 1
        W_eff = torch.einsum("r,roikjl->oikjl", mix, self.cc_basis)  # [32,1,3,3,3]
        b_eff = torch.einsum("r,ro->o", mix, self.cc_bias) if self.cc_bias is not None else None
        return W_eff, b_eff, mix

    # ---------- encode: CondConv shared stem; shared deep encoder identical to v3 ----------
    def _encode(self, x, task_id):
        # getattr guard: during base __init__'s dummy-sizing pass use_condconv/cc_basis do not exist yet ->
        # fall back to the base per-task stem path so the prompt grid is sized EXACTLY as v3.
        if not getattr(self, "use_condconv", False) or not hasattr(self, "cc_basis"):
            return super()._encode(x, task_id)
        W_eff, b_eff, _ = self._condconv_weight(task_id, x.device)
        h0 = F.conv3d(x, W_eff, b_eff, stride=self._stem_stride, padding=self._stem_pad,
                      dilation=self._stem_dil, groups=1)               # dynamic first conv
        x = self.shared_stem(h0)                                       # (Identity->norm->act) then stage0 -> skip0
        skips = [x]
        for st in self.enc_rest:
            x = st(x); skips.append(x)                                 # shared deep residual stages -> skips
        return skips

    # ---------- forward: cross-attn prompt at the bottleneck (replaces UniSeg prompt) ----------
    def forward(self, x, task_id=None):
        tid = self.infer_task_id if task_id is None else int(task_id)  # predictor passes none
        skips = self._encode(x, tid)
        skips[-1] = self.xattn(skips[-1], self.q[tid])                 # [B, C_b + C_p, *grid]
        return self._decode(skips, tid)


def build_query_net(n_task=N_TASK, task_out_ch=None, deep_supervision=True, patch=D011_PATCH, arch=None,
                    n_per_task_stages=1, query_dim=QUERY_DIM, condconv_r=CONDCONV_R, prompt_ch=PROMPT_CH,
                    xattn_dim=XATTN_DIM, xattn_heads=XATTN_HEADS):
    return MVAAUniSegQueryNet(
        n_task=n_task, task_out_ch=task_out_ch, deep_supervision=deep_supervision, patch=patch, arch=arch,
        n_per_task_stages=n_per_task_stages, query_dim=query_dim, condconv_r=condconv_r,
        prompt_ch=prompt_ch, xattn_dim=xattn_dim, xattn_heads=xattn_heads)


if __name__ == "__main__":
    m = build_query_net(); m.train()
    print("C_b", m._bneck_ch, "grid", m._bneck_grid, "D", m.query_dim, "R", m.condconv_r, "C_p", m.prompt_ch)
    x = torch.randn(1, 1, 112, 128, 160)
    for t, name in [(0, "T1"), (1, "T2")]:
        o = m(x, t)
        print(name, "ds-list", [tuple(v.shape) for v in o])
