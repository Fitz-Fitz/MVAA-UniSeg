"""
FiLM-MV-lite shared-representation probe for MVAA T1 (CT) + T2 (TEE).

PAPER-SIDE ABLATION (NOT a competition submission). Question: does FACTORED
bottleneck conditioning (task-embedding x modality-embedding -> FiLM gamma/beta on
the bottleneck feature grid) RECOVER PARITY vs the naive full-share probe's measured
negative transfer (T1 delta -0.0043 / T2 delta -0.0014)?

Architecture (vs the naive `mt_model.py`):
  - SHARED task-AGNOSTIC encoder (build_encoder, UNCHANGED from the naive probe).
  - Replace BottleneckTransformer with `FiLMBottleneck`: factored
        TaskEmb = Embedding(3,64)   {0:whole, 1:ant, 2:post}
        ModEmb  = Embedding(2,64)   {0:CT (modality id 0), 1:TEE}
        z = concat(task_emb, mod_emb) -> GELU(Linear 128->256)
          -> gamma = Linear(256->320), beta = Linear(256->320)   (both ZERO-init)
        fuse: F' = F * (1 + g * tanh(gamma)) + g * beta,  g = Parameter(1e-2)
        ONE near-identity gate `g` only (do NOT also zero the gamma/beta *and* g; per
        the zero-init-identity gotcha a single zero-init gate keeps the FiLM affine
        trainable while starting near identity -- here gamma/beta layers are zero-init
        so tanh(gamma)=0,beta=0 at init, and g multiplies a LIVE path so the FiLM MLP
        + embeddings receive gradient from step 0).
        The bottleneck is conditioned PER STRUCTURE: for each requested head id in
        {whole,ant,post} we re-run the FiLM modulation with that task id + the batch's
        modality id, giving a per-structure operating point on the SAME shared grid.
  - SHARED decoder body (ONE UNetDecoder) + single-binary-per-structure heads
    (DoDNet/MultiTalent style): 3 tiny 1x1x1 sigmoid heads {whole,ant,post}, each a
    per-deep-supervision-stage 1x1x1 conv on the shared decoder features.

Partial-label supervision (handled in the train loop, not here):
  - CT batch (modality 0) supervises ONLY `whole`.
  - TEE batch (modality 1) supervises `ant` + `post` (and `whole` only via the
    intra-TEE union-consistency aux loss).
Inference: T1 = sigmoid(whole) > 0.5 ; T2 = argmax{bg, sigmoid(ant), sigmoid(post)}.

--mode {joint,t1_only,t2_only}: same FiLM arch in all three; controls which task
streams are exercised (absorbs implementation diffs so the joint-vs-single delta is
clean). t1_only exercises only the CT/whole stream; t2_only only the TEE/ant+post
stream; joint exercises both each step.
"""
import torch
import torch.nn as nn

from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder

# ---------------------------------------------------------------------------
# Common encoder geometry (SHARED) -- IDENTICAL to the naive probe so the FiLM-vs-naive
# comparison and the joint-vs-single delta both stay clean.
# ---------------------------------------------------------------------------
FEATURES_PER_STAGE = [32, 64, 128, 256, 320, 320]
N_STAGES = 6
KERNEL_SIZES = [[3, 3, 3]] * N_STAGES
STRIDES = [
    [1, 1, 1],
    [2, 2, 2],
    [2, 2, 2],
    [2, 2, 2],
    [2, 2, 2],
    [2, 2, 2],
]
N_CONV_PER_STAGE = [2, 2, 2, 2, 2, 2]
N_CONV_PER_STAGE_DECODER = [2, 2, 2, 2, 2]
BOTTLENECK_CH = FEATURES_PER_STAGE[-1]  # 320

# structure ids (task embedding) and modality ids (modality embedding)
STRUCT_WHOLE, STRUCT_ANT, STRUCT_POST = 0, 1, 2
MOD_CT, MOD_TEE = 0, 1
HEAD_NAMES = ("whole", "ant", "post")


def build_encoder(input_channels=1):
    """SHARED 3D PlainConv encoder (task-AGNOSTIC; UNCHANGED from the naive probe)."""
    return PlainConvEncoder(
        input_channels=input_channels,
        n_stages=N_STAGES,
        features_per_stage=FEATURES_PER_STAGE,
        conv_op=nn.Conv3d,
        kernel_sizes=KERNEL_SIZES,
        strides=STRIDES,
        n_conv_per_stage=N_CONV_PER_STAGE,
        conv_bias=True,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"affine": True, "eps": 1e-5},
        dropout_op=None,
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        return_skips=True,
    )


class FiLMBottleneck(nn.Module):
    """
    Factored task x modality FiLM on the deepest encoder feature grid.

      TaskEmb(3,64) {whole,ant,post} ; ModEmb(2,64) {CT,TEE}
      z = [task_emb ; mod_emb]  (128)
      h = GELU(Linear(128->256))
      gamma = Linear(256->C)  (ZERO-init) ;  beta = Linear(256->C)  (ZERO-init)
      F' = F * (1 + g * tanh(gamma)) + g * beta ,  g = Parameter(g_init)   (ONE gate)

    At init: gamma/beta layers zero -> tanh(gamma)=0, beta=0 -> F' = F (identity), but
    g multiplies a LIVE branch so the FiLM MLP + both embeddings get gradient from step
    0 (the single near-identity gate avoids the double-zero-init freeze).

    forward(F, task_id, mod_id) modulates F for ONE structure under ONE modality. The
    parent model calls this once per requested head so each structure gets its own
    FiLM operating point on the SAME shared grid.
    """

    G_INIT = 1e-2

    def __init__(self, dim=BOTTLENECK_CH, emb_dim=64, hidden=256, n_struct=3, n_mod=2):
        super().__init__()
        self.dim = dim
        self.task_emb = nn.Embedding(n_struct, emb_dim)   # {0:whole,1:ant,2:post}
        self.mod_emb = nn.Embedding(n_mod, emb_dim)        # {0:CT,1:TEE}
        nn.init.normal_(self.task_emb.weight, std=0.02)
        nn.init.normal_(self.mod_emb.weight, std=0.02)
        self.fc = nn.Linear(2 * emb_dim, hidden)
        self.act = nn.GELU()
        self.gamma = nn.Linear(hidden, dim)
        self.beta = nn.Linear(hidden, dim)
        # ONE zero-init gate ONLY (the gotcha): the near-identity start comes from the
        # gate g=1e-2 alone -- do NOT also zero the gamma/beta *weights*, or the affine
        # collapses to an exact constant and the gradient to fc/embeddings/g is killed
        # (double-zero-init freeze: tanh(gamma)=0 => d(out)/d(g)=0, d(out)/d(h)=0).
        # We zero only the gamma/beta BIASES so the modulation OFFSET starts at 0, but
        # leave the WEIGHTS small-random so the FiLM MLP, embeddings, AND g all receive
        # gradient from step 0 while g keeps the block near-identity.
        nn.init.normal_(self.gamma.weight, std=1e-2); nn.init.zeros_(self.gamma.bias)
        nn.init.normal_(self.beta.weight, std=1e-2); nn.init.zeros_(self.beta.bias)
        self.g = nn.Parameter(torch.tensor(float(self.G_INIT)))

    def film_params(self, task_id, mod_id, device):
        """Return (gamma[C], beta[C]) for a single (structure, modality) operating point."""
        t = torch.as_tensor([task_id], device=device, dtype=torch.long)
        m = torch.as_tensor([mod_id], device=device, dtype=torch.long)
        z = torch.cat([self.task_emb(t), self.mod_emb(m)], dim=1)   # [1, 2*emb]
        h = self.act(self.fc(z))                                     # [1, hidden]
        return self.gamma(h)[0], self.beta(h)[0]                     # [C], [C]

    def forward(self, F, task_id, mod_id):
        gamma, beta = self.film_params(task_id, mod_id, F.device)
        gamma = gamma.view(1, self.dim, 1, 1, 1)
        beta = beta.view(1, self.dim, 1, 1, 1)
        return F * (1.0 + self.g * torch.tanh(gamma)) + self.g * beta

    @torch.no_grad()
    def operating_points(self, device):
        """Diagnostic: (1+g*tanh(gamma), g*beta) vectors per (struct,mod) for divergence check."""
        out = {}
        for sname, sid in zip(HEAD_NAMES, (STRUCT_WHOLE, STRUCT_ANT, STRUCT_POST)):
            for mname, mid in (("CT", MOD_CT), ("TEE", MOD_TEE)):
                gamma, beta = self.film_params(sid, mid, device)
                scale = (1.0 + self.g * torch.tanh(gamma))
                shift = self.g * beta
                out[f"{sname}|{mname}"] = (scale, shift)
        return out


class SharedDecoderMultiHead(nn.Module):
    """
    ONE shared UNetDecoder body + 3 per-structure 1x1x1 head banks (whole/ant/post).

    We build a UNetDecoder with num_classes=1 (placeholder) to get the shared
    transpconv/stage body, then REPLACE its seg_layers with 3 independent head banks,
    each a per-deep-supervision-stage Conv3d(feat,1,1). forward returns a dict
    {struct -> deep-supervision list of 1-ch LOGITS (finest->coarsest)}.
    """

    def __init__(self, encoder):
        super().__init__()
        dec = UNetDecoder(
            encoder=encoder,
            num_classes=1,                # placeholder; real heads built below
            n_conv_per_stage=N_CONV_PER_STAGE_DECODER,
            deep_supervision=True,
            norm_op=nn.InstanceNorm3d,
            norm_op_kwargs={"affine": True, "eps": 1e-5},
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={"inplace": True},
            conv_bias=True,
        )
        self.stages = dec.stages
        self.transpconvs = dec.transpconvs
        # per-stage feature channels feeding each seg layer (= input_features_skip),
        # read off the placeholder seg_layers (Conv3d in_channels).
        stage_feats = [sl.in_channels for sl in dec.seg_layers]
        # 3 independent head banks; each is a ModuleList of 1x1x1 sigmoid-logit convs.
        self.heads = nn.ModuleDict({
            name: nn.ModuleList([nn.Conv3d(c, 1, 1, 1, 0, bias=True) for c in stage_feats])
            for name in HEAD_NAMES
        })

    def decode_features(self, skips):
        """Run the shared decoder body; return per-stage features (coarsest->finest order)."""
        lres = skips[-1]
        feats = []
        for s in range(len(self.stages)):
            x = self.transpconvs[s](lres)
            x = torch.cat((x, skips[-(s + 2)]), 1)
            x = self.stages[s](x)
            feats.append(x)
            lres = x
        return feats  # index 0 = coarsest stage, last = finest

    def forward(self, skips, struct_names):
        feats = self.decode_features(skips)
        out = {}
        for name in struct_names:
            bank = self.heads[name]
            # apply per-stage head, then invert so finest is first (nnU-Net convention)
            seg = [bank[s](feats[s]) for s in range(len(feats))]
            out[name] = seg[::-1]
        return out


class FiLMValveNet(nn.Module):
    """
    Shared task-agnostic encoder + factored FiLM bottleneck + shared decoder + 3
    per-structure binary heads.

    forward(x, task, mod_id=None) -> dict {struct -> deep-supervision logit list}.
      task == "t1": modality CT (default mod_id=0), returns {"whole": [...]}.
      task == "t2": modality TEE (default mod_id=1), returns {"ant":[...],"post":[...]}
                    AND "whole" (needed for the intra-TEE union-consistency aux loss).
    The FiLM bottleneck is applied PER head (each struct gets its own operating point).
    """

    def __init__(self, mode="joint", input_channels=1):
        super().__init__()
        assert mode in ("joint", "t1_only", "t2_only")
        self.mode = mode
        self.encoder = build_encoder(input_channels)          # SHARED, task-agnostic
        self.film = FiLMBottleneck(dim=BOTTLENECK_CH)          # SHARED
        self.decoder = SharedDecoderMultiHead(self.encoder)    # SHARED body + per-struct heads

    def shared_parameters(self):
        return (list(self.encoder.parameters())
                + list(self.film.parameters())
                + list(self.decoder.parameters()))

    def _heads_for(self, task):
        if task == "t1":
            return [("whole", STRUCT_WHOLE)]
        # t2: ant + post are supervised; whole is produced for the union-consistency aux
        return [("ant", STRUCT_ANT), ("post", STRUCT_POST), ("whole", STRUCT_WHOLE)]

    def forward(self, x, task, mod_id=None):
        assert task in ("t1", "t2")
        if mod_id is None:
            mod_id = MOD_CT if task == "t1" else MOD_TEE
        skips = self.encoder(x)
        deep = skips[-1]                                  # bottleneck grid [B,C,d,h,w]
        head_specs = self._heads_for(task)
        # FiLM-modulate the bottleneck once per requested structure (its own operating
        # point), decode each through the SHARED decoder body + that struct's head bank.
        out = {}
        for name, sid in head_specs:
            mod_deep = self.film(deep, sid, mod_id)
            mod_skips = skips[:-1] + [mod_deep]
            seg = self.decoder(mod_skips, [name])[name]
            out[name] = seg
        return out


def build_model(mode, input_channels=1):
    return FiLMValveNet(mode=mode, input_channels=input_channels)


if __name__ == "__main__":
    m = build_model("joint")
    x = torch.randn(1, 1, 96, 128, 128)
    o1 = m(x, "t1")
    o2 = m(x, "t2")
    print("T1 heads:", {k: [tuple(t.shape) for t in v] for k, v in o1.items()})
    print("T2 heads:", {k: [tuple(t.shape) for t in v] for k, v in o2.items()})
