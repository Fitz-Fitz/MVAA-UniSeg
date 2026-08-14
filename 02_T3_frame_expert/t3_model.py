"""SMP model factory for Task 3 (binary surgical-frame segmentation)."""
import segmentation_models_pytorch as smp


def build_model(arch="UnetPlusPlus", encoder="timm-efficientnet-b4",
                encoder_weights="imagenet", in_ch=3, classes=1,
                decoder_attention_type=None, bottleneck=None):
    """Build an SMP segmentation model.

    decoder_attention_type: None (default, byte-identical to legacy) | 'scse' (P01, native SMP
      squeeze-and-excitation decoder attention) | 'cbam' (P07, injected via a monkeypatch on
      smp.base.modules.Attention — see _install_cbam below). Only UnetPlusPlus/Unet accept the
      decoder_attention_type kwarg in SMP.
    bottleneck: None (default, byte-identical to legacy) | 'strip' (P03 Strip Pooling) | 'ppm'
      (P10 Pyramid Pooling Module) — a ZERO-INIT residual add-on wrapped around the encoder's LAST
      feature (features[-1]). Zero-init gate => identity at init (warm-start preserved), learns a
      global/strip context correction targeting HD/ASD. See _wrap_bottleneck below.
    """
    fn = getattr(smp, arch)
    kw = dict(encoder_name=encoder, encoder_weights=encoder_weights,
              in_channels=in_ch, classes=classes)
    if decoder_attention_type:
        dat = decoder_attention_type.lower()
        if dat == "cbam":
            _install_cbam()          # register 'cbam' name in smp.base.modules.Attention
            kw["decoder_attention_type"] = "cbam"
        else:
            kw["decoder_attention_type"] = dat   # 'scse' handled natively by SMP
    try:
        model = fn(**kw)
    except Exception as e:
        print(f"[model] build with {kw} failed ({repr(e)[:120]}); falling back to random init")
        kw["encoder_weights"] = None
        model = fn(**kw)
    if bottleneck:
        _wrap_bottleneck(model, bottleneck.lower())
    return model


# ---------------------------------------------------------------------------
# P07: CBAM decoder-attention monkeypatch. SMP's DecoderBlock instantiates its
# attention via `md.Attention(name, in_channels=...)`. Native SMP only ships
# 'scse' + identity; we register a 'cbam' branch by wrapping md.Attention so the
# same slot (post-concat AND post-conv, exactly where scSE sits) runs a CBAM
# (channel-attention MLP over avg+max pool, then a 7x7 spatial-attention conv).
# Zero-safe: CBAM's final gates start near 1 (sigmoid(0.x)), so it does not
# destroy the warm-start; it is trained from ImageNet-init like scSE.
# ---------------------------------------------------------------------------
_CBAM_INSTALLED = False


def _install_cbam():
    global _CBAM_INSTALLED
    if _CBAM_INSTALLED:
        return
    import torch
    import torch.nn as nn
    import segmentation_models_pytorch.base.modules as md

    class ChannelAttention(nn.Module):
        def __init__(self, ch, r=16):
            super().__init__()
            h = max(ch // r, 4)
            self.mlp = nn.Sequential(nn.Linear(ch, h), nn.ReLU(inplace=True), nn.Linear(h, ch))

        def forward(self, x):
            b, c, _, _ = x.shape
            avg = self.mlp(x.mean(dim=(2, 3)))
            mx = self.mlp(x.amax(dim=(2, 3)))
            a = torch.sigmoid(avg + mx).view(b, c, 1, 1)
            return x * a

    class SpatialAttention(nn.Module):
        def __init__(self, k=7):
            super().__init__()
            self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

        def forward(self, x):
            avg = x.mean(dim=1, keepdim=True)
            mx = x.amax(dim=1, keepdim=True)
            a = torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))
            return x * a

    class CBAM(nn.Module):
        def __init__(self, in_channels, **kw):
            super().__init__()
            self.ca = ChannelAttention(in_channels)
            self.sa = SpatialAttention()

        def forward(self, x):
            return self.sa(self.ca(x))

    _orig_init = md.Attention.__init__

    def _patched_init(self, name, **params):
        if name == "cbam":
            nn.Module.__init__(self)
            self.attention = CBAM(**params)
            return
        _orig_init(self, name, **params)

    md.Attention.__init__ = _patched_init
    _CBAM_INSTALLED = True
    print("[cbam] registered 'cbam' branch in smp.base.modules.Attention", flush=True)


# ---------------------------------------------------------------------------
# P03 Strip Pooling + P10 PPM: ZERO-INIT residual bottleneck add-ons on the
# encoder's LAST feature. We wrap model.encoder.forward: run the original
# encoder, then transform features[-1] via a module gated by a zero-init
# scalar (gamma), so at init the output is BYTE-IDENTICAL to the base encoder
# (identity) — the warm-start / base recipe is preserved, and the module learns
# a global (PPM) or horizontal/vertical strip (Strip) context correction that
# targets the crescent valve's HD/ASD outliers. ONE zero-init gate only (avoids
# the double-zero-init freeze gotcha).
# ---------------------------------------------------------------------------
def _wrap_bottleneck(model, kind):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class StripPooling(nn.Module):
        """Horizontal + vertical strip pooling (Hou CVPR'20), zero-init residual."""
        def __init__(self, ch):
            super().__init__()
            mid = max(ch // 4, 16)
            self.cv_h = nn.Conv2d(ch, mid, 1, bias=False)
            self.cv_v = nn.Conv2d(ch, mid, 1, bias=False)
            self.conv_h = nn.Conv1d(mid, mid, 3, padding=1, bias=False)
            self.conv_v = nn.Conv1d(mid, mid, 3, padding=1, bias=False)
            self.fuse = nn.Conv2d(mid, ch, 1, bias=True)
            self.gamma = nn.Parameter(torch.zeros(1))    # single zero-init gate

        def forward(self, x):
            b, c, h, w = x.shape
            # horizontal strips: pool over W, 1D conv over H
            xh = self.cv_h(x).mean(dim=3)              # b,mid,h
            xh = self.conv_h(xh).unsqueeze(3)          # b,mid,h,1
            xh = xh.expand(-1, -1, -1, w)
            # vertical strips: pool over H, 1D conv over W
            xv = self.cv_v(x).mean(dim=2)              # b,mid,w
            xv = self.conv_v(xv).unsqueeze(2)          # b,mid,1,w
            xv = xv.expand(-1, -1, h, -1)
            out = self.fuse(torch.relu(xh + xv))       # b,c,h,w
            return x + self.gamma * out

    class PPM(nn.Module):
        """Pyramid Pooling Module (PSPNet), zero-init residual."""
        def __init__(self, ch, bins=(1, 2, 3, 6)):
            super().__init__()
            red = max(ch // 4, 16)
            self.stages = nn.ModuleList(
                [nn.Sequential(nn.AdaptiveAvgPool2d(b), nn.Conv2d(ch, red, 1, bias=False),
                               nn.ReLU(inplace=True)) for b in bins])
            self.fuse = nn.Conv2d(ch + red * len(bins), ch, 1, bias=True)
            self.gamma = nn.Parameter(torch.zeros(1))    # single zero-init gate

        def forward(self, x):
            h, w = x.shape[2:]
            feats = [x]
            for s in self.stages:
                feats.append(F.interpolate(s(x), size=(h, w), mode="bilinear", align_corners=False))
            out = self.fuse(torch.cat(feats, dim=1))
            return x + self.gamma * out

    # channel count of the last encoder feature
    last_ch = model.encoder.out_channels[-1]
    mod = StripPooling(last_ch) if kind == "strip" else PPM(last_ch)
    mod = mod.to(next(model.parameters()).device)
    model._bottleneck_mod = mod
    _orig_fwd = model.encoder.forward

    def _wrapped(x):
        feats = _orig_fwd(x)
        feats = list(feats)
        feats[-1] = model._bottleneck_mod(feats[-1])
        return feats

    model.encoder.forward = _wrapped
    print(f"[bottleneck] wrapped encoder features[-1] with '{kind}' (zero-init gamma, ch={last_ch})", flush=True)
