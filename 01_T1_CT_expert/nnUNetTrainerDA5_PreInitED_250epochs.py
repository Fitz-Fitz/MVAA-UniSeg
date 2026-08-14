"""
STAGE-2 COMPARABLE finetune trainer for the VolumeFusion (VolF) arm:
DA5 (250ep) + ENCODER-AND-DECODER pretrained init.

This is the VolF-specific sibling of `nnUNetTrainerDA5_PreInit_250epochs` (the MAE/AnatoMask
arm's ENCODER-ONLY trainer). VolF's whole point is that its pseudo-segmentation pretext
pretrains the DECODER too, so the apples-to-apples transfer must load BOTH submodules. After
nnU-Net builds the network, this trainer:
  1. strict-loads a pretrained PlainConvUNet-ENCODER state_dict (env MVAA_PREINIT) into
     self.network.encoder        -- IDENTICAL to the MAE arm.
  2. ALSO loads a pretrained DECODER-BODY state_dict (env MVAA_PREINIT_DEC) into
     self.network.decoder, strict over {stages.*, transpconvs.*}; the 5-class pretext
     seg_layers were dropped at export, so seg_layers.* stay RANDOM (re-init to the 2-class
     valve task). load_state_dict(strict=False) is used for the decoder ONLY to permit the
     seg_layers.* to be "missing" -- and we ASSERT that the ONLY missing keys are seg_layers.*
     and there are ZERO unexpected keys (so the decoder body matched 1:1; the sole re-init is
     the final valve head).

Everything else -- nnU-Net preprocessing, the real PlainConvUNet, DA5 heavy aug, 250-ep PolyLR,
the internal validation that writes summary.json -- is UNCHANGED, so the fold-0 DSC sits on the
SAME scale as scratch DA5 f0 0.8491 / STU f0 0.8496 (the GATE bar) / DA5 5-fold 0.8610, and is
directly comparable to the MAE/AnatoMask arms via mvaa_eval. The ONLY changed variable vs the
MAE arm is encoder+decoder init (vs encoder-only) -- the exact thing the ablation tests.

Discovery: ssl_t1/pylib tree-shadow on PYTHONPATH (same as DA5/PreInit).
Env contract:
  MVAA_PREINIT      = abs path to encoder.pt (PlainConvEncoder.state_dict()).        REQUIRED.
  MVAA_PREINIT_DEC  = abs path to decoder.pt (decoder.{stages,transpconvs}.* sd).    REQUIRED.
  MVAA_PREINIT_STRICT = "0" to allow non-strict ENCODER load (default "1" = strict).
"""
import os
import torch

from nnunetv2.training.nnUNetTrainer.variants.data_augmentation.nnUNetTrainerDA5_250epochs import (
    nnUNetTrainerDA5_250epochs,
)


class nnUNetTrainerDA5_PreInitED_250epochs(nnUNetTrainerDA5_250epochs):

    def initialize(self):
        super().initialize()
        self._load_pretrained_encoder()
        self._load_pretrained_decoder()

    def _core_net(self):
        net = self.network
        net = getattr(net, "module", net)              # DDP
        net = getattr(net, "_orig_mod", net)           # torch.compile (off: nnUNet_compile=f)
        return net

    def _encoder_module(self):
        net = self._core_net()
        assert hasattr(net, "encoder"), \
            f"network {type(net).__name__} has no .encoder -- PreInitED needs a PlainConvUNet"
        return net.encoder

    def _decoder_module(self):
        net = self._core_net()
        assert hasattr(net, "decoder"), \
            f"network {type(net).__name__} has no .decoder -- PreInitED needs a PlainConvUNet"
        return net.decoder

    # ---- ENCODER: identical to nnUNetTrainerDA5_PreInit_250epochs ----
    def _load_pretrained_encoder(self):
        path = os.environ.get("MVAA_PREINIT", "").strip()
        assert path, ("MVAA_PREINIT not set: PreInitED REQUIRES a pretrained encoder.pt path.")
        assert os.path.isfile(path), f"MVAA_PREINIT file not found: {path}"
        strict = os.environ.get("MVAA_PREINIT_STRICT", "1") != "0"

        sd = torch.load(path, map_location="cpu")
        if isinstance(sd, dict) and "model" in sd and not any(k.startswith("stages.") for k in sd):
            full = sd["model"]
            sd = {k[len("encoder."):]: v for k, v in full.items() if k.startswith("encoder.")}

        enc = self._encoder_module()
        enc_sd = enc.state_dict()
        first_key = next(iter(enc_sd))
        # EXACT tensor-equality contract (robust vs a norm heuristic): after load the live weight
        # must EQUAL the ckpt tensor (load took), and the ckpt must DIFFER from the random init.
        ckpt_t = sd[first_key].detach().cpu().clone() if first_key in sd else None
        rand_t = enc_sd[first_key].detach().cpu().clone()
        missing, unexpected = enc.load_state_dict(sd, strict=strict)
        loaded_t = enc.state_dict()[first_key].detach().cpu().clone()
        loaded_eq = (ckpt_t is not None and bool(torch.equal(loaded_t, ckpt_t)))
        diff_rand = (ckpt_t is not None and not bool(torch.equal(ckpt_t, rand_t)))

        self.print_to_log_file(f"[PreInitED] ENC loaded from {path} (strict={strict})")
        self.print_to_log_file(f"[PreInitED] ENC keys: net={len(enc_sd)} ckpt={len(sd)} "
                               f"missing={list(missing)} unexpected={list(unexpected)}")
        self.print_to_log_file(f"[PreInitED] ENC first-conv '{first_key}': loaded==ckpt={loaded_eq} "
                               f"ckpt!=random={diff_rand}")
        if strict and (missing or unexpected):
            raise RuntimeError(f"[PreInitED] ENC STRICT mismatch: missing={list(missing)} "
                               f"unexpected={list(unexpected)} -- encoder arch != D011 plans.")
        if not loaded_eq:
            raise RuntimeError("[PreInitED] ENC post-load weight != ckpt -- encoder NOT initialized "
                               "from pretrained weights.")
        self.print_to_log_file("[PreInitED] OK: network.encoder initialized from pretrained weights.")

    # ---- DECODER body: the VolF-specific addition (seg_layers stay random / re-init) ----
    def _load_pretrained_decoder(self):
        path = os.environ.get("MVAA_PREINIT_DEC", "").strip()
        assert path, ("MVAA_PREINIT_DEC not set: PreInitED REQUIRES a pretrained decoder.pt "
                      "(decoder.{stages,transpconvs}.* state_dict).")
        assert os.path.isfile(path), f"MVAA_PREINIT_DEC file not found: {path}"

        dsd = torch.load(path, map_location="cpu")
        # the export already dropped seg_layers.* and the redundant encoder.* back-ref, leaving
        # decoder.stages.* + decoder.transpconvs.* . load non-strict so the (random) 2-class
        # seg_layers.* are reported missing; we then ASSERT missing == exactly seg_layers.* .
        dec = self._decoder_module()
        dec_sd = dec.state_dict()
        # pick a representative decoder-body key to prove the load actually changed the weights
        body_keys = [k for k in dec_sd if k.startswith("stages.") or k.startswith("transpconvs.")]
        probe = body_keys[0]
        ckpt_t = dsd[probe].detach().cpu().clone() if probe in dsd else None
        rand_t = dec_sd[probe].detach().cpu().clone()

        missing, unexpected = dec.load_state_dict(dsd, strict=False)
        loaded_t = dec.state_dict()[probe].detach().cpu().clone()
        loaded_eq = (ckpt_t is not None and bool(torch.equal(loaded_t, ckpt_t)))
        diff_rand = (ckpt_t is not None and not bool(torch.equal(ckpt_t, rand_t)))

        # all "missing" must be seg_layers.* (and the encoder back-ref, which the live decoder
        # shares with self.encoder and we leave to the encoder load) -- nothing else.
        bad_missing = [k for k in missing
                       if not (k.startswith("seg_layers.") or k.startswith("encoder."))]
        n_seg_missing = sum(1 for k in missing if k.startswith("seg_layers."))
        self.print_to_log_file(f"[PreInitED] DEC loaded from {path}")
        self.print_to_log_file(f"[PreInitED] DEC keys: net={len(dec_sd)} ckpt={len(dsd)} "
                               f"missing={len(missing)} (seg_layers={n_seg_missing}/encoder-ref) "
                               f"unexpected={list(unexpected)}")
        self.print_to_log_file(f"[PreInitED] DEC probe '{probe}': loaded==ckpt={loaded_eq} "
                               f"ckpt!=random={diff_rand}")
        if unexpected:
            raise RuntimeError(f"[PreInitED] DEC unexpected keys {list(unexpected)} -- decoder body "
                               "does NOT match D011 plans (arch mismatch).")
        if bad_missing:
            raise RuntimeError(f"[PreInitED] DEC missing keys beyond seg_layers/encoder-ref: "
                               f"{bad_missing} -- decoder body did not strict-load.")
        if not loaded_eq:
            raise RuntimeError("[PreInitED] DEC post-load weight != ckpt -- decoder body NOT "
                               "initialized from pretrained weights.")
        self.print_to_log_file("[PreInitED] OK: network.decoder body (stages+transpconvs) initialized "
                               "from pretrained weights; seg_layers re-init to 2-class valve.")
