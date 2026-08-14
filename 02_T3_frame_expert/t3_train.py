"""Train one Task-3 LORO fold with an SMP model. Saves best.pt (by valve-frame Dice)
with the best decision threshold. Dependency-light."""
import os, sys, json, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvaa_paths import T3_DIR, ensure
from t3_dataset import MVAAFrameDataset, load_stems
from t3_model import build_model


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(2, 3)) + eps
    den = (p + target).sum(dim=(2, 3)) + eps
    return (1 - num / den).mean()


@torch.no_grad()
def evaluate(model, loader, device, thresholds):
    model.eval()
    probs, tgts, valve = [], [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            p = torch.sigmoid(model(x)).float().cpu()
        probs.append(p); tgts.append(y); valve.append((y.sum(dim=(1, 2, 3)) > 0))
    probs = torch.cat(probs); tgts = torch.cat(tgts); valve = torch.cat(valve)
    best_thr, best_d = 0.5, -1
    for t in thresholds:
        pred = (probs > t).float()
        inter = (pred * tgts).sum(dim=(1, 2, 3))
        den = pred.sum(dim=(1, 2, 3)) + tgts.sum(dim=(1, 2, 3))
        d = torch.where(den == 0, torch.ones_like(den), 2 * inter / den.clamp(min=1))
        dv = d[valve].mean().item() if valve.any() else d.mean().item()
        if dv > best_d:
            best_d, best_thr = dv, float(t)
    # all-frame dice at best thr (includes empty-frame FP penalty via 0 when pred nonempty)
    pred = (probs > best_thr).float()
    inter = (pred * tgts).sum(dim=(1, 2, 3))
    den = pred.sum(dim=(1, 2, 3)) + tgts.sum(dim=(1, 2, 3))
    d_all = torch.where(den == 0, torch.ones_like(den), 2 * inter / den.clamp(min=1)).mean().item()
    return best_d, best_thr, d_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arch", default="UnetPlusPlus")
    ap.add_argument("--encoder", default="timm-efficientnet-b4")
    ap.add_argument("--encoder_weights", default="imagenet")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--size", type=int, nargs=2, default=[512, 896])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad_ckpt", type=int, default=0,
                    help="enable encoder grad-checkpointing (memory<->compute, numerically identical; "
                         "lets hi-res bs8 fit a 40G A100)")
    ap.add_argument("--clip", type=float, default=0.0,
                    help="grad-norm clip value (0=OFF, byte-identical to legacy). >0 stabilizes "
                         "AMP-unstable decoders e.g. MAnet attention blow-up to NaN")
    ap.add_argument("--encoder_init_ckpt", default="",
                    help="optional path to an encoder state_dict (e.g. in-domain-MAE-pretrained); "
                         "strict-loaded into model.encoder AFTER build, overriding --encoder_weights. "
                         "Empty (default) = pure --encoder_weights, byte-identical to legacy.")
    ap.add_argument("--decoder_init_ckpt", default="",
                    help="optional path to a decoder state_dict (the SMP UNet++ decoder.blocks.*, "
                         "e.g. VolF-2D seg-style pretrained); strict-loaded into model.decoder AFTER "
                         "build. The segmentation_head is NEVER touched (re-init for the binary valve "
                         "task). Empty (default) = ImageNet-init decoder, byte-identical to legacy. "
                         "Accepts either a raw decoder state_dict or a {'decoder_state': ...} dict.")
    ap.add_argument("--decoder_attention", default="",
                    help="P01/P07: decoder attention type. '' (default, byte-identical to legacy) | "
                         "'scse' (native SMP squeeze-and-excitation) | 'cbam' (injected CBAM monkeypatch).")
    ap.add_argument("--bottleneck", default="",
                    help="P03/P10: zero-init residual bottleneck add-on on encoder features[-1]. "
                         "'' (default, byte-identical) | 'strip' (Strip Pooling) | 'ppm' (Pyramid Pooling).")
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds_json", default=os.path.join(T3_DIR, "folds.json"))
    ap.add_argument("--img_dir", default=os.path.join(T3_DIR, "images"))
    ap.add_argument("--msk_dir", default=os.path.join(T3_DIR, "masks"))
    args = ap.parse_args()
    set_seed(args.seed)
    ensure(args.out)
    device = "cuda"

    tr_stems, val_stems, val_valve, val_rec = load_stems(args.folds_json, args.fold)
    print(f"fold {args.fold} val_rec={val_rec} | train={len(tr_stems)} val={len(val_stems)} "
          f"val_valve={len(val_valve)} | arch={args.arch} enc={args.encoder} size={args.size}")
    tr = MVAAFrameDataset(tr_stems, args.img_dir, args.msk_dir, size=args.size, train=True)
    va = MVAAFrameDataset(val_stems, args.img_dir, args.msk_dir, size=args.size, train=False)
    tl = DataLoader(tr, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                    pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    vl = DataLoader(va, batch_size=args.bs, shuffle=False, num_workers=args.workers,
                    pin_memory=True, persistent_workers=args.workers > 0)

    model = build_model(args.arch, args.encoder, args.encoder_weights,
                        decoder_attention_type=(args.decoder_attention or None),
                        bottleneck=(args.bottleneck or None)).to(device)
    if args.encoder_init_ckpt:
        ck = torch.load(args.encoder_init_ckpt, map_location="cpu")
        esd = ck["encoder_state"] if "encoder_state" in ck else ck
        tgt = set(model.encoder.state_dict().keys()); src = set(esd.keys())
        miss, unexp = tgt - src, src - tgt
        model.encoder.load_state_dict(esd, strict=True)   # raises on any mismatch
        print(f"[encoder_init] loaded {args.encoder_init_ckpt} into model.encoder "
              f"(missing={len(miss)} unexpected={len(unexp)}; expect 0/0) n_keys={len(src)} "
              f"init_meta={{'init': {ck.get('init')!r}, 'n_frames': {ck.get('n_frames')}}}", flush=True)
    if args.decoder_init_ckpt:
        dk = torch.load(args.decoder_init_ckpt, map_location="cpu")
        dsd = dk["decoder_state"] if isinstance(dk, dict) and "decoder_state" in dk else dk
        dtgt = set(model.decoder.state_dict().keys()); dsrc = set(dsd.keys())
        dmiss, dunexp = dtgt - dsrc, dsrc - dtgt
        model.decoder.load_state_dict(dsd, strict=True)   # raises on any mismatch (seg head untouched)
        d_init = dk.get("init") if isinstance(dk, dict) else None
        d_nfr = dk.get("n_frames") if isinstance(dk, dict) else None
        print(f"[decoder_init] loaded {args.decoder_init_ckpt} into model.decoder "
              f"(missing={len(dmiss)} unexpected={len(dunexp)}; expect 0/0) n_keys={len(dsrc)} "
              f"init_meta={{'init': {d_init!r}, 'n_frames': {d_nfr}}} "
              f"(segmentation_head re-init for binary valve)", flush=True)
    if args.grad_ckpt:
        try:
            model.encoder.set_grad_checkpointing(True)
            print("[grad_ckpt] encoder gradient-checkpointing ENABLED (numerically identical; lower mem)")
        except Exception as e:
            print(f"[grad_ckpt] FAILED to enable ({repr(e)[:120]}); continuing without")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    bce = nn.BCEWithLogitsLoss()
    thresholds = [round(0.2 + 0.05 * i, 2) for i in range(11)]   # 0.20..0.70

    best = {"dice": -1, "thr": 0.5, "epoch": -1}
    hist = []
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for x, y, _ in tl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(x)
                loss = bce(logits, y) + dice_loss(logits, y)
            scaler.scale(loss).backward()
            if args.clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt); scaler.update()
            tot += loss.item() * x.size(0)
        sched.step()
        tr_loss = tot / len(tr)
        if ep >= max(5, args.epochs // 4) and (ep % 3 == 0 or ep == args.epochs - 1):
            dv, thr, d_all = evaluate(model, vl, device, thresholds)
            hist.append({"epoch": ep, "tr_loss": tr_loss, "val_dice": dv, "thr": thr, "val_dice_all": d_all})
            flag = ""
            if dv > best["dice"]:
                best = {"dice": dv, "thr": thr, "epoch": ep, "dice_all": d_all}
                torch.save({"model_state": model.state_dict(), "args": vars(args),
                            "threshold": thr, "val_dice": dv, "epoch": ep}, os.path.join(args.out, "best.pt"))
                flag = " *BEST*"
            print(f"ep {ep:3d} loss {tr_loss:.4f} val_dice(valve) {dv:.4f} thr {thr:.2f} all {d_all:.4f}{flag}", flush=True)
        else:
            print(f"ep {ep:3d} loss {tr_loss:.4f}", flush=True)
    torch.save({"model_state": model.state_dict(), "args": vars(args),
                "threshold": best["thr"], "val_dice": best["dice"], "epoch": args.epochs - 1},
               os.path.join(args.out, "last.pt"))
    json.dump({"best": best, "history": hist}, open(os.path.join(args.out, "history.json"), "w"), indent=2)
    print(f"DONE fold {args.fold} best_val_dice {best['dice']:.4f} @ep{best['epoch']} thr {best['thr']:.2f}")


if __name__ == "__main__":
    main()
