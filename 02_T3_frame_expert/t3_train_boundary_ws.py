"""Task-3 BOUNDARY-LOSS WARM-START fine-tune (NEW; does NOT modify t3_train_boundary.py).

Exactly t3_train_boundary.py (SMP UNet++ / timm-efficientnet-b5 / noisy-student / 512x896, BCE+Dice
base + Karimi-Salehi HD-surrogate boundary term, AdamW+cosine, valve-Dice best.pt + tuned threshold,
strict LORO leak-free folds) EXCEPT:

  1. --init_ckpt PATH : after build_model() and BEFORE the training loop, load the per-fold BASELINE
     checkpoint and model.load_state_dict(strict=True). The model thus STARTS already converged
     (fold-0 baseline best valve-Dice ~0.77), and if the ckpt carries a `threshold` it is used as the
     initial eval threshold. Prints proof-of-load: #tensors + a layer checksum BEFORE vs AFTER load
     into the live model (must match).
  2. NO boundary warmup / NO ramp. The mask is already formed, so the boundary term is applied with a
     SMALL CONSTANT lambda (default 0.05) from epoch 0 (bd_warmup forced 0, lambda constant).
  3. FT defaults: LR = baseline_LR/10 = 3e-5, epochs = 30 (short refine). All else identical.
  4. --eval_from / --eval_every let the SMOKE run (epochs 2) validate immediately; defaults reproduce
     the original schedule for the real run. A one-time PRE-train eval (epoch -1) is always run right
     after the warm-start load to directly prove the model started near baseline (assertion b).

Saves best.pt / last.pt / history.json in the SAME format (key "model_state" + "threshold"), so
t3_abl_eval.py / t3_perfold_eval.py / t3_infer.py all work UNCHANGED.
"""
import os, sys, json, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvaa_paths import T3_DIR, ensure
from t3_dataset import MVAAFrameDataset, load_stems
from t3_model import build_model
from t3_losses_boundary import boundary_loss, gt_distance_weight, gt_skeleton, gt_skel_radius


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
    ap.add_argument("--encoder", default="timm-efficientnet-b5")
    ap.add_argument("--encoder_weights", default="noisy-student")
    ap.add_argument("--epochs", type=int, default=30)          # FT: short refine (baseline=120)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)          # FT: baseline_LR/10 (baseline=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--size", type=int, nargs=2, default=[512, 896])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds_json", default=os.path.join(T3_DIR, "folds.json"))
    ap.add_argument("--img_dir", default=os.path.join(T3_DIR, "images"))
    ap.add_argument("--msk_dir", default=os.path.join(T3_DIR, "masks"))
    # ---- WARM-START ----
    ap.add_argument("--init_ckpt", default="",
                    help="path to a baseline fold best.pt to warm-start from (strict load_state_dict)")
    # ---- ARCH PLUG-INS (must match the warm-start member's architecture for a strict load) ----
    ap.add_argument("--decoder_attention", default="",
                    help="'' | 'scse' | 'cbam' — match the plug-in member being warm-started (P01/P07).")
    ap.add_argument("--bottleneck", default="",
                    help="'' | 'strip' | 'ppm' — match the plug-in member being warm-started (P03/P10).")
    # ---- BOUNDARY / HD-AWARE LOSS (CONSTANT small lambda; NO warmup/ramp for warm-start) ----
    ap.add_argument("--bd_loss", default="hd",
                    choices=["hd", "wnb", "skel", "wnb_skel", "cbdice", "cbdice_skel", "none"],
                    help="boundary-aware loss term to ADD: hd=Karimi-Salehi HD surrogate, "
                         "wnb=weighted-normalized-boundary, skel=Skeleton-Recall (Kirchhoff ECCV2024), "
                         "wnb_skel=wnb+skel STACK, cbdice=radius-weighted centerline-boundary Dice "
                         "(Shi MICCAI2024), cbdice_skel=cbDice+skel combo, none=plain BCE+Dice")
    ap.add_argument("--bd_lambda", type=float, default=0.05,
                    help="CONSTANT boundary-loss weight (model already converged -> no ramp). For "
                         "bd_loss in {skel,wnb_skel} the term is SELF-weighted (skel_lambda / "
                         "wnb_weight baked in) and bd_lambda is forced to 1.0.")
    ap.add_argument("--bd_alpha", type=float, default=2.0, help="HD-surrogate distance exponent")
    ap.add_argument("--bd_band", type=int, default=3, help="WNB boundary band width (px)")
    ap.add_argument("--skel_lambda", type=float, default=0.0,
                    help="CONSTANT Skeleton-Recall weight (bd_loss skel / wnb_skel). No ramp.")
    ap.add_argument("--wnb_weight", type=float, default=0.8,
                    help="wnb weight inside the wnb_skel STACK (default 0.8 = proven wnb anchor)")
    # ---- EVAL SCHEDULE (defaults reproduce baseline; smoke overrides to validate immediately) ----
    ap.add_argument("--eval_from", type=int, default=-1,
                    help="first epoch to start validating; <0 = baseline rule max(5,epochs//4)")
    ap.add_argument("--eval_every", type=int, default=3, help="validate every N epochs (and last)")
    args = ap.parse_args()
    set_seed(args.seed)
    ensure(args.out)
    device = "cuda"

    tr_stems, val_stems, val_valve, val_rec = load_stems(args.folds_json, args.fold)
    print(f"fold {args.fold} val_rec={val_rec} | train={len(tr_stems)} val={len(val_stems)} "
          f"val_valve={len(val_valve)} | arch={args.arch} enc={args.encoder} size={args.size} | "
          f"WARMSTART init_ckpt={args.init_ckpt or '(none)'} | "
          f"bd_loss={args.bd_loss} bd_lambda(CONST)={args.bd_lambda} "
          f"skel_lambda={args.skel_lambda} wnb_weight={args.wnb_weight} "
          f"bd_alpha={args.bd_alpha} bd_band={args.bd_band} | lr={args.lr} epochs={args.epochs}", flush=True)
    tr = MVAAFrameDataset(tr_stems, args.img_dir, args.msk_dir, size=args.size, train=True)
    va = MVAAFrameDataset(val_stems, args.img_dir, args.msk_dir, size=args.size, train=False)
    tl = DataLoader(tr, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                    pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    vl = DataLoader(va, batch_size=args.bs, shuffle=False, num_workers=args.workers,
                    pin_memory=True, persistent_workers=args.workers > 0)

    model = build_model(args.arch, args.encoder, args.encoder_weights,
                        decoder_attention_type=(args.decoder_attention or None),
                        bottleneck=(args.bottleneck or None)).to(device)

    # ---------------- WARM-START: load baseline weights BEFORE training ----------------
    init_thr = None
    if args.init_ckpt:
        assert os.path.exists(args.init_ckpt), f"init_ckpt not found: {args.init_ckpt}"
        ckpt = torch.load(args.init_ckpt, map_location="cpu")
        # baseline saves model weights under key "model_state" (see t3_train.py / t3_infer.load_models)
        weights = ckpt["model_state"] if "model_state" in ckpt else ckpt.get("model", ckpt)
        kname = next(iter(weights.keys()))
        ck_sum = float(weights[kname].sum())
        before_sum = float(model.state_dict()[kname].sum())   # live model BEFORE load (random/pretrained)
        missing, unexpected = model.load_state_dict(weights, strict=True)
        after_sum = float(model.state_dict()[kname].sum())     # live model AFTER load
        init_thr = ckpt.get("threshold", None)
        print(f"[WARMSTART] loaded {len(weights)} tensors from {args.init_ckpt}", flush=True)
        print(f"[WARMSTART] key '{kname}': ckpt_sum={ck_sum:.6f} "
              f"model_before={before_sum:.6f} model_after={after_sum:.6f} "
              f"MATCH={abs(after_sum - ck_sum) < 1e-4}", flush=True)
        print(f"[WARMSTART] missing={list(missing)} unexpected={list(unexpected)} "
              f"init_threshold={init_thr}", flush=True)
        assert abs(after_sum - ck_sum) < 1e-4, "WARMSTART checksum mismatch -> weights NOT loaded"

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    bce = nn.BCEWithLogitsLoss()
    thresholds = [round(0.2 + 0.05 * i, 2) for i in range(11)]   # 0.20..0.70

    # Skeleton / cbDice modes are SELF-weighted inside boundary_loss (skel_lambda / wnb_weight baked
    # in), so the outer multiplier bw is forced to 1.0 and the reported `bd` already equals the
    # contribution. cbdice needs the GT skeleton + radius weight precomputed per batch.
    skel_mode = args.bd_loss in ("skel", "wnb_skel")
    cbdice_mode = args.bd_loss in ("cbdice", "cbdice_skel")
    need_skel = skel_mode or cbdice_mode
    if skel_mode:
        bd_on = (args.skel_lambda > 0) or (args.bd_loss == "wnb_skel" and args.wnb_weight > 0)
        bw = 1.0 if bd_on else 0.0
    elif cbdice_mode:
        bd_on = (args.skel_lambda > 0) or (args.bd_loss == "cbdice_skel" and args.wnb_weight > 0)
        bw = 1.0 if bd_on else 0.0
    else:
        bd_on = args.bd_loss != "none" and args.bd_lambda > 0
        bw = args.bd_lambda if bd_on else 0.0   # CONSTANT (no warmup, no ramp)

    # init best from the warm-started model's PRE-train eval, so we never regress below baseline.
    best = {"dice": -1, "thr": init_thr if init_thr is not None else 0.5, "epoch": -1}
    hist = []

    # ---- PRE-TRAIN eval (epoch -1): proves the warm-started model starts near baseline ----
    dv0, thr0, d0 = evaluate(model, vl, device, thresholds)
    print(f"[PRE-TRAIN] warm-start val_dice(valve) {dv0:.4f} thr {thr0:.2f} all {d0:.4f} "
          f"(baseline fold-{args.fold} best ~0.77 expected)", flush=True)
    hist.append({"epoch": -1, "tr_loss": None, "sup": None, "bd": None, "bw": bw,
                 "val_dice": dv0, "thr": thr0, "val_dice_all": d0, "stage": "pretrain_warmstart"})
    best = {"dice": dv0, "thr": thr0, "epoch": -1, "dice_all": d0}
    torch.save({"model_state": model.state_dict(), "args": vars(args),
                "threshold": thr0, "val_dice": dv0, "epoch": -1}, os.path.join(args.out, "best.pt"))

    eval_from = args.eval_from if args.eval_from >= 0 else max(5, args.epochs // 4)
    for ep in range(args.epochs):
        model.train()
        tot, sup_tot, bd_tot, nb = 0.0, 0.0, 0.0, 0
        for x, y, _ in tl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            gt_w = None
            if bw > 0 and args.bd_loss == "hd":
                gt_w = gt_distance_weight(y, alpha=args.bd_alpha)
            skel = radius = None
            if bw > 0 and cbdice_mode:
                skel, radius = gt_skel_radius(y)   # GT medial axis + radius weight (constant per batch)
            elif bw > 0 and skel_mode:
                skel = gt_skeleton(y)   # CONSTANT GT medial axis (B,1,H,W), precomputed once per batch
            with torch.amp.autocast("cuda"):
                logits = model(x)
                sup = bce(logits, y) + dice_loss(logits, y)
                bd_val = 0.0
                if bw > 0:
                    bd = boundary_loss(logits, y, mode=args.bd_loss, gt_w=gt_w,
                                       alpha=args.bd_alpha, band=args.bd_band,
                                       skel=skel, skel_lambda=args.skel_lambda,
                                       wnb_weight=args.wnb_weight, radius=radius)
                    sup = sup + bw * bd
                    bd_val = bd.item()
                loss = sup
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tot += loss.item() * x.size(0)
            sup_tot += (loss.item() - bw * bd_val) * x.size(0)
            bd_tot += bd_val * x.size(0); nb += x.size(0)
        sched.step()
        tr_loss = tot / len(tr)
        do_eval = (ep >= eval_from) and (ep % args.eval_every == 0 or ep == args.epochs - 1)
        if do_eval:
            dv, thr, d_all = evaluate(model, vl, device, thresholds)
            hist.append({"epoch": ep, "tr_loss": tr_loss, "sup": sup_tot / max(1, nb),
                         "bd": bd_tot / max(1, nb), "bw": bw,
                         "val_dice": dv, "thr": thr, "val_dice_all": d_all})
            flag = ""
            if dv > best["dice"]:
                best = {"dice": dv, "thr": thr, "epoch": ep, "dice_all": d_all}
                torch.save({"model_state": model.state_dict(), "args": vars(args),
                            "threshold": thr, "val_dice": dv, "epoch": ep}, os.path.join(args.out, "best.pt"))
                flag = " *BEST*"
            print(f"ep {ep:3d} loss {tr_loss:.4f} sup {sup_tot/max(1,nb):.4f} bd {bd_tot/max(1,nb):.4f} "
                  f"bw {bw:.3f} val_dice(valve) {dv:.4f} thr {thr:.2f} all {d_all:.4f}{flag}", flush=True)
        else:
            print(f"ep {ep:3d} loss {tr_loss:.4f} sup {sup_tot/max(1,nb):.4f} bd {bd_tot/max(1,nb):.4f} "
                  f"bw {bw:.3f}", flush=True)
    torch.save({"model_state": model.state_dict(), "args": vars(args),
                "threshold": best["thr"], "val_dice": best["dice"], "epoch": args.epochs - 1},
               os.path.join(args.out, "last.pt"))
    json.dump({"best": best, "history": hist}, open(os.path.join(args.out, "history.json"), "w"), indent=2)
    print(f"DONE fold {args.fold} best_val_dice {best['dice']:.4f} @ep{best['epoch']} thr {best['thr']:.2f}")


if __name__ == "__main__":
    main()
