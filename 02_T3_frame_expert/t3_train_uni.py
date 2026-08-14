"""Train one Task-3 LORO fold with UniMatch/FixMatch weak->strong consistency SSL.

Supervised branch  : clean labeled frames (BCE+Dice), the proven b5ns-UNet++ recipe (unchanged).
Unsupervised branch: weak-aug unlabeled -> (EMA or online) teacher -> sigmoid -> confidence-masked
                     pseudo-label -> STRONG aug (CutMix + photometric + cutout) -> student -> masked
                     consistency loss (Dice+BCE on confident pixels), unsup weight sigmoid-ramped.
UniMatch extension : --unimatch 1 adds a SECOND strong view + a FEATURE-PERTURBATION stream (encoder
                     dropout) sharing the same teacher pseudo-label (dual-stream consistency, the
                     UniMatch contribution). --unimatch 0 == plain FixMatch (single strong view).

Saves best.pt (by valve-frame Dice on the held-out recording) with its decision threshold, so the
existing inference and evaluation entrypoints all work UNCHANGED.

Compatible CLI superset of t3_train.py (same --fold/--arch/--encoder/--size/--out/--folds_json ...).
"""
import os, sys, json, argparse, random, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvaa_paths import T3_DIR, ensure
from t3_dataset import load_stems
from t3_dataset_uni import (LabeledDataset, UnlabeledWeakDataset, cutmix, strong_photometric,
                            normalize_batch, load_unlabeled_stems)
from t3_model import build_model


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(2, 3)) + eps
    den = (p + target).sum(dim=(2, 3)) + eps
    return (1 - num / den).mean()


def masked_consistency(logits, pl, conf, bce_fn):
    """Consistency loss on confident pixels only.
    logits,(pl,conf): (B,1,H,W). pl in {0,1}, conf in {0,1}. BCE masked + soft-Dice masked."""
    denom = conf.sum().clamp(min=1.0)
    bce = (bce_fn(logits, pl) * conf).sum() / denom
    p = torch.sigmoid(logits)
    num = 2 * (p * pl * conf).sum(dim=(2, 3)) + 1.0
    den = ((p + pl) * conf).sum(dim=(2, 3)) + 1.0
    dice = (1 - num / den).mean()
    return bce + dice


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
    pred = (probs > best_thr).float()
    inter = (pred * tgts).sum(dim=(1, 2, 3))
    den = pred.sum(dim=(1, 2, 3)) + tgts.sum(dim=(1, 2, 3))
    d_all = torch.where(den == 0, torch.ones_like(den), 2 * inter / den.clamp(min=1)).mean().item()
    return best_d, best_thr, d_all


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        d = self.decay
        for s, m in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(d).add_(m.detach(), alpha=1 - d)
        for s, m in zip(self.shadow.buffers(), model.buffers()):
            s.copy_(m)


try:
    from timm.layers import DropPath as _DropPath
except Exception:
    try:
        from timm.models.layers import DropPath as _DropPath
    except Exception:
        _DropPath = ()


def set_encoder_dropout(model, p):
    """Toggle the encoder's stochastic perturbation for the UniMatch feature-perturbation stream.

    timm-efficientnet (our b5ns) has NO nn.Dropout in the encoder; its stochastic regularizer is
    DropPath (stochastic depth, 38 modules). UniMatch's feature perturbation == perturbing the
    feature/forward stochastically, so we activate DropPath (set drop_prob=p, train mode) in addition
    to any nn.Dropout/Dropout2d. p=0 fully disables (deterministic). Returns #modules toggled.
    """
    n = 0
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d)):
            m.p = p
            m.train(p > 0)
            n += 1
        elif _DropPath and isinstance(m, _DropPath):
            # DropPath stores its rate as drop_prob (newer timm) or self.drop_prob; set + train mode.
            if hasattr(m, "drop_prob"):
                m.drop_prob = p
            m.train(p > 0)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arch", default="UnetPlusPlus")
    ap.add_argument("--encoder", default="timm-efficientnet-b5")
    ap.add_argument("--encoder_weights", default="noisy-student")
    ap.add_argument("--epochs", type=int, default=140)
    ap.add_argument("--bs", type=int, default=8, help="labeled batch size")
    ap.add_argument("--mu", type=float, default=1.0, help="unlabeled:labeled batch ratio")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--size", type=int, nargs=2, default=[512, 896])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds_json", default=os.path.join(T3_DIR, "folds.json"))
    ap.add_argument("--img_dir", default=os.path.join(T3_DIR, "images"))
    ap.add_argument("--msk_dir", default=os.path.join(T3_DIR, "masks"))
    ap.add_argument("--exclude_stems", nargs="*", default=[],
                    help="labeled-frame stems to DROP from TRAIN (data-integrity fix, e.g. mis-labeled _000130); leak-free, training-list only.")
    # SSL knobs
    ap.add_argument("--stats_csv", required=True, help="ensemble-pred stats CSV for unlabeled gating")
    ap.add_argument("--gate", default="valve", choices=["valve", "all"])
    ap.add_argument("--max_unlab", type=int, default=900, help="cap on gated unlabeled frames")
    ap.add_argument("--conf_thr", type=float, default=0.7, help="pixel confidence threshold tau")
    ap.add_argument("--unsup_w", type=float, default=1.0, help="max unsup loss weight")
    ap.add_argument("--rampup", type=int, default=40, help="epochs to ramp unsup weight 0->unsup_w")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA teacher decay (0 = online teacher)")
    ap.add_argument("--unimatch", type=int, default=1, help="1=dual strong + feature pert (UniMatch)")
    ap.add_argument("--feat_drop", type=float, default=0.3, help="encoder dropout p for feature stream")
    ap.add_argument("--cutmix_p", type=float, default=0.5)
    ap.add_argument("--warmup_sup", type=int, default=10, help="supervised-only warmup epochs")
    ap.add_argument("--steps_per_epoch", type=int, default=0, help="0 = len(labeled loader)")
    args = ap.parse_args()
    set_seed(args.seed)
    ensure(args.out)
    device = "cuda"

    tr_stems, val_stems, val_valve, val_rec = load_stems(args.folds_json, args.fold)
    # --- data-integrity exclusion (clean-retrain): drop named labeled frame(s) from TRAIN only ---
    if getattr(args, 'exclude_stems', None):
        before = len(tr_stems)
        drop = set(args.exclude_stems)
        present = drop & set(tr_stems)
        tr_stems = [s for s in tr_stems if s not in drop]
        assert not (drop & set(tr_stems)), 'exclude failed, still present: %s' % (drop & set(tr_stems))
        _valset = set(val_stems)
        assert not (drop & _valset), 'refusing: exclude_stems %s are in this fold VAL set' % (drop & _valset)
        print('[exclude_stems] fold %d: requested=%s present_in_train=%s | train %d -> %d'
              % (args.fold, sorted(drop), sorted(present), before, len(tr_stems)), flush=True)
    # Exclude any unlabeled frame whose recording == this fold's held-out recording? Unlabeled frames
    # come from the 46 UNLABELED recordings (PAVCB2 etc.), DISJOINT from the labeled/val recordings, so
    # there is no leakage. (val_rec is one of REC_*; unlabeled recs are PAVCB2/... -> disjoint.)
    unlab_paths = load_unlabeled_stems(args.stats_csv, gate=args.gate, max_n=args.max_unlab)
    print(f"fold {args.fold} val_rec={val_rec} | labeled_train={len(tr_stems)} val={len(val_stems)} "
          f"val_valve={len(val_valve)} | unlabeled(gated)={len(unlab_paths)} | "
          f"arch={args.arch} enc={args.encoder} size={args.size} | "
          f"unimatch={args.unimatch} ema={args.ema} conf_thr={args.conf_thr} "
          f"unsup_w={args.unsup_w} rampup={args.rampup} warmup_sup={args.warmup_sup}", flush=True)

    tr = LabeledDataset(tr_stems, args.img_dir, args.msk_dir, size=args.size, train=True)
    va = LabeledDataset(val_stems, args.img_dir, args.msk_dir, size=args.size, train=False)
    ul = UnlabeledWeakDataset(unlab_paths, args.img_dir, size=args.size)
    tl = DataLoader(tr, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                    pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    vl = DataLoader(va, batch_size=args.bs, shuffle=False, num_workers=max(2, args.workers // 2),
                    pin_memory=True, persistent_workers=args.workers > 0)
    ubs = max(1, int(round(args.bs * args.mu)))
    ulw = DataLoader(ul, batch_size=ubs, shuffle=True, num_workers=args.workers,
                     pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)

    model = build_model(args.arch, args.encoder, args.encoder_weights).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    bce = nn.BCEWithLogitsLoss()
    bce_px = nn.BCEWithLogitsLoss(reduction="none")
    thresholds = [round(0.2 + 0.05 * i, 2) for i in range(11)]  # 0.20..0.70
    ema = EMA(model, args.ema) if args.ema > 0 else None

    steps = args.steps_per_epoch or len(tl)
    best = {"dice": -1, "thr": 0.5, "epoch": -1}
    hist = []

    def unsup_weight(ep):
        if ep < args.warmup_sup:
            return 0.0
        t = (ep - args.warmup_sup) / max(1, args.rampup)
        t = min(1.0, max(0.0, t))
        return args.unsup_w * float(np.exp(-5.0 * (1.0 - t) ** 2))  # sigmoid-style ramp

    for ep in range(args.epochs):
        model.train()
        uw = unsup_weight(ep)
        ul_iter = iter(ulw)
        tot, sup_tot, uns_tot, conf_frac_tot, nb = 0.0, 0.0, 0.0, 0.0, 0
        for bi, (x, y, _) in enumerate(tl):
            if bi >= steps:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            # --- supervised: forward+backward immediately so its graph is freed before the unlabeled
            #     branch builds new graphs (keeps peak memory = ONE forward graph at a time) ---
            with torch.amp.autocast("cuda"):
                logits = model(x)
                sup = bce(logits, y) + dice_loss(logits, y)
            scaler.scale(sup).backward()
            sup_val = sup.item()
            del logits, sup
            uns_val = 0.0
            conf_frac = 0.0
            if uw > 0:
                try:
                    xw, _ = next(ul_iter)
                except StopIteration:
                    ul_iter = iter(ulw); xw, _ = next(ul_iter)
                xw = xw.to(device, non_blocking=True)  # weak view, [0,1]
                # teacher pseudo-label on the WEAK view (no grad)
                teacher = ema.shadow if ema is not None else model
                was_training = teacher.training
                teacher.eval()
                with torch.no_grad(), torch.amp.autocast("cuda"):
                    pt = torch.sigmoid(teacher(normalize_batch(xw))).float()
                if ema is None and was_training:
                    model.train()
                pl = (pt > 0.5).float()
                conf = ((pt >= args.conf_thr) | (pt <= 1 - args.conf_thr)).float()
                conf_frac = conf.mean().item()
                # Build the list of consistency streams. Each is forwarded+backwarded SEPARATELY
                # (grad accumulation) so only one student graph lives at a time -> low peak memory.
                # STRONG view 1: CutMix (image+pl+conf spatially aligned) then photometric+cutout.
                xs, pls, confs = cutmix(xw, pl, conf, p=args.cutmix_p)
                xs = strong_photometric(xs)
                streams = [(xs, pls, confs, False, 0.0)]
                if args.unimatch:
                    # STRONG view 2: independent strong photometric (same teacher pl, no fresh cutmix).
                    streams.append((strong_photometric(xw.clone()), pl, conf, False, 0.0))
                    # FEATURE-PERTURBATION stream: encoder dropout on the weak view, same pl.
                    streams.append((xw, pl, conf, True, args.feat_drop))
                nst = len(streams)
                for (xi, pli, ci, use_drop, dp) in streams:
                    if use_drop:
                        set_encoder_dropout(model, dp)
                    with torch.amp.autocast("cuda"):
                        log_s = model(normalize_batch(xi))
                        uns_i = masked_consistency(log_s, pli, ci, bce_px) / nst
                    scaler.scale(uw * uns_i).backward()
                    if use_drop:
                        set_encoder_dropout(model, 0.0)
                    uns_val += uns_i.item()
                    del log_s, uns_i
            scaler.step(opt); scaler.update()
            if ema is not None:
                ema.update(model)
            tot += sup_val + uw * uns_val; sup_tot += sup_val
            uns_tot += uns_val; conf_frac_tot += conf_frac; nb += 1
        sched.step()
        tr_loss = tot / max(1, nb)
        if ep >= max(5, args.epochs // 4) and (ep % 3 == 0 or ep == args.epochs - 1):
            eval_model = ema.shadow if ema is not None else model
            dv, thr, d_all = evaluate(eval_model, vl, device, thresholds)
            hist.append({"epoch": ep, "tr_loss": tr_loss, "sup": sup_tot / max(1, nb),
                         "uns": uns_tot / max(1, nb), "uw": uw,
                         "conf_frac": conf_frac_tot / max(1, nb),
                         "val_dice": dv, "thr": thr, "val_dice_all": d_all})
            flag = ""
            if dv > best["dice"]:
                best = {"dice": dv, "thr": thr, "epoch": ep, "dice_all": d_all}
                sd = (ema.shadow if ema is not None else model).state_dict()
                torch.save({"model_state": sd, "args": vars(args),
                            "threshold": thr, "val_dice": dv, "epoch": ep},
                           os.path.join(args.out, "best.pt"))
                flag = " *BEST*"
            print(f"ep {ep:3d} loss {tr_loss:.4f} sup {sup_tot/max(1,nb):.4f} "
                  f"uns {uns_tot/max(1,nb):.4f} uw {uw:.3f} conf {conf_frac_tot/max(1,nb):.3f} "
                  f"val_dice(valve) {dv:.4f} thr {thr:.2f} all {d_all:.4f}{flag}", flush=True)
        else:
            print(f"ep {ep:3d} loss {tr_loss:.4f} sup {sup_tot/max(1,nb):.4f} "
                  f"uns {uns_tot/max(1,nb):.4f} uw {uw:.3f} conf {conf_frac_tot/max(1,nb):.3f}",
                  flush=True)
    sd = (ema.shadow if ema is not None else model).state_dict()
    torch.save({"model_state": sd, "args": vars(args), "threshold": best["thr"],
                "val_dice": best["dice"], "epoch": args.epochs - 1},
               os.path.join(args.out, "last.pt"))
    json.dump({"best": best, "history": hist}, open(os.path.join(args.out, "history.json"), "w"), indent=2)
    print(f"DONE fold {args.fold} best_val_dice {best['dice']:.4f} @ep{best['epoch']} thr {best['thr']:.2f}")


if __name__ == "__main__":
    main()
