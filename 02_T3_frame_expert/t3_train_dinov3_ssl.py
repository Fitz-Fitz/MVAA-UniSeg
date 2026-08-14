"""T3 SEMI-SUP FT of the REAL DINOv3-B(+DPT) student — UniMatch-lite EMA (SUP-leg recipe).

WHAT: make the DINOv3 line SYMMETRIC with the DINOv2-SSL leg.
The blend's strongest member (l09_dinov2_ssl_ema) is NOT supervised-only — it is trained with the
UniMatch/FixMatch weak->strong consistency SSL loop + an EMA-0.99 teacher on the 1379 unlabeled
surgical frames. The supervised-only DINOv3 FT (t3_train_dinov3.py) was MISSING this validated-
effective setting. This trainer grafts that EXACT semi-sup loop (verbatim from t3_train_dinov2_ssl.py)
onto the REAL DINOv3-B(+DPT) backbone so we can test {on-domain-adapted, off-the-shelf} DINOv3-B
UNDER that same recipe.

BACKBONE: always the REAL DINOv3-B (patch16, 12-block, 512x896) via t3_dinov3_dpt.build_dinov3_dpt.
  Which weights initialize it is controlled by env DINOV3_CKPT_OVERRIDE (read at import by
  t3_dinov3_dpt._resolve_ckpt): set it to t3_work/runs/ssl_pretrain/adapt_lr3e5/adapted_backbone.pth
  for the ON-DOMAIN-ADAPTED arm, or leave it unset for the OFF-THE-SHELF LVD arm (the apples-to-
  apples baseline isolating the on-domain-backbone effect). The adapted backbone is BYTE-FROZEN /
  read-only — this trainer only READS it as the FT init.

RECIPE (match the DINOv2-SSL member exactly): --ema 0.99 --unsup_w 0.5 --conf_thr 0.7 --max_unlab 900
  --unimatch 1 --mu 1 --epochs 160, weak->strong (CutMix + strong photometric + 2nd strong view),
  supervised BCE+Dice, masked consistency on confident pixels, unsup weight ramp. 512x896. Leak-safe:
  the 1379 unlabeled recordings are disjoint from the 6 LORO val recordings (asserted per fold).
  Saves best.pt (best valve Dice + tuned thr) + last.pt — SAME 288-key DINOv3 DPT model_state so the
  DINOv3-native skel-FT (t3_train_dinov3.py --init_ckpt --bd_loss skel) and blend eval load it strict.

This is a DINOv3-only trainer (separate file) to avoid ANY collision with the parallel DINOv2-SSL
work that depends on t3_train_dinov2_ssl.py.
"""
import os, sys, json, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvaa_paths import T3_DIR, ensure
from t3_dataset import MVAAFrameDataset, load_stems
from t3_dataset_uni import (UnlabeledWeakDataset, cutmix, strong_photometric,
                            normalize_batch, load_unlabeled_stems)
from t3_dinov3_dpt import build_dinov3_dpt   # REAL DINOv3-B (patch16, 512x896); honors DINOV3_CKPT_OVERRIDE

# pre-consolidation -> consolidated tree remap for the unlabeled-frame CSV paths
OLD_PREFIX = "/path/to/legacy_root/00_data/images"
NEW_PREFIX = "/path/to/mvaa_root/00_data/images"


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(2, 3)) + eps
    den = (p + target).sum(dim=(2, 3)) + eps
    return (1 - num / den).mean()


def masked_consistency(logits, pl, conf, bce_fn):
    """Consistency loss on confident pixels only (verbatim from t3_train_dinov2_ssl.py).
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


def remapped_unlab(stats_csv, gate, max_n):
    paths = load_unlabeled_stems(stats_csv, gate=gate, max_n=max_n)
    out = []
    for p in paths:
        q = p.replace(OLD_PREFIX, NEW_PREFIX)
        out.append(q)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--bs", type=int, default=4, help="labeled batch size (DINOv3-B patch16 512x896)")
    ap.add_argument("--mu", type=float, default=1.0, help="unlabeled:labeled batch ratio")
    ap.add_argument("--lr_enc", type=float, default=1e-5)
    ap.add_argument("--lr_dec", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--size", type=int, nargs=2, default=[512, 896])   # patch16 -> 32x56 grid
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--grad_ckpt", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds_json", default=os.path.join(T3_DIR, "folds.json"))
    ap.add_argument("--img_dir", default=os.path.join(T3_DIR, "images"))
    ap.add_argument("--msk_dir", default=os.path.join(T3_DIR, "masks"))
    ap.add_argument("--smoke", type=int, default=0)
    # SSL knobs (match l09_dinov2_ssl_ema — the SUP leg)
    ap.add_argument("--stats_csv", default="/path/to/mvaa_root/t3_work/pseudo/t3_stats.csv")
    ap.add_argument("--gate", default="valve", choices=["valve", "all"])
    ap.add_argument("--max_unlab", type=int, default=900)
    ap.add_argument("--conf_thr", type=float, default=0.7, help="pixel confidence threshold tau")
    ap.add_argument("--unsup_w", type=float, default=0.5)
    ap.add_argument("--rampup", type=int, default=40)
    ap.add_argument("--warmup_sup", type=int, default=10, help="supervised-only warmup epochs")
    ap.add_argument("--unimatch", type=int, default=1, help="1=dual strong views (UniMatch-lite)")
    ap.add_argument("--cutmix_p", type=float, default=0.5)
    ap.add_argument("--ema", type=float, default=0.99,
                    help="EMA teacher decay (0.99 = the SUP-leg recipe; 0=online-student teacher)")
    ap.add_argument("--enc_mode", default="full", choices=["full", "lora"])
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    args = ap.parse_args()
    set_seed(args.seed)
    ensure(args.out)
    device = "cuda"

    tr_stems, val_stems, val_valve, val_rec = load_stems(args.folds_json, args.fold)
    unlab_paths = remapped_unlab(args.stats_csv, args.gate, args.max_unlab)
    n_missing = sum(1 for p in unlab_paths if not os.path.exists(p))
    assert n_missing == 0, f"{n_missing}/{len(unlab_paths)} unlabeled frames missing after remap"
    # leak assert: no unlabeled path belongs to this fold's held-out recording
    assert not any(("/" + val_rec + "/") in p or os.path.basename(p).startswith(val_rec)
                   for p in unlab_paths), f"LEAK: unlab contains {val_rec}"
    ckpt_env = os.environ.get("DINOV3_CKPT_OVERRIDE", "").strip()
    print(f"fold {args.fold} val_rec={val_rec} | labeled_train={len(tr_stems)} val={len(val_stems)} "
          f"val_valve={len(val_valve)} | unlabeled(gated,remapped)={len(unlab_paths)} miss={n_missing} | "
          f"REAL-DINOv3-B+DPT size={args.size} | unimatch={args.unimatch} conf_thr={args.conf_thr} "
          f"unsup_w={args.unsup_w} rampup={args.rampup} warmup_sup={args.warmup_sup} mu={args.mu} ema={args.ema} | "
          f"backbone_init={'ADAPTED:'+os.path.basename(os.path.dirname(ckpt_env)) if ckpt_env else 'OFF-THE-SHELF (LVD)'}",
          flush=True)

    tr = MVAAFrameDataset(tr_stems, args.img_dir, args.msk_dir, size=args.size, train=True)
    va = MVAAFrameDataset(val_stems, args.img_dir, args.msk_dir, size=args.size, train=False)
    ul = UnlabeledWeakDataset(unlab_paths, args.img_dir, size=args.size)
    tl = DataLoader(tr, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                    pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    vl = DataLoader(va, batch_size=args.bs, shuffle=False, num_workers=max(2, args.workers // 2),
                    pin_memory=True, persistent_workers=args.workers > 0)
    ubs = max(1, int(round(args.bs * args.mu)))
    ulw = DataLoader(ul, batch_size=ubs, shuffle=True, num_workers=args.workers,
                     pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)

    # REAL DINOv3-B(+DPT); build_dinov3_dpt(pretrained=True) loads DINOV3_CKPT (= override adapted
    # backbone if DINOV3_CKPT_OVERRIDE set, else the LVD off-the-shelf file).
    model = build_dinov3_dpt(size=tuple(args.size), pretrained=True,
                             enc_mode=args.enc_mode, lora_r=args.lora_r,
                             lora_alpha=args.lora_alpha).to(device)
    print(f"[backbone] REAL DINOv3-B+DPT (patch16 512x896, enc_mode={args.enc_mode}) — semi-sup UniMatch-lite EMA",
          flush=True)
    if args.grad_ckpt:
        try:
            model.encoder.set_grad_checkpointing(True)
            print("[grad_ckpt] DINOv3 encoder gradient-checkpointing ENABLED", flush=True)
        except Exception as e:
            print(f"[grad_ckpt] FAILED ({repr(e)[:120]}); continuing", flush=True)

    opt = torch.optim.AdamW(model.param_groups(args.lr_enc, args.lr_dec, wd=args.wd))

    # EMA teacher: slow copy of the student generating the pseudo-labels.
    ema_model = None
    if args.ema and args.ema > 0:
        import copy
        ema_model = copy.deepcopy(model)
        for p in ema_model.parameters():
            p.requires_grad_(False)
        ema_model.eval()
        print(f"[ema] EMA teacher ENABLED decay={args.ema}", flush=True)

    @torch.no_grad()
    def ema_update(decay):
        for pe, pm in zip(ema_model.parameters(), model.parameters()):
            pe.mul_(decay).add_(pm.detach(), alpha=1.0 - decay)
        for be, bm in zip(ema_model.buffers(), model.buffers()):
            be.copy_(bm)

    def lr_lambda(ep):
        if ep < args.warmup:
            return (ep + 1) / max(1, args.warmup)
        import math
        prog = (ep - args.warmup) / max(1, args.epochs - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")
    bce = nn.BCEWithLogitsLoss()
    bce_px = nn.BCEWithLogitsLoss(reduction="none")
    thresholds = [round(0.2 + 0.05 * i, 2) for i in range(11)]

    def unsup_weight(ep):
        if ep < args.warmup_sup:
            return 0.0
        t = (ep - args.warmup_sup) / max(1, args.rampup)
        t = min(1.0, max(0.0, t))
        return args.unsup_w * float(np.exp(-5.0 * (1.0 - t) ** 2))

    def run_epoch(ep, max_iters=0):
        model.train()
        uw = unsup_weight(ep)
        ul_iter = iter(ulw)
        tot, sup_tot, uns_tot, conf_frac_tot, nb = 0.0, 0.0, 0.0, 0.0, 0
        last_gn = 0.0
        for bi, (x, y, _) in enumerate(tl):
            if max_iters and bi >= max_iters:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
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
                if ema_model is not None:
                    with torch.no_grad(), torch.amp.autocast("cuda"):
                        pt = torch.sigmoid(ema_model(normalize_batch(xw))).float()
                else:
                    was_training = model.training
                    model.eval()
                    with torch.no_grad(), torch.amp.autocast("cuda"):
                        pt = torch.sigmoid(model(normalize_batch(xw))).float()
                    if was_training:
                        model.train()
                pl = (pt > 0.5).float()
                conf = ((pt >= args.conf_thr) | (pt <= 1 - args.conf_thr)).float()
                conf_frac = conf.mean().item()
                xs, pls, confs = cutmix(xw, pl, conf, p=args.cutmix_p)
                xs = strong_photometric(xs)
                streams = [(xs, pls, confs)]
                if args.unimatch:
                    streams.append((strong_photometric(xw.clone()), pl, conf))
                nst = len(streams)
                for (xi, pli, ci) in streams:
                    with torch.amp.autocast("cuda"):
                        log_s = model(normalize_batch(xi))
                        uns_i = masked_consistency(log_s, pli, ci, bce_px) / nst
                    scaler.scale(uw * uns_i).backward()
                    uns_val += uns_i.item()
                    del log_s, uns_i
            if args.clip > 0:
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
                last_gn = float(gn)
            scaler.step(opt); scaler.update()
            if ema_model is not None:
                ema_update(args.ema)
            tot += sup_val + uw * uns_val; sup_tot += sup_val
            uns_tot += uns_val; conf_frac_tot += conf_frac; nb += 1
        return (tot / max(1, nb), sup_tot / max(1, nb), uns_tot / max(1, nb),
                conf_frac_tot / max(1, nb), uw, last_gn)

    if args.smoke:
        args_warmup_sup_bak = args.warmup_sup
        args.warmup_sup = 0
        losses = []
        model.train()
        uw = args.unsup_w
        ul_iter = iter(ulw)
        for it in range(args.smoke):
            x, y, _ = next(iter(tl))
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(x); sup = bce(logits, y) + dice_loss(logits, y)
            scaler.scale(sup).backward(); sup_val = sup.item(); del logits, sup
            try:
                xw, _ = next(ul_iter)
            except StopIteration:
                ul_iter = iter(ulw); xw, _ = next(ul_iter)
            xw = xw.to(device)
            if ema_model is not None:
                with torch.no_grad(), torch.amp.autocast("cuda"):
                    pt = torch.sigmoid(ema_model(normalize_batch(xw))).float()
            else:
                model.eval()
                with torch.no_grad(), torch.amp.autocast("cuda"):
                    pt = torch.sigmoid(model(normalize_batch(xw))).float()
                model.train()
            pl = (pt > 0.5).float()
            conf = ((pt >= args.conf_thr) | (pt <= 1 - args.conf_thr)).float()
            xs, pls, confs = cutmix(xw, pl, conf, p=args.cutmix_p)
            xs = strong_photometric(xs)
            streams = [(xs, pls, confs)]
            if args.unimatch:
                streams.append((strong_photometric(xw.clone()), pl, conf))
            nst = len(streams); uns_val = 0.0
            for (xi, pli, ci) in streams:
                with torch.amp.autocast("cuda"):
                    log_s = model(normalize_batch(xi)); uns_i = masked_consistency(log_s, pli, ci, bce_px) / nst
                scaler.scale(uw * uns_i).backward(); uns_val += uns_i.item(); del log_s, uns_i
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt); scaler.update()
            if ema_model is not None:
                ema_update(args.ema)
            tl_loss = sup_val + uw * uns_val
            std_feat = 0.0
            print(f"[smoke] it {it} loss {tl_loss:.4f} sup {sup_val:.4f} uns {uns_val:.4f} "
                  f"conf {conf.mean().item():.3f} gradnorm {float(gn):.3f} nan={bool(np.isnan(tl_loss))}",
                  flush=True)
            losses.append(tl_loss)
        args.warmup_sup = args_warmup_sup_bak
        ok = (not any(np.isnan(losses))) and all(l > 0 for l in losses)
        print(f"[smoke] loss_first={losses[0]:.4f} loss_last={losses[-1]:.4f} "
              f"unlab_flows={all(l>0 for l in losses)} SMOKE_{'PASS' if ok else 'CHECK'}", flush=True)
        print("T3_DINOV3_SSL_FT_SMOKE_DONE", flush=True)
        return

    best = {"dice": -1, "thr": 0.5, "epoch": -1}
    hist = []
    for ep in range(args.epochs):
        tr_loss, sup_m, uns_m, conf_m, uw, gn = run_epoch(ep)
        sched.step()
        if ep >= max(5, args.epochs // 4) and (ep % 3 == 0 or ep == args.epochs - 1):
            dv, thr, d_all = evaluate(model, vl, device, thresholds)
            hist.append({"epoch": ep, "tr_loss": tr_loss, "sup": sup_m, "uns": uns_m, "uw": uw,
                         "conf_frac": conf_m, "val_dice": dv, "thr": thr, "val_dice_all": d_all})
            flag = ""
            if dv > best["dice"]:
                best = {"dice": dv, "thr": thr, "epoch": ep, "dice_all": d_all}
                torch.save({"model_state": model.state_dict(), "args": vars(args),
                            "threshold": thr, "val_dice": dv, "epoch": ep}, os.path.join(args.out, "best.pt"))
                flag = " *BEST*"
            print(f"ep {ep:3d} loss {tr_loss:.4f} sup {sup_m:.4f} uns {uns_m:.4f} uw {uw:.3f} "
                  f"conf {conf_m:.3f} val_dice(valve) {dv:.4f} thr {thr:.2f} all {d_all:.4f}{flag}", flush=True)
        else:
            print(f"ep {ep:3d} loss {tr_loss:.4f} sup {sup_m:.4f} uns {uns_m:.4f} uw {uw:.3f} "
                  f"conf {conf_m:.3f}", flush=True)
    torch.save({"model_state": model.state_dict(), "args": vars(args),
                "threshold": best["thr"], "val_dice": best["dice"], "epoch": args.epochs - 1},
               os.path.join(args.out, "last.pt"))
    json.dump({"best": best, "history": hist}, open(os.path.join(args.out, "history.json"), "w"), indent=2)
    print(f"DONE fold {args.fold} best_val_dice {best['dice']:.4f} @ep{best['epoch']} thr {best['thr']:.2f}", flush=True)


if __name__ == "__main__":
    main()
