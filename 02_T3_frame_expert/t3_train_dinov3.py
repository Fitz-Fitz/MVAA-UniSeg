"""L09-v3 — Train one Task-3 LORO fold with the REAL DINOv3-B (+DPT) student.

Drop-in swap of `t3_train_dinov2.py`: identical data pipeline (t3_dataset.MVAAFrameDataset,
good5 leak-free folds, valve id 10, ImageNet norm), loss (BCE+Dice), discriminative LR,
warmup+cosine, grad-clip, grad-ckpt, best.pt/last.pt contract. ONLY the model (DINOv3-B via
t3_dinov3_dpt) and `--enc_mode {full,lora}` are new. Input 512x896 (patch16 -> 32x56 grid).

(Backbone: the DINOv3-B weights via the vendored torch-only arch in dinov3_arch/ plus the
official ungated timm-org checkpoint. See the t3_dinov3_dpt.py header.)
"""
import os, sys, json, argparse, random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvaa_paths import T3_DIR, ensure
from t3_dataset import MVAAFrameDataset, load_stems
from t3_dinov3_dpt import build_dinov3_dpt
from t3_losses_boundary import skel_recall_loss, wnb_loss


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
    pred = (probs > best_thr).float()
    inter = (pred * tgts).sum(dim=(1, 2, 3))
    den = pred.sum(dim=(1, 2, 3)) + tgts.sum(dim=(1, 2, 3))
    d_all = torch.where(den == 0, torch.ones_like(den), 2 * inter / den.clamp(min=1)).mean().item()
    return best_d, best_thr, d_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr_enc", type=float, default=1e-5)
    ap.add_argument("--lr_dec", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--size", type=int, nargs=2, default=[512, 896])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--grad_ckpt", type=int, default=1)
    ap.add_argument("--enc_mode", default="full", choices=["full", "lora"],
                    help="full fine-tune or frozen-encoder+LoRA (V100 memory lever)")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds_json", default=os.path.join(T3_DIR, "folds.json"))
    ap.add_argument("--img_dir", default=os.path.join(T3_DIR, "images"))
    ap.add_argument("--msk_dir", default=os.path.join(T3_DIR, "masks"))
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--init_ckpt", default="", help="warm-start from a fold ckpt (strict) for skel-FT")
    ap.add_argument("--bd_loss", default="", choices=["", "skel", "wnb", "wnb_skel"])
    ap.add_argument("--skel_lambda", type=float, default=0.15)
    ap.add_argument("--bd_band", type=int, default=3)
    args = ap.parse_args()
    set_seed(args.seed)
    ensure(args.out)
    device = "cuda"

    tr_stems, val_stems, val_valve, val_rec = load_stems(args.folds_json, args.fold)
    print(f"fold {args.fold} val_rec={val_rec} | train={len(tr_stems)} val={len(val_stems)} "
          f"val_valve={len(val_valve)} | DINOv3-B+DPT enc_mode={args.enc_mode} size={args.size}", flush=True)
    tr = MVAAFrameDataset(tr_stems, args.img_dir, args.msk_dir, size=args.size, train=True)
    va = MVAAFrameDataset(val_stems, args.img_dir, args.msk_dir, size=args.size, train=False)
    tl = DataLoader(tr, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                    pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    vl = DataLoader(va, batch_size=args.bs, shuffle=False, num_workers=args.workers,
                    pin_memory=True, persistent_workers=args.workers > 0)

    warm = bool(args.init_ckpt)
    model = build_dinov3_dpt(size=tuple(args.size), pretrained=not warm,
                             enc_mode=args.enc_mode, lora_r=args.lora_r,
                             lora_alpha=args.lora_alpha).to(device)
    if warm:
        assert os.path.exists(args.init_ckpt), f"init_ckpt not found: {args.init_ckpt}"
        ck = torch.load(args.init_ckpt, map_location="cpu")
        miss, unexp = model.load_state_dict(ck["model_state"], strict=True)
        print(f"[WARMSTART] loaded {args.init_ckpt} strict (missing={len(miss)} unexpected={len(unexp)})", flush=True)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"[params] trainable={n_tr/1e6:.2f}M / total={n_all/1e6:.2f}M "
          f"(enc_mode={args.enc_mode} n_lora={getattr(model, 'n_lora', 0)})", flush=True)
    if args.bd_loss == "skel":
        print(f"[skel-FT] skel-recall distance loss ON, lambda={args.skel_lambda}", flush=True)
    elif args.bd_loss in ("wnb", "wnb_skel"):
        print(f"[wnb-FT] boundary loss={args.bd_loss} ON, lambda={args.skel_lambda} band={args.bd_band}", flush=True)
    if args.grad_ckpt:
        try:
            model.encoder.set_grad_checkpointing(True)
            print("[grad_ckpt] DINOv3-B encoder gradient-checkpointing ENABLED", flush=True)
        except Exception as e:
            print(f"[grad_ckpt] FAILED ({repr(e)[:120]}); continuing", flush=True)

    opt = torch.optim.AdamW(model.param_groups(args.lr_enc, args.lr_dec, wd=args.wd))
    def lr_lambda(ep):
        if ep < args.warmup:
            return (ep + 1) / max(1, args.warmup)
        import math
        prog = (ep - args.warmup) / max(1, args.epochs - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")
    bce = nn.BCEWithLogitsLoss()
    thresholds = [round(0.2 + 0.05 * i, 2) for i in range(11)]

    def compute_loss(logits, y):
        loss = bce(logits, y) + dice_loss(logits, y)
        if args.bd_loss == "skel":
            loss = loss + args.skel_lambda * skel_recall_loss(logits.float(), y)
        elif args.bd_loss == "wnb":
            loss = loss + args.skel_lambda * wnb_loss(logits.float(), y, band=args.bd_band)
        elif args.bd_loss == "wnb_skel":
            loss = loss + args.skel_lambda * wnb_loss(logits.float(), y, band=args.bd_band) + 0.15 * skel_recall_loss(logits.float(), y)
        return loss

    if args.smoke:
        import time as _time
        model.train()
        it = 0
        losses = []; steps = []
        for x, y, _ in tl:
            torch.cuda.synchronize(); _t0 = _time.time()
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(x)
                loss = compute_loss(logits, y)
            scaler.scale(loss).backward()
            gn = torch.tensor(0.0)
            if args.clip > 0:
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt); scaler.update()
            torch.cuda.synchronize(); steps.append(_time.time() - _t0)
            p = torch.sigmoid(logits)
            mem = torch.cuda.max_memory_allocated() / 1e9
            print(f"[smoke] it {it} loss {loss.item():.4f} gradnorm {float(gn):.3f} "
                  f"logit[min/max]={logits.min().item():.2f}/{logits.max().item():.2f} "
                  f"prob[min/max]={p.min().item():.3f}/{p.max().item():.3f} "
                  f"step {steps[-1]*1000:.0f}ms peakmem={mem:.2f}GB nan={bool(torch.isnan(loss))}", flush=True)
            losses.append(loss.item()); it += 1
            if it >= args.smoke:
                break
        if len(steps) > 4:
            print(f"[smoke] mean_step(skip4)={np.mean(steps[4:])*1000:.0f}ms "
                  f"bd_loss={args.bd_loss or 'none'} lambda={args.skel_lambda} band={args.bd_band}", flush=True)
        dv, thr, d_all = evaluate(model, vl, device, thresholds)
        print(f"[smoke] eval val_dice(valve) {dv:.4f} thr {thr:.2f} all {d_all:.4f}", flush=True)
        ok = (not any(np.isnan(losses))) and losses[-1] < losses[0] + 0.05
        print(f"[smoke] loss_first={losses[0]:.4f} loss_last={losses[-1]:.4f} "
              f"decreased_or_flat={losses[-1] <= losses[0]} SMOKE_{'PASS' if ok else 'CHECK'}", flush=True)
        print("T3_DINOV3_SMOKE_DONE", flush=True)
        return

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
                loss = compute_loss(logits, y)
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
    print(f"DONE fold {args.fold} best_val_dice {best['dice']:.4f} @ep{best['epoch']} thr {best['thr']:.2f}", flush=True)


if __name__ == "__main__":
    main()
