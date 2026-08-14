"""Ensemble-predict the 1379 unlabeled Task-3 frames; save per-frame stats + largest-CC masks
for later pseudo-label selection (valve-presence gating)."""
import os, sys, argparse, csv
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvaa_paths import T3_DIR, PSEUDO, ensure
from t3_dataset import IMAGENET_MEAN, IMAGENET_STD
from t3_infer import load_models, predict_prob, postproc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--frames_list", default=os.path.join(T3_DIR, "unlabeled_frames.txt"))
    ap.add_argument("--out_mask_dir", default=os.path.join(PSEUDO, "t3_masks"))
    ap.add_argument("--csv", default=os.path.join(PSEUDO, "t3_stats.csv"))
    ap.add_argument("--tta", type=int, default=1)
    ap.add_argument("--threshold", type=float, default=-1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    device = "cuda"
    models, thrs, size = load_models(args.ckpts, device)
    thr = args.threshold if args.threshold >= 0 else float(np.mean(thrs))
    H, W = size
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1).to(device)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1).to(device)
    ensure(args.out_mask_dir, os.path.dirname(args.csv))
    paths = [l.strip() for l in open(args.frames_list) if l.strip()]
    if args.limit:
        paths = paths[:args.limit]
    print(f"predicting {len(paths)} unlabeled frames | {len(models)} models | thr={thr:.3f} size={size}", flush=True)
    rows = []
    for i, p in enumerate(paths):
        stem = os.path.basename(p)[:-4]
        rec = os.path.basename(os.path.dirname(p))
        img = Image.open(p).convert("RGB"); ow, oh = img.size
        x = torch.from_numpy(np.asarray(img, np.float32).transpose(2, 0, 1) / 255.0)[None].to(device)
        x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        prob = predict_prob(models, x, bool(args.tta))
        prob = F.interpolate(prob, size=(oh, ow), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        mask = (prob > thr).astype(np.uint8)
        lc = postproc(mask, largest_cc=True, fill=True, min_area=0)
        area = int(lc.sum()); maxp = float(prob.max())
        mregion = float(prob[lc > 0].mean()) if area > 0 else 0.0
        ccfrac = float(lc.sum()) / max(1, int(mask.sum()))
        Image.fromarray((lc * 255).astype(np.uint8), "L").save(os.path.join(args.out_mask_dir, f"{stem}.png"))
        rows.append([stem, rec, p, f"{maxp:.4f}", area, f"{mregion:.4f}", f"{ccfrac:.4f}"])
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(paths)}", flush=True)
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stem", "rec", "path", "max_prob", "area", "mean_region_prob", "cc_frac"])
        w.writerows(rows)
    npos = sum(1 for r in rows if r[4] > 0)
    print(f"wrote stats -> {args.csv}; masks -> {args.out_mask_dir}; frames-with-fg={npos}/{len(rows)}")


if __name__ == "__main__":
    main()
