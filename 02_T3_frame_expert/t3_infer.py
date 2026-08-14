"""Task 3 inference: predict frames -> binary PNG (0/255). Supports ensemble of fold
checkpoints, flip-TTA, largest-CC + hole-fill post-processing.
Modes:
  cv   : predict a fold's val frames from img_dir -> out_dir/{stem}.png  (for mvaa_eval)
  dir  : predict every frame under a directory tree -> out_dir/<rel>/{stem}_label_bin.png + json
"""
import os, sys, json, argparse, glob
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvaa_paths import T3_DIR, ensure
from t3_dataset import IMAGENET_MEAN, IMAGENET_STD
from t3_model import build_model

try:
    from scipy import ndimage as ndi
except Exception:
    ndi = None


def load_models(ckpts, device):
    models, thrs, size = [], [], None
    for c in ckpts:
        ck = torch.load(c, map_location="cpu")
        a = ck["args"]
        m = build_model(a["arch"], a["encoder"], encoder_weights=None).to(device)
        m.load_state_dict(ck["model_state"]); m.eval()
        models.append(m); thrs.append(ck.get("threshold", 0.5)); size = tuple(a["size"])
    return models, thrs, size


@torch.no_grad()
def predict_prob(models, img_t, tta):
    acc = None; n = 0
    flips = [None]
    if tta:
        flips += [(3,), (2,), (2, 3)]
    for f in flips:
        x = torch.flip(img_t, dims=f) if f else img_t
        for m in models:
            with torch.amp.autocast("cuda"):
                p = torch.sigmoid(m(x)).float()
            p = torch.flip(p, dims=f) if f else p
            acc = p if acc is None else acc + p; n += 1
    return acc / n


def postproc(mask, largest_cc=True, fill=True, min_area=0, min_comp=0):
    if ndi is None:
        return mask
    if fill:
        mask = ndi.binary_fill_holes(mask).astype(np.uint8)
    # remove connected components smaller than min_comp px (HD safety: drops stray FP specks,
    # keeps all substantial valve regions -> unlike largest_cc which keeps only ONE component)
    if min_comp and mask.sum() > 0:
        lab, num = ndi.label(mask)
        if num > 1:
            sizes = ndi.sum(np.ones_like(lab), lab, range(1, num + 1))
            keep = {i + 1 for i, s in enumerate(sizes) if s >= min_comp}
            if keep:
                mask = np.isin(lab, list(keep)).astype(np.uint8)
            # if ALL comps are below min_comp, keep the largest (don't blank a real-but-small valve)
            else:
                mask = (lab == (int(np.argmax(sizes)) + 1)).astype(np.uint8)
    if largest_cc and mask.sum() > 0:
        lab, num = ndi.label(mask)
        if num > 1:
            sizes = ndi.sum(np.ones_like(lab), lab, range(1, num + 1))
            keep = np.argmax(sizes) + 1
            mask = (lab == keep).astype(np.uint8)
    if min_area and 0 < mask.sum() < min_area:
        mask = np.zeros_like(mask)
    return mask


def run(items, models, thrs, size, out_dir, device, tta, thr, suffix,
        largest_cc, fill, min_area, nested, min_comp=0):
    H, W = size
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1).to(device)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1).to(device)
    records = []
    for it in items:
        img = Image.open(it["path"]).convert("RGB")
        ow, oh = img.size
        x = torch.from_numpy(np.asarray(img, np.float32).transpose(2, 0, 1) / 255.0)[None].to(device)
        x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)
        x = (x - mean) / std
        prob = predict_prob(models, x, tta)
        prob = F.interpolate(prob, size=(oh, ow), mode="bilinear", align_corners=False)[0, 0]
        m = (prob.cpu().numpy() > thr).astype(np.uint8)
        m = postproc(m, largest_cc, fill, min_area, min_comp)
        if nested:
            od = os.path.join(out_dir, it["rec"]); ensure(od)
            fn = f"{it['stem']}{suffix}.png"
            rel = os.path.join(it["rec"], fn)
        else:
            ensure(out_dir); fn = f"{it['stem']}{suffix}.png"; rel = fn
        Image.fromarray((m * 255).astype(np.uint8), "L").save(os.path.join(out_dir, rel))
        records.append({"case_id": it["stem"], "segmentation": rel})
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cv", "dir"], required=True)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tta", type=int, default=1)
    ap.add_argument("--threshold", type=float, default=-1, help="-1 = mean of ckpt thresholds")
    ap.add_argument("--largest_cc", type=int, default=1)
    ap.add_argument("--fill", type=int, default=1)
    ap.add_argument("--min_area", type=int, default=0)
    ap.add_argument("--min_comp", type=int, default=0,
                    help="drop connected components smaller than this many px (HD safety; keeps all "
                         "substantial regions, unlike largest_cc)")
    # cv mode
    ap.add_argument("--folds_json", default=os.path.join(T3_DIR, "folds.json"))
    ap.add_argument("--fold", type=int, default=-1)
    ap.add_argument("--img_dir", default=os.path.join(T3_DIR, "images"))
    # dir mode
    ap.add_argument("--frames_dir", default="")
    ap.add_argument("--json_out", default="")
    args = ap.parse_args()
    device = "cuda"
    models, thrs, size = load_models(args.ckpts, device)
    thr = args.threshold if args.threshold >= 0 else float(np.mean(thrs))
    print(f"loaded {len(models)} model(s) size={size} thr={thr:.3f} tta={args.tta} "
          f"largest_cc={args.largest_cc} fill={args.fill}")

    if args.mode == "cv":
        d = json.load(open(args.folds_json))
        # valve-only frames: matches the held-out set, in which every frame contains the valve
        f = d["folds"][args.fold]
        val = f.get("val_valve_only") or f["val"]
        items = [{"stem": s, "path": os.path.join(args.img_dir, f"{s}.png"), "rec": ""} for s in val]
        recs = run(items, models, thrs, size, args.out_dir, device, bool(args.tta), thr, "",
                   bool(args.largest_cc), bool(args.fill), args.min_area, nested=False,
                   min_comp=args.min_comp)
        print(f"CV fold {args.fold}: wrote {len(recs)} masks -> {args.out_dir}")
    else:
        frames = sorted(glob.glob(os.path.join(args.frames_dir, "*", "*.png")))
        frames = [p for p in frames if not p.endswith("_label_bin.png")]
        items = [{"stem": os.path.basename(p)[:-4],
                  "path": p, "rec": os.path.basename(os.path.dirname(p))} for p in frames]
        recs = run(items, models, thrs, size, args.out_dir, device, bool(args.tta), thr, "_label_bin",
                   bool(args.largest_cc), bool(args.fill), args.min_area, nested=True,
                   min_comp=args.min_comp)
        if args.json_out:
            json.dump({"cases": recs}, open(args.json_out, "w"), indent=2)
        print(f"DIR: wrote {len(recs)} masks -> {args.out_dir}; json={args.json_out}")


if __name__ == "__main__":
    main()
