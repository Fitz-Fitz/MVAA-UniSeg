"""Build Task 3 (surgical frames) dataset for an SMP-style 2D pipeline.
For each labeled frame: copy RGB PNG, extract its *_png_Label.tar -> *_Label.nii.gz,
binarize (value 10 == mitral valve) -> mask PNG {0,1}. Record metadata CSV.
Also lists val frames and unlabeled frames."""
import os, sys, glob, tarfile, tempfile, csv
import numpy as np
import SimpleITK as sitk
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvaa_paths import (T3_DIR, T3_TRAIN, T3_VAL, T3_UNLAB, ensure)

VALVE_ID = 10


def read_tar_mask(tar_path):
    """Return uint8 binary mask (H,W) for valve (id==10) from a *_png_Label.tar."""
    with tarfile.open(tar_path) as tf:
        nii = [m for m in tf.getmembers() if m.name.endswith(".nii.gz")]
        if not nii:
            return None
        with tempfile.TemporaryDirectory() as td:
            tf.extract(nii[0], td)
            a = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(td, nii[0].name)))
    a = np.squeeze(a)
    return (a == VALVE_ID).astype(np.uint8)


def main():
    img_dir = os.path.join(T3_DIR, "images")
    msk_dir = os.path.join(T3_DIR, "masks")
    ensure(img_dir, msk_dir)

    rows = []
    recs = sorted([d for d in glob.glob(os.path.join(T3_TRAIN, "*")) if os.path.isdir(d)])
    n_valve = 0
    for rd in recs:
        rec = os.path.basename(rd)
        for png in sorted(glob.glob(os.path.join(rd, "*.png"))):
            if png.endswith("_label_bin.png"):
                continue
            stem = os.path.basename(png)[:-4]
            tar = os.path.join(rd, f"{stem}_png_Label.tar")
            if not os.path.exists(tar):
                continue
            mask = read_tar_mask(tar)
            if mask is None:
                continue
            img = Image.open(png).convert("RGB")
            W, H = img.size
            if mask.shape != (H, W):
                # masks are (720,1280); frames 1280x720 -> consistent. guard anyway.
                mask = np.array(Image.fromarray(mask * 255).resize((W, H), Image.NEAREST)) > 127
                mask = mask.astype(np.uint8)
            img.save(os.path.join(img_dir, f"{stem}.png"))
            Image.fromarray((mask * 255).astype(np.uint8), mode="L").save(
                os.path.join(msk_dir, f"{stem}.png"))
            has = int(mask.sum() > 0)
            n_valve += has
            rows.append({"stem": stem, "rec": rec, "has_valve": has,
                         "valve_px": int(mask.sum()), "H": H, "W": W})

    with open(os.path.join(T3_DIR, "labeled_meta.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stem", "rec", "has_valve", "valve_px", "H", "W"])
        w.writeheader(); w.writerows(rows)

    # val frame inventory (no GT)
    val = sorted(glob.glob(os.path.join(T3_VAL, "*", "*.png")))
    val = [p for p in val if not p.endswith("_label_bin.png")]
    with open(os.path.join(T3_DIR, "val_frames.txt"), "w") as f:
        for p in val:
            rec = os.path.basename(os.path.dirname(p))
            stem = os.path.basename(p)[:-4]
            f.write(f"{rec}\t{stem}\t{p}\n")

    # unlabeled inventory
    unl = sorted(glob.glob(os.path.join(T3_UNLAB, "*", "*.png")))
    with open(os.path.join(T3_DIR, "unlabeled_frames.txt"), "w") as f:
        for p in unl:
            f.write(p + "\n")

    n_rec = len(set(r["rec"] for r in rows))
    print(f"[T3] labeled frames={len(rows)} (valve={n_valve}, empty={len(rows)-n_valve}) "
          f"across {n_rec} recordings; val={len(val)}; unlabeled={len(unl)} -> {T3_DIR}")


if __name__ == "__main__":
    main()
