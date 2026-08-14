"""Convert Task 1 (Cardiac CT) into nnU-Net v2 raw format (binary segmentation).
27 labeled volumes -> Dataset011_MVAACT. Also stage 30 val volumes for inference."""
import os, sys, json, glob
import numpy as np
import SimpleITK as sitk
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvaa_paths import (NN_RAW, NN_INFER, DATASET_T1, T1_LAB_IMG, T1_LAB_LAB, T1_VAL, ensure)


def main():
    ds = os.path.join(NN_RAW, DATASET_T1)
    imgTr, labTr = os.path.join(ds, "imagesTr"), os.path.join(ds, "labelsTr")
    infer_val = os.path.join(NN_INFER, "t1_val")
    ensure(imgTr, labTr, infer_val)

    imgs = sorted(glob.glob(os.path.join(T1_LAB_IMG, "*.nii.gz")))
    n = 0
    for ip in imgs:
        cid = os.path.basename(ip).replace(".nii.gz", "")          # 0001
        lp = os.path.join(T1_LAB_LAB, f"{cid}-seg.nii.gz")
        assert os.path.exists(lp), f"missing label {lp}"
        im = sitk.Cast(sitk.ReadImage(ip), sitk.sitkFloat32)
        lb = sitk.ReadImage(lp)
        la = (sitk.GetArrayFromImage(lb) > 0.5).astype(np.uint8)   # binarize {0,1}
        lo = sitk.GetImageFromArray(la); lo.CopyInformation(lb)
        case = f"MVAACT_{cid}"
        sitk.WriteImage(im, os.path.join(imgTr, f"{case}_0000.nii.gz"))
        sitk.WriteImage(lo, os.path.join(labTr, f"{case}.nii.gz"))
        # sanity: geometry match
        assert sitk.GetArrayFromImage(im).shape == la.shape, f"shape mismatch {cid}"
        n += 1

    nv = 0
    for ip in sorted(glob.glob(os.path.join(T1_VAL, "*.nii.gz"))):
        cid = os.path.basename(ip).replace(".nii.gz", "")          # 0001..0030
        im = sitk.Cast(sitk.ReadImage(ip), sitk.sitkFloat32)
        sitk.WriteImage(im, os.path.join(infer_val, f"{cid}_0000.nii.gz"))
        nv += 1

    dj = {
        "channel_names": {"0": "CT"},
        "labels": {"background": 0, "valve": 1},
        "numTraining": n,
        "file_ending": ".nii.gz",
    }
    with open(os.path.join(ds, "dataset.json"), "w") as f:
        json.dump(dj, f, indent=2)
    print(f"[T1] wrote {n} training + {nv} val(infer) cases -> {ds}")


if __name__ == "__main__":
    main()
