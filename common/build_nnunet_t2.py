"""Convert Task 2 (3D TEE) into nnU-Net v2 raw format (multiclass {0,1,2}).
105 labeled volumes -> Dataset012_MVAATEE. Stage 20 val volumes for inference."""
import os, sys, json, glob
import numpy as np
import SimpleITK as sitk
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvaa_paths import (NN_RAW, NN_INFER, DATASET_T2, T2_TRAIN, T2_VAL, ensure)


def main():
    ds = os.path.join(NN_RAW, DATASET_T2)
    imgTr, labTr = os.path.join(ds, "imagesTr"), os.path.join(ds, "labelsTr")
    infer_val = os.path.join(NN_INFER, "t2_val")
    ensure(imgTr, labTr, infer_val)

    us = sorted(glob.glob(os.path.join(T2_TRAIN, "*-US.nii.gz")))
    n = 0
    for ip in us:
        cid = os.path.basename(ip).replace("-US.nii.gz", "")        # train_001
        lp = os.path.join(T2_TRAIN, f"{cid}-label.nii.gz")
        assert os.path.exists(lp), f"missing label {lp}"
        im = sitk.ReadImage(ip)
        lb = sitk.ReadImage(lp)
        la = sitk.GetArrayFromImage(lb).astype(np.uint8)            # keep {0,1,2}
        assert set(np.unique(la).tolist()).issubset({0, 1, 2}), f"unexpected labels {cid}"
        lo = sitk.GetImageFromArray(la); lo.CopyInformation(lb)
        case = f"MVAATEE_{cid}"                                     # MVAATEE_train_001
        sitk.WriteImage(im, os.path.join(imgTr, f"{case}_0000.nii.gz"))
        sitk.WriteImage(lo, os.path.join(labTr, f"{case}.nii.gz"))
        n += 1

    nv = 0
    for ip in sorted(glob.glob(os.path.join(T2_VAL, "*-US.nii.gz"))):
        cid = os.path.basename(ip).replace("-US.nii.gz", "")        # val_001
        im = sitk.ReadImage(ip)
        sitk.WriteImage(im, os.path.join(infer_val, f"{cid}_0000.nii.gz"))
        nv += 1

    dj = {
        "channel_names": {"0": "US"},
        "labels": {"background": 0, "anterior": 1, "posterior": 2},
        "numTraining": n,
        "file_ending": ".nii.gz",
    }
    with open(os.path.join(ds, "dataset.json"), "w") as f:
        json.dump(dj, f, indent=2)
    print(f"[T2] wrote {n} training + {nv} val(infer) cases -> {ds}")


if __name__ == "__main__":
    main()
