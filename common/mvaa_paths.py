"""Central paths and dataset names for the MVAA challenge pipeline.

Every training / inference entry point resolves its data and working directories from a single
root. Set $MVAA_ROOT to the directory that holds `00_data/` (the challenge data you downloaded
yourself) and the working directories listed below; the same code then runs unchanged on any
host or filesystem. No challenge data is distributed with this repository."""
import os

REMOTE_ROOT = os.environ.get("MVAA_ROOT", "/path/to/mvaa_root")

# ---- raw challenge data ----
DATA = f"{REMOTE_ROOT}/00_data"
REF = f"{DATA}/reference_data"
T1_LAB_IMG = f"{REF}/t1_ct/train/labeled/images"     # 0001.nii.gz ...
T1_LAB_LAB = f"{REF}/t1_ct/train/labeled/labels"     # 0001-seg.nii.gz ...
T1_UNLAB = f"{REF}/t1_ct/train/unlabeled"            # 1040 .nii.gz
T1_VAL = f"{REF}/t1_ct/val/images"                  # 0001..0030 .nii.gz
T2_TRAIN = f"{REF}/t2_tee/train"                     # train_XXX-US.nii.gz + -label.nii.gz
T2_VAL = f"{REF}/t2_tee/val/images"                 # val_XXX-US.nii.gz
T3_TRAIN = f"{REF}/t3_vid/train"                     # REC*/ png + *_png_Label.tar
T3_VAL = f"{REF}/t3_vid/val/images"                 # REC*/ png (48 frames)
T3_UNLAB = f"{DATA}/images"                          # 46 REC dirs of png (1379 unlabeled)

# ---- working dirs (created by pipeline) ----
NN_RAW = f"{REMOTE_ROOT}/20_nnunet/raw"
NN_PRE = f"{REMOTE_ROOT}/20_nnunet/preprocessed"
NN_RES = f"{REMOTE_ROOT}/20_nnunet/results"
NN_INFER = f"{REMOTE_ROOT}/20_nnunet/infer"          # val inputs renamed _0000 for prediction
T3_DIR = f"{REMOTE_ROOT}/21_t3"                      # SMP-style frames/masks dataset
PSEUDO = f"{REMOTE_ROOT}/30_pseudo"                  # SSL pseudo-labels
SUBM = f"{REMOTE_ROOT}/40_submissions"              # generated submission zips + ledger
CV = f"{REMOTE_ROOT}/50_cv"                          # CV predictions + metric tables

DATASET_T1 = "Dataset011_MVAACT"
DATASET_T2 = "Dataset012_MVAATEE"
DATASET_T3 = "Dataset013_MVAAVID"   # nnU-Net 2d (optional comparison)

T1_ID, T2_ID, T3_ID = 11, 12, 13


def ensure(*dirs):
    for d in dirs:
        os.makedirs(d, exist_ok=True)
