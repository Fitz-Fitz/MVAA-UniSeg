"""Generate deterministic CV splits.
- T1 (27) / T2 (105): 5-fold by case -> nnU-Net splits_final.json in preprocessed dir.
- T3: leave-one-recording-out folds -> 21_t3/folds.json (avoids frame leakage)."""
import os, sys, json, glob, csv, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mvaa_paths import NN_RAW, NN_PRE, DATASET_T1, DATASET_T2, T3_DIR, ensure

SEED = 42


def kfold(cases, k=5, seed=SEED):
    cases = sorted(cases)
    rng = random.Random(seed)
    order = cases[:]
    rng.shuffle(order)
    folds = [order[i::k] for i in range(k)]   # round-robin -> balanced sizes
    splits = []
    for i in range(k):
        val = sorted(folds[i])
        tr = sorted([c for c in cases if c not in set(val)])
        splits.append({"train": tr, "val": val})
    return splits


def nnunet_split(dataset, k=5):
    lab = sorted(glob.glob(os.path.join(NN_RAW, dataset, "labelsTr", "*.nii.gz")))
    cases = [os.path.basename(p).replace(".nii.gz", "") for p in lab]
    splits = kfold(cases, k=k)
    out_dir = os.path.join(NN_PRE, dataset); ensure(out_dir)
    with open(os.path.join(out_dir, "splits_final.json"), "w") as f:
        json.dump(splits, f, indent=2)
    sizes = [(len(s["train"]), len(s["val"])) for s in splits]
    print(f"[{dataset}] {len(cases)} cases, {k}-fold sizes(train,val)={sizes}")


def t3_loro():
    meta = os.path.join(T3_DIR, "labeled_meta.csv")
    rows = list(csv.DictReader(open(meta)))
    recs = sorted(set(r["rec"] for r in rows))
    folds = []
    for r in recs:
        val = sorted([x["stem"] for x in rows if x["rec"] == r])
        tr = sorted([x["stem"] for x in rows if x["rec"] != r])
        val_valve = sorted([x["stem"] for x in rows if x["rec"] == r and x["has_valve"] == "1"])
        folds.append({"val_rec": r, "train": tr, "val": val, "val_valve_only": val_valve})
    with open(os.path.join(T3_DIR, "folds.json"), "w") as f:
        json.dump({"n_folds": len(folds), "folds": folds}, f, indent=2)
    print(f"[T3] LORO folds={len(folds)} recs={recs} "
          f"val sizes={[len(f['val']) for f in folds]} valve_only={[len(f['val_valve_only']) for f in folds]}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "t1"):
        nnunet_split(DATASET_T1)
    if which in ("all", "t2"):
        nnunet_split(DATASET_T2)
    if which in ("all", "t3"):
        t3_loro()
