"""
STAGE 1 -- VolumeFusion (VolF) pretraining of an nnU-Net-loadable PlainConvUNet (encoder+decoder)
for the T1 (cardiac-CT) ablation arm.

  python mt_volf_train.py --out <dir> [--epochs 400] [--K 4] [--r 0.7] ...

Pretrains the SHARED D011-geometry real PlainConvUNet (mt_volf_model.VolFNet, C=K+1 head) by
the VolF pseudo-segmentation pretext on the 845 PSEUDO (unlabeled) + 27 MVAACT (labeled) IMAGE
crops from Dataset013_MVAACT_PL/nnUNetPlans_3d_fullres. IMAGES ONLY -- the loader never opens
any `_seg.b2nd`; the pretext target Y=K*alpha is built from the two fused images, so NO valve
target enters pretraining (leak-proof; including a labeled case's image does not leak its label).

LEAK CONTROL: by default the 6 Dataset011 fold-0 VAL cases are EXCLUDED from the pretrain image
pool (--keep_fold0_val 0). The net is pretrained ONCE and reused, identical, across all CV folds.

ARTIFACTS (the two STAGE-2 consumes -> strict-loaded into DA5 network.encoder + .decoder body):
  encoder.pt  = net.net.encoder.state_dict()                       (96 keys)
  decoder.pt  = net.net.decoder.state_dict() MINUS seg_layers.* and the redundant encoder.* ref
                (= decoder.stages.* + decoder.transpconvs.*; the transferable decoder body)
Also full model.pt + metrics.json (incl the exact image-key list pretrained on, for the audit).
"""
import os, sys, json, argparse, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mt_volf_model import build_volf, _patch_size, decoder_transfer_state_dict, VOLF_K  # noqa
from mt_volf_data import VolFPairDataset, InfinitePairSampler, list_image_keys  # noqa

ROOT = os.environ.get("MVAA_ROOT", "/path/to/mvaa_root")
PL_FOLDER = f"{ROOT}/20_nnunet/preprocessed/Dataset013_MVAACT_PL/nnUNetPlans_3d_fullres"
D011_SPLITS = f"{ROOT}/20_nnunet/preprocessed/Dataset011_MVAACT/splits_final.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--steps_per_epoch", type=int, default=125)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--weight_decay", type=float, default=3e-5)
    ap.add_argument("--K", type=int, default=VOLF_K, help="non-zero fusion classes (paper 4)")
    ap.add_argument("--r", type=float, default=0.7, help="foreground ratio (paper 0.7)")
    ap.add_argument("--block_min", type=int, nargs=3, default=[4, 8, 8])
    ap.add_argument("--block_max", type=int, nargs=3, default=[16, 32, 32])
    ap.add_argument("--keep_fold0_val", type=int, default=0,
                    help="0 = EXCLUDE the 6 D011 fold-0 val cases (default, strict-gate clean); "
                         "1 = include all 872 images (still label-free)")
    ap.add_argument("--val_every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda"
    assert torch.cuda.is_available(), "VolF pretrain must run on a GPU node"
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    patch = _patch_size()

    # ---- IMAGES-ONLY pretrain pool (leak audit lives here) ----
    excl = []
    if not args.keep_fold0_val:
        excl = list(json.load(open(D011_SPLITS))[0]["val"])   # the 6 fold-0 val cases
    keys = list_image_keys(PL_FOLDER, excl_keys=excl)
    n_pseudo = sum(1 for k in keys if k.startswith("PSEUDO"))
    n_mvaact = sum(1 for k in keys if k.startswith("MVAACT"))
    print(f"=== STAGE1 VolF pretrain patch={patch} epochs={args.epochs} K={args.K} r={args.r} "
          f"block=[{args.block_min}..{args.block_max}] node={os.uname().nodename} {time.ctime()}", flush=True)
    print(f"=== IMAGES-ONLY pool: {len(keys)} crops (PSEUDO/unlabeled {n_pseudo} + MVAACT/labeled "
          f"{n_mvaact}); excluded fold0-val={excl}", flush=True)
    assert n_pseudo >= 800, f"expected ~845 unlabeled PSEUDO image crops, got {n_pseudo}"

    ds = VolFPairDataset(PL_FOLDER, keys, patch=patch, train=True, seed=args.seed)
    sampler = InfinitePairSampler(ds, args.batch_size, seed=args.seed)

    model = build_volf(K=args.K, r=args.r,
                       block_min=tuple(args.block_min), block_max=tuple(args.block_max)).to(device)
    enc_keys = len(model.net.encoder.state_dict())
    dec_body_keys = len(decoder_transfer_state_dict(model.net))
    print(f"=== net encoder keys={enc_keys} (-> DA5 network.encoder); "
          f"decoder-transfer keys={dec_body_keys} (-> DA5 network.decoder body); "
          f"pretext C={model.C} classes", flush=True)

    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.99,
                          weight_decay=args.weight_decay, nesterov=True)
    total_steps = args.epochs * args.steps_per_epoch
    scaler = torch.cuda.amp.GradScaler()

    metrics = {"arch": "volf_d011geom_full_unet", "args": vars(args), "pretrain_patch": list(patch),
               "K": args.K, "C": model.C, "r": args.r,
               "n_pool": len(keys), "n_pseudo": n_pseudo, "n_mvaact": n_mvaact,
               "excluded_fold0_val": excl, "enc_keys": enc_keys, "dec_body_keys": dec_body_keys,
               "pretrain_keys": keys, "epochs": []}

    def save_artifacts(ep):
        torch.save(model.net.encoder.state_dict(), os.path.join(args.out, "encoder.pt"))
        torch.save(decoder_transfer_state_dict(model.net), os.path.join(args.out, "decoder.pt"))
        torch.save({"model": model.state_dict(), "epoch": ep}, os.path.join(args.out, "model.pt"))

    step = 0
    t_start = time.time()
    for ep in range(args.epochs):
        model.train()
        ep_loss = []
        t_ep = time.time()
        for _ in range(args.steps_per_epoch):
            lr = args.lr * (1 - step / total_steps) ** 0.9
            for grp in opt.param_groups:
                grp["lr"] = lr
            fg, bg = sampler.batch()
            fg = fg.to(device); bg = bg.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                logits, Y = model(fg, bg)
                loss = model.loss(logits, Y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
            scaler.step(opt); scaler.update()
            ep_loss.append(float(loss.detach()))
            step += 1

        rec = {"epoch": ep, "lr": lr, "loss": float(np.mean(ep_loss)),
               "sec": round(time.time() - t_ep, 1)}
        if ((ep + 1) % args.val_every == 0) or (ep == args.epochs - 1):
            save_artifacts(ep)            # checkpoint every val -> a crash still leaves encoder/decoder
        metrics["epochs"].append(rec)
        json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
        print(f"[VolF] ep {ep} loss={rec['loss']:.5f} lr={rec['lr']:.5f} sec={rec['sec']}", flush=True)

    save_artifacts(args.epochs - 1)
    metrics["total_min"] = round((time.time() - t_start) / 60, 1)
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), indent=1)
    enc_path = os.path.join(args.out, "encoder.pt"); dec_path = os.path.join(args.out, "decoder.pt")
    print(f"[VolF] DONE encoder={enc_path} keys={len(torch.load(enc_path, map_location='cpu'))} "
          f"decoder={dec_path} keys={len(torch.load(dec_path, map_location='cpu'))} "
          f"total_min={metrics['total_min']}", flush=True)


if __name__ == "__main__":
    main()
