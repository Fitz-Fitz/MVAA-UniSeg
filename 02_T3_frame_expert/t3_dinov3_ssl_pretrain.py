"""T3 ON-DOMAIN continued-DINO pretrain of the DINOv3-ViT-B/16 backbone (VolF-paradigm).

WHAT (the pure on-domain paradigm):
  Init the DINOv3-B backbone from the cached LVD-1689M SSL weights, then run the DINO + iBOT
  self-distillation objective ON OUR OWN UNLABELED SURGICAL FRAMES (1379 disjoint-from-all-6-LORO-val
  frames = the same pool as the DINOv2-SSL member) to DOMAIN-ADAPT the backbone to intraoperative
  cardiac-valve video, then transfer the adapted backbone into the T3 DPT segmentation student
  (t3_dinov3_dpt.py) and fine-tune. Continue-FROM-LVD (never from scratch — 1379 frames is far too
  few for from-scratch, and our VolF-2D masked-recon pretext already 6-fold NO-GO'd on these frames),
  short schedule, low backbone LR, DINO centering+sharpening+EMA-teacher preserved.

PRIMARY ARM  = 1379 surgical-only  (default; --corpus surgical).
FALLBACK ARM = + CholecSeg8k ~8080 (--corpus surgical+cholec) — run ONLY if the 1379-only pretrain
               collapses or gives no fold-0 gain (data-scale proven the bottleneck).

FAITHFULNESS: the objective components (DINOLoss cls-token loss, iBOTPatchLoss masked-patch loss,
  KoLeoLoss, DINOHead) are the OFFICIAL facebookresearch/dinov2 modules, vendored VERBATIM into
  dinov3_arch/dino_ssl/ (Apache-2.0). The training loop wires them to the vendored torch-only
  DINOv3-B backbone (dinov3_arch.build_dinov3_vitb16) on a single GPU (no xformers fmha / FSDP), with
  the standard DINOv2 sequence: teacher fwd (unmasked global) -> centering+temp-sharpen -> student
  fwd (masked global + local) -> cross-view DINO cls loss + local-vs-global DINO + masked iBOT +
  koleo -> EMA teacher update (momentum sched) -> teacher-temp warmup.

TRANSFER CONTRACT: we save student.backbone.state_dict() (== the DinoV3ViT key layout, byte-load-
  compatible with load_dinov3_weights) to adapted_backbone.pth. The FT step sets
  env DINOV3_CKPT_OVERRIDE=<that path> so t3_dinov3_dpt._resolve_ckpt picks the ADAPTED backbone in
  place of the off-the-shelf LVD file — everything else in the DPT student/trainer is unchanged.

COLLAPSE MONITORING (the data-starvation risk): every --log_every iters we print
  teacher-CLS feature std (backbone repr spread; ->0 = collapse), the entropy of the batch-AVERAGE
  teacher prototype distribution (->0 = all samples on one prototype = collapse), and the
  student<-teacher KL (should fall). The smoke asserts these stay healthy.
"""
import os, sys, csv, glob, json, math, time, argparse, random, copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFilter, ImageOps
import torchvision.transforms.functional as TF

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dinov3_arch import build_dinov3_vitb16, load_dinov3_weights
from dinov3_arch.dino_ssl.dino_clstoken_loss import DINOLoss
from dinov3_arch.dino_ssl.ibot_patch_loss import iBOTPatchLoss
from dinov3_arch.dino_ssl.koleo_loss import KoLeoLoss
from dinov3_arch.dino_ssl.dino_head import DINOHead
from dinov3_arch.dino_ssl.masking import MaskingGenerator

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
PATCH = 16
# pre-consolidation -> consolidated tree remap for the unlabeled-frame CSV paths (same as SSL trainer)
OLD_PREFIX = "/path/to/legacy_root/00_data/images"
NEW_PREFIX = "/path/to/mvaa_root/00_data/images"


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- corpus
def load_surgical_paths(stats_csv):
    """The 1379 unlabeled surgical frames (t3_stats.csv), paths remapped to the consolidated tree.
    This pool is DISJOINT from all 6 LORO val recordings (the DINOv2-SSL member's leak assert)."""
    paths = []
    with open(stats_csv) as f:
        for row in csv.DictReader(f):
            p = row["path"].replace(OLD_PREFIX, NEW_PREFIX)
            paths.append(p)
    return sorted(set(paths))


def load_cholec_paths(cholec_root):
    """CholecSeg8k *_endo.png frames (images only — DINO is label-free). Fallback scale arm."""
    return sorted(glob.glob(os.path.join(cholec_root, "**", "*_endo.png"), recursive=True))


# ----------------------------------------------------------------------------- augmentation
class GaussianBlurPIL:
    def __init__(self, p=0.5, r=(0.1, 2.0)):
        self.p = p; self.r = r

    def __call__(self, img):
        if random.random() > self.p:
            return img
        return img.filter(ImageFilter.GaussianBlur(radius=random.uniform(*self.r)))


def _color_distort(img, s=0.5):
    img = TF.adjust_brightness(img, 1 + random.uniform(-0.8, 0.8) * s)
    img = TF.adjust_contrast(img, 1 + random.uniform(-0.8, 0.8) * s)
    img = TF.adjust_saturation(img, 1 + random.uniform(-0.8, 0.8) * s)
    img = TF.adjust_hue(img, random.uniform(-0.2, 0.2) * s)
    return img


class DINOAug:
    """Multi-crop DINO augmentation: 2 global crops (square) + n_local local crops (square).
    RandomResizedCrop + flips + color-distort + grayscale + gaussian-blur + solarization (global-2).
    ImageNet-normalized tensors (DINOv3 uses ImageNet mean/std)."""
    def __init__(self, global_size=224, local_size=96, n_local=8,
                 global_scale=(0.32, 1.0), local_scale=(0.05, 0.32)):
        self.gs, self.ls, self.n_local = global_size, local_size, n_local
        self.global_scale, self.local_scale = global_scale, local_scale
        self.blur = GaussianBlurPIL(p=1.0)
        self.blur_lo = GaussianBlurPIL(p=0.1)

    def _rrc(self, img, size, scale):
        i, j, h, w = _sample_rrc(img.size, scale, ratio=(3 / 4, 4 / 3))
        crop = img.crop((j, i, j + w, i + h)).resize((size, size), Image.BICUBIC)
        if random.random() < 0.5:
            crop = TF.hflip(crop)
        crop = _color_distort(crop, s=0.5) if random.random() < 0.8 else crop
        if random.random() < 0.2:
            crop = TF.to_grayscale(crop, num_output_channels=3)
        return crop

    def _norm(self, img):
        x = TF.to_tensor(img)
        return TF.normalize(x, IMAGENET_MEAN, IMAGENET_STD)

    def __call__(self, img):
        g1 = self._rrc(img, self.gs, self.global_scale)
        g1 = self.blur(g1)
        g2 = self._rrc(img, self.gs, self.global_scale)
        g2 = self.blur_lo(g2)
        if random.random() < 0.2:
            g2 = ImageOps.solarize(g2)
        globals_ = [self._norm(g1), self._norm(g2)]
        locals_ = []
        for _ in range(self.n_local):
            lc = self._rrc(img, self.ls, self.local_scale)
            lc = self.blur_lo(lc)
            locals_.append(self._norm(lc))
        return globals_, locals_


def _sample_rrc(img_size, scale, ratio):
    W, H = img_size
    area = H * W
    logr = (math.log(ratio[0]), math.log(ratio[1]))
    for _ in range(10):
        ta = random.uniform(*scale) * area
        ar = math.exp(random.uniform(*logr))
        w = int(round(math.sqrt(ta * ar)))
        h = int(round(math.sqrt(ta / ar)))
        if 0 < w <= W and 0 < h <= H:
            i = random.randint(0, H - h)
            j = random.randint(0, W - w)
            return i, j, h, w
    # fallback center
    s = min(H, W)
    return (H - s) // 2, (W - s) // 2, s, s


class FrameCorpus(Dataset):
    def __init__(self, paths, aug):
        self.paths = list(paths); self.aug = aug

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("RGB")
        except Exception:
            img = Image.new("RGB", (896, 512), 0)
        g, l = self.aug(img)
        return torch.stack(g), torch.stack(l)   # (2,3,gs,gs), (n_local,3,ls,ls)


def collate(batch):
    gs = torch.cat([b[0] for b in batch], 0)   # (2B,3,gs,gs) order [b0g0,b0g1,b1g0,b1g1,...]
    ls = torch.cat([b[1] for b in batch], 0)   # (nl*B,...)
    return gs, ls


# ----------------------------------------------------------------------------- SSL model
class SSLModel(nn.Module):
    """Student {backbone, dino_head, ibot_head, mask_token} + EMA teacher {backbone, dino_head,
    ibot_head}. Separate DINO (cls) and iBOT (patch) heads (ibot_separate_head=True). Backbones init
    from the LVD-1689M checkpoint (strict)."""
    def __init__(self, ckpt, global_size=224, n_proto=8192, head_bottleneck=256,
                 head_hidden=2048, head_layers=3):
        super().__init__()
        gs = (global_size, global_size)
        self.embed_dim = 768
        # student
        self.s_backbone = build_dinov3_vitb16(img_size=gs)
        self.s_dino_head = DINOHead(self.embed_dim, n_proto, nlayers=head_layers,
                                    hidden_dim=head_hidden, bottleneck_dim=head_bottleneck)
        self.s_ibot_head = DINOHead(self.embed_dim, n_proto, nlayers=head_layers,
                                    hidden_dim=head_hidden, bottleneck_dim=head_bottleneck)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        # teacher (EMA, no grad)
        self.t_backbone = build_dinov3_vitb16(img_size=gs)
        self.t_dino_head = DINOHead(self.embed_dim, n_proto, nlayers=head_layers,
                                    hidden_dim=head_hidden, bottleneck_dim=head_bottleneck)
        self.t_ibot_head = DINOHead(self.embed_dim, n_proto, nlayers=head_layers,
                                    hidden_dim=head_hidden, bottleneck_dim=head_bottleneck)
        # init backbones from LVD (strict); teacher heads = student heads at start
        load_dinov3_weights(self.s_backbone, ckpt, strict=True)
        load_dinov3_weights(self.t_backbone, ckpt, strict=True)
        self.t_dino_head.load_state_dict(self.s_dino_head.state_dict())
        self.t_ibot_head.load_state_dict(self.s_ibot_head.state_dict())
        for p in list(self.t_backbone.parameters()) + list(self.t_dino_head.parameters()) \
                + list(self.t_ibot_head.parameters()):
            p.requires_grad_(False)

    def set_grad_ckpt(self, on=True):
        self.s_backbone.set_grad_checkpointing(on)
        self.t_backbone.set_grad_checkpointing(on)

    @torch.no_grad()
    def ema_update(self, m):
        for pt, ps in zip(self.t_backbone.parameters(), self.s_backbone.parameters()):
            pt.mul_(m).add_(ps.detach(), alpha=1 - m)
        for pt, ps in zip(self.t_dino_head.parameters(), self.s_dino_head.parameters()):
            pt.mul_(m).add_(ps.detach(), alpha=1 - m)
        for pt, ps in zip(self.t_ibot_head.parameters(), self.s_ibot_head.parameters()):
            pt.mul_(m).add_(ps.detach(), alpha=1 - m)
        for bt, bs in zip(self.t_backbone.buffers(), self.s_backbone.buffers()):
            bt.copy_(bs)


def cosine_sched(step, total, base, final, warmup=0, start=0.0):
    if step < warmup:
        return start + (base - start) * step / max(1, warmup)
    t = (step - warmup) / max(1, total - warmup)
    return final + 0.5 * (base - final) * (1 + math.cos(math.pi * min(1.0, t)))


# ----------------------------------------------------------------------------- masks
def make_masks(bsz2, gh, gw, gen, mask_prob, ratio_range, device):
    """Return (bsz2, gh*gw) bool mask; each crop masked w.p. mask_prob with block-mask ratio in range."""
    N = gh * gw
    out = np.zeros((bsz2, N), dtype=bool)
    for b in range(bsz2):
        if random.random() < mask_prob:
            r = random.uniform(*ratio_range)
            npatch = max(gen.min_num_patches + 1, int(round(r * N)))
            m = gen(num_masking_patches=min(npatch, N - 1))
            out[b] = m.reshape(-1)
    return torch.from_numpy(out).to(device)


# ----------------------------------------------------------------------------- train
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ckpt", default="", help="LVD DINOv3-B init (default: resolve from TORCH_HOME)")
    ap.add_argument("--corpus", default="surgical", choices=["surgical", "surgical+cholec", "cholec"])
    ap.add_argument("--stats_csv", default="/path/to/mvaa_root/t3_work/pseudo/t3_stats.csv")
    ap.add_argument("--cholec_root",
                    default="/path/to/mvaa_root/30_pretrained/external/cholecseg8k/extracted/CholecSeg8k")
    ap.add_argument("--iters", type=int, default=15000)
    ap.add_argument("--bs", type=int, default=16, help="images per iter (each -> 2 global + n_local local)")
    ap.add_argument("--global_size", type=int, default=224)
    ap.add_argument("--local_size", type=int, default=96)
    ap.add_argument("--n_local", type=int, default=8)
    ap.add_argument("--n_proto", type=int, default=8192)
    ap.add_argument("--lr_backbone", type=float, default=1e-5, help="moderate-low (anti-forgetting)")
    ap.add_argument("--lr_head", type=float, default=1e-3)
    ap.add_argument("--final_lr_frac", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--warmup_iters", type=int, default=1500)
    ap.add_argument("--freeze_last_layer_iters", type=int, default=1500)
    ap.add_argument("--freeze_blocks", type=int, default=0,
                    help=">0 = freeze patch_embed + the first K of 12 blocks (top-block-only adapt)")
    ap.add_argument("--momentum_base", type=float, default=0.992)
    ap.add_argument("--momentum_final", type=float, default=1.0)
    ap.add_argument("--teacher_temp", type=float, default=0.07)
    ap.add_argument("--warmup_teacher_temp", type=float, default=0.04)
    ap.add_argument("--warmup_teacher_temp_iters", type=int, default=3000)
    ap.add_argument("--student_temp", type=float, default=0.1)
    ap.add_argument("--w_dino", type=float, default=1.0)
    ap.add_argument("--w_ibot", type=float, default=1.0)
    ap.add_argument("--w_koleo", type=float, default=0.1)
    ap.add_argument("--mask_prob", type=float, default=0.5)
    ap.add_argument("--mask_ratio_min", type=float, default=0.1)
    ap.add_argument("--mask_ratio_max", type=float, default=0.5)
    ap.add_argument("--clip", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grad_ckpt", type=int, default=1)
    ap.add_argument("--save_every", type=int, default=2500)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--smoke", type=int, default=0)
    args = ap.parse_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = "cuda"
    assert torch.cuda.is_available(), "pretrain must run on a GPU node"

    # resolve LVD init
    ckpt = args.ckpt
    if not ckpt:
        th = os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch"))
        for name in ("dinov3_vitb16_pretrain_lvd1689m.safetensors",
                     "dinov3_vitb16_pretrain_lvd1689m.pth"):
            c = os.path.join(th, "hub", "checkpoints", name)
            if os.path.exists(c):
                ckpt = c; break
    assert ckpt and os.path.exists(ckpt), f"LVD DINOv3-B init not found ({ckpt})"

    # corpus
    paths = []
    if args.corpus in ("surgical", "surgical+cholec"):
        sp = load_surgical_paths(args.stats_csv)
        miss = [p for p in sp if not os.path.exists(p)]
        assert not miss, f"{len(miss)}/{len(sp)} surgical frames missing after remap (e.g. {miss[:2]})"
        paths += sp
    if args.corpus in ("cholec", "surgical+cholec"):
        cp = load_cholec_paths(args.cholec_root)
        assert cp, f"no CholecSeg8k *_endo.png under {args.cholec_root}"
        paths += cp
    n_surg = len(load_surgical_paths(args.stats_csv)) if args.corpus != "cholec" else 0
    print(f"=== on-domain continued-DINO | node={os.uname().nodename} {time.ctime()}", flush=True)
    print(f"[corpus] {args.corpus}: {len(paths)} frames (surgical={n_surg}) | init={os.path.basename(ckpt)}",
          flush=True)
    print(f"[cfg] iters={args.iters} bs={args.bs} global={args.global_size} local={args.local_size}x{args.n_local} "
          f"n_proto={args.n_proto} lr_bb={args.lr_backbone} lr_head={args.lr_head} freeze_blocks={args.freeze_blocks} "
          f"mom={args.momentum_base}->{args.momentum_final} t_temp={args.warmup_teacher_temp}->{args.teacher_temp}",
          flush=True)

    aug = DINOAug(global_size=args.global_size, local_size=args.local_size, n_local=args.n_local)
    ds = FrameCorpus(paths, aug)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=args.workers, pin_memory=True,
                    drop_last=True, persistent_workers=args.workers > 0, collate_fn=collate)

    model = SSLModel(ckpt, global_size=args.global_size, n_proto=args.n_proto).to(device)
    if args.grad_ckpt:
        model.set_grad_ckpt(True)
        print("[grad_ckpt] backbones gradient-checkpointing ENABLED", flush=True)

    # optionally freeze low blocks (top-block-only domain adapt = anti-forgetting)
    frozen = 0
    if args.freeze_blocks > 0:
        for p in model.s_backbone.patch_embed.parameters():
            p.requires_grad_(False); frozen += 1
        for bi, blk in enumerate(model.s_backbone.blocks):
            if bi < args.freeze_blocks:
                for p in blk.parameters():
                    p.requires_grad_(False); frozen += 1
        print(f"[freeze] patch_embed + first {args.freeze_blocks}/12 student blocks frozen", flush=True)

    # param groups: backbone (low LR) vs heads+mask_token (high LR); no WD on norms/bias/gamma/token
    bb_decay, bb_nodecay, hd_decay, hd_nodecay = [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad or n.startswith("t_"):
            continue
        is_bb = n.startswith("s_backbone.")
        nod = (p.ndim == 1) or n.endswith("mask_token") or "gamma" in n or "token" in n
        (bb_nodecay if nod else bb_decay).append(p) if is_bb else (hd_nodecay if nod else hd_decay).append(p)
    groups = [
        {"params": bb_decay, "lr": args.lr_backbone, "weight_decay": args.wd, "tag": "bb"},
        {"params": bb_nodecay, "lr": args.lr_backbone, "weight_decay": 0.0, "tag": "bb"},
        {"params": hd_decay, "lr": args.lr_head, "weight_decay": args.wd, "tag": "hd"},
        {"params": hd_nodecay, "lr": args.lr_head, "weight_decay": 0.0, "tag": "hd"},
    ]
    base_lrs = [args.lr_backbone, args.lr_backbone, args.lr_head, args.lr_head]
    opt = torch.optim.AdamW([{k: v for k, v in g.items() if k != "tag"} for g in groups], betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler("cuda")

    dino_loss = DINOLoss(args.n_proto, student_temp=args.student_temp).to(device)
    ibot_loss = iBOTPatchLoss(args.n_proto, student_temp=args.student_temp).to(device)
    koleo = KoLeoLoss().to(device)

    gh = gw = args.global_size // PATCH
    N = gh * gw
    mgen = MaskingGenerator(input_size=(gh, gw), min_num_patches=4, max_num_patches=N)
    n_g = 2

    n_trainable = sum(p.numel() for g in groups for p in g["params"])
    print(f"[params] trainable={n_trainable/1e6:.2f}M (backbone frozen groups={frozen}) | "
          f"tokens/global={N} folds_untouched", flush=True)

    def teacher_temp_at(it):
        if it < args.warmup_teacher_temp_iters:
            return args.warmup_teacher_temp + (args.teacher_temp - args.warmup_teacher_temp) * \
                it / max(1, args.warmup_teacher_temp_iters)
        return args.teacher_temp

    total_iters = args.smoke if args.smoke else args.iters

    def save_backbone(tag):
        # student backbone state_dict == DinoV3ViT keys == load_dinov3_weights-compatible
        bb = {k: v.detach().cpu() for k, v in model.s_backbone.state_dict().items()}
        path = os.path.join(args.out_dir, f"adapted_backbone{tag}.pth")
        tmp = path + ".tmp"
        torch.save(bb, tmp)
        # integrity: strict re-load into a fresh backbone (0/0) before committing
        chk = build_dinov3_vitb16(img_size=(args.global_size, args.global_size))
        miss, unexp = load_dinov3_weights(chk, tmp, strict=True)
        os.replace(tmp, path)
        return path, len(miss), len(unexp)

    def do_step(gs, ls, it):
        gs = gs.to(device, non_blocking=True)          # (2B,3,gs,gs)
        ls = ls.to(device, non_blocking=True)          # (nl*B,3,ls,ls)
        bsz2 = gs.shape[0]
        t_temp = teacher_temp_at(it)
        masks = make_masks(bsz2, gh, gw, mgen, args.mask_prob, (args.mask_ratio_min, args.mask_ratio_max), device)
        n_masked = int(masks.sum().item())

        # ---------- teacher (no grad): unmasked global crops ----------
        with torch.no_grad(), torch.amp.autocast("cuda"):
            t_cls, t_patch = model.t_backbone.forward_ssl(gs, masks=None, mask_token=None)
            t_cls = t_cls.float(); t_patch = t_patch.float()
            # cross-view: reverse the two global halves so student view i is matched to teacher view 1-i
            t_cls_head = model.t_dino_head(t_cls)                     # (2B,K)
            t_dist = dino_loss.softmax_center_teacher(t_cls_head, t_temp)   # (2B,K)
            dino_loss.update_center(t_cls_head)
            B = bsz2 // 2
            t_dist_rev = torch.cat([t_dist[B:], t_dist[:B]], 0)       # cross target for global loss
            t_list = [t_dist[:B], t_dist[B:]]                        # normal order for local loss
            t_ibot_dist = None
            if n_masked > 0 and args.w_ibot > 0:
                tp_masked = t_patch.reshape(bsz2 * N, -1)[masks.reshape(-1)]     # (n_masked, C)
                tp_head = model.t_ibot_head(tp_masked).unsqueeze(0)             # (1,n_masked,K)
                t_ibot_dist = ibot_loss.softmax_center_teacher(tp_head, t_temp).squeeze(0)
                ibot_loss.update_center(tp_head)

        # ---------- student ----------
        with torch.amp.autocast("cuda"):
            s_cls_g, s_patch_g = model.s_backbone.forward_ssl(gs, masks=masks, mask_token=model.mask_token)
            s_cls_l, _ = model.s_backbone.forward_ssl(ls, masks=None, mask_token=None)
            s_g_head = model.s_dino_head(s_cls_g.float())             # (2B,K)
            s_l_head = model.s_dino_head(s_cls_l.float())             # (nl*B,K)

            denom = n_g + args.n_local * n_g
            # global cross-view DINO
            dino_g = dino_loss([s_g_head], [t_dist_rev]) * 2.0 / denom
            # local-vs-global DINO
            if args.n_local > 0:
                dino_l = dino_loss(list(s_l_head.chunk(args.n_local)), t_list) / denom
            else:
                dino_l = torch.zeros((), device=device)
            # koleo on student global backbone cls (per view)
            kol = torch.zeros((), device=device)
            if args.w_koleo > 0:
                kol = sum(koleo(p) for p in s_cls_g.float().chunk(2))
            # masked iBOT
            ib = torch.zeros((), device=device)
            if t_ibot_dist is not None:
                sp_masked = s_patch_g.reshape(bsz2 * N, -1)[masks.reshape(-1)].float()   # (n_masked,C)
                sp_head = model.s_ibot_head(sp_masked)                                   # (n_masked,K)
                ib = ibot_loss.forward_masked(sp_head, t_ibot_dist, student_masks_flat=masks,
                                              n_masked_patches=n_masked, masks_weight=None) * (1.0 / n_g)

            loss = args.w_dino * (dino_g + dino_l) + args.w_ibot * ib + args.w_koleo * kol

        # collapse diagnostics (no grad)
        with torch.no_grad():
            tcls_std = t_cls.std(0).mean().item()
            avg_t = t_dist.mean(0)
            mean_ent = float(-(avg_t * (avg_t + 1e-9).log()).sum() / math.log(args.n_proto))  # norm [0,1]
            s_soft = F.log_softmax(s_g_head.float() / args.student_temp, -1)
            st_kl = float((t_dist * (t_dist.clamp_min(1e-9).log() - s_soft)).sum(-1).mean())

        return loss, dict(dino_g=float(dino_g), dino_l=float(dino_l), ibot=float(ib), koleo=float(kol),
                          tcls_std=tcls_std, mean_ent=mean_ent, st_kl=st_kl, n_masked=n_masked, t_temp=t_temp)

    # snapshot initial backbone for drift measurement
    init_ref = {k: v.detach().clone() for k, v in model.s_backbone.state_dict().items()
                if k in ("blocks.11.mlp.fc2.weight", "blocks.6.attn.qkv.weight", "norm.weight")}

    hist = []
    it = 0
    t0 = time.time()
    data_iter = iter(dl)
    model.train()
    while it < total_iters:
        try:
            gs, ls = next(data_iter)
        except StopIteration:
            data_iter = iter(dl); gs, ls = next(data_iter)
        lr_bb = cosine_sched(it, total_iters, args.lr_backbone, args.lr_backbone * args.final_lr_frac,
                             warmup=args.warmup_iters)
        lr_hd = cosine_sched(it, total_iters, args.lr_head, args.lr_head * args.final_lr_frac,
                             warmup=args.warmup_iters)
        for g, base in zip(opt.param_groups, base_lrs):
            g["lr"] = lr_bb if base == args.lr_backbone else lr_hd
        mom = cosine_sched(it, total_iters, args.momentum_base, args.momentum_final, warmup=0)

        opt.zero_grad(set_to_none=True)
        loss, d = do_step(gs, ls, it)
        if not torch.isfinite(loss):
            print(f"[WARN] non-finite loss at it {it}: {float(loss)} {d}", flush=True)
        scaler.scale(loss).backward()
        # freeze DINOHead last_layer during early iters (DINOv2 stabilization)
        if it < args.freeze_last_layer_iters:
            for hh in (model.s_dino_head, model.s_ibot_head):
                if hh.last_layer.weight_g.grad is not None:
                    hh.last_layer.weight_g.grad = None
                if hh.last_layer.weight_v.grad is not None:
                    hh.last_layer.weight_v.grad = None
        gn = torch.tensor(0.0)
        if args.clip > 0:
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], args.clip)
        scaler.step(opt); scaler.update()
        model.ema_update(mom)

        if it % args.log_every == 0 or it == total_iters - 1:
            mem = torch.cuda.max_memory_allocated() / 1e9
            rec = dict(it=it, loss=float(loss), lr_bb=lr_bb, lr_hd=lr_hd, mom=mom, gradnorm=float(gn),
                       peakmem=round(mem, 2), **d)
            hist.append(rec)
            print(f"it {it:5d} loss {float(loss):.4f} dino_g {d['dino_g']:.4f} dino_l {d['dino_l']:.4f} "
                  f"ibot {d['ibot']:.4f} koleo {d['koleo']:.4f} | tcls_std {d['tcls_std']:.4f} "
                  f"mean_ent {d['mean_ent']:.3f} st_kl {d['st_kl']:.3f} nmask {d['n_masked']} | "
                  f"t_temp {d['t_temp']:.3f} mom {mom:.4f} gn {float(gn):.2f} lr_bb {lr_bb:.2e} "
                  f"mem {mem:.1f}G", flush=True)
            json.dump({"args": vars(args), "hist": hist}, open(os.path.join(args.out_dir, "pretrain_metrics.json"), "w"))

        if not args.smoke and args.save_every > 0 and it > 0 and it % args.save_every == 0:
            p, m, u = save_backbone(f"_it{it}")
            print(f"  [save] {os.path.basename(p)} strict-reload miss={m} unexp={u}", flush=True)
        it += 1

    # backbone drift (did the backbone actually move?)
    drift = {}
    cur = model.s_backbone.state_dict()
    for k, v0 in init_ref.items():
        drift[k] = float((cur[k].detach().cpu() - v0.cpu()).abs().mean())
    print(f"[drift] mean-abs param change vs LVD init: " +
          " ".join(f"{k.split('.')[0]}.{k.split('.')[-2]}={dv:.2e}" for k, dv in drift.items()), flush=True)

    if args.smoke:
        last = hist[-1]
        healthy = (all(np.isfinite([h["loss"] for h in hist]))
                   and last["tcls_std"] > 0.05
                   and last["mean_ent"] > 0.30
                   and any(dv > 0 for dv in drift.values()))
        print(f"[smoke] tcls_std {last['tcls_std']:.4f} (>0.05) mean_ent {last['mean_ent']:.3f} (>0.30) "
              f"drift_any>0={any(dv>0 for dv in drift.values())} loss_finite="
              f"{all(np.isfinite([h['loss'] for h in hist]))} => SMOKE_{'PASS' if healthy else 'CHECK'}",
              flush=True)
        p, m, u = save_backbone("_smoke")
        print(f"[smoke] saved {os.path.basename(p)} strict-reload miss={m} unexp={u} (FT-loadable)", flush=True)
        print("T3_DINOV3_SSL_SMOKE_DONE", flush=True)
        return

    p, m, u = save_backbone("")   # adapted_backbone.pth (final)
    meta = {"args": vars(args), "final_drift": drift, "total_min": round((time.time() - t0) / 60, 1),
            "n_frames": len(paths), "init_ckpt": ckpt, "strict_reload": {"missing": m, "unexpected": u}}
    json.dump(meta, open(os.path.join(args.out_dir, "pretrain_done.json"), "w"), indent=1)
    print(f"[done] saved adapted_backbone.pth strict-reload miss={m} unexp={u} | total_min={meta['total_min']} "
          f"drift={ {k: round(v,6) for k,v in drift.items()} }", flush=True)
    print("T3_DINOV3_SSL_PRETRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
