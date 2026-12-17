"""Fine-tune FCOS (ResNet-18-FPN) for 2D detection on KITTI raw and evaluate on the held-out drives.

    python scripts/ssl_finetune_det.py --init imagenet --fraction 0.1 --seed 0
    python scripts/ssl_finetune_det.py --init ssl --ckpt ~/data/av/ssl_runs/dino_r18_full/backbone.pth --tag dino_full

Every run uses the same recipe and the same number of optimizer steps whatever the init and the
label fraction (SGD, lr 0.01, momentum 0.9, wd 1e-4, 300 warm-up steps, cosine decay, batch 8,
horizontal flip, fp16 autocast). ``--fraction`` keeps a seeded random subset of the training
*frames* (the seed also changes the subset). Results go to ``results/ssl/finetune/<tag>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from avp.eval.kitti_ap import evaluate  # noqa: E402
from avp.ssl.data import CACHE_H, CACHE_W, check_drive_disjoint, open_cache, subsample  # noqa: E402
from avp.ssl.det2d import EVAL_SPECS, Boxes2D, build_detector, gt_to_eval2d, hflip_targets, load_backbone_state, pred_to_eval2d, training_targets  # noqa: E402
from avp.ssl.dino import cosine_schedule  # noqa: E402


def headline(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        if r["difficulty"] == "moderate":
            out[f"{r['class'].lower()}_{r['iou']}_mod"] = r["ap"]
    return out


@torch.no_grad()
def predict(model, arr, rows, dev, batch=16):
    model.eval()
    preds = []
    for i in range(0, len(rows), batch):
        x = torch.from_numpy(np.ascontiguousarray(arr[rows[i : i + batch]])).to(dev).permute(0, 3, 1, 2).float().div_(255)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(list(x))
        preds += [{k: v.float().cpu().numpy() for k, v in o.items()} for o in out]
    return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "ssl.yaml"))
    ap.add_argument("--init", choices=["random", "imagenet", "ssl"], required=True)
    ap.add_argument("--ckpt", default=None, help="backbone.pth from ssl_pretrain.py (init=ssl)")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--freeze", action="store_true", help="frozen trunk: train only FPN + heads")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=str(REPO / "results" / "ssl" / "finetune"))
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    arr, frames = open_cache(cfg["cache_dir"])
    meta = json.load(open(Path(cfg["cache_dir"]).expanduser() / "labels2d.json"))
    train_d, test_d = cfg["downstream"]["train"], cfg["downstream"]["test"]
    train_rows = np.array([i for i, f in enumerate(frames) if f.labeled and f.drive in train_d])
    test_rows = np.array([i for i, f in enumerate(frames) if f.labeled and f.drive in test_d])
    check_drive_disjoint(train=[frames[i] for i in train_rows], test=[frames[i] for i in test_rows])
    sub = train_rows[subsample(len(train_rows), args.fraction, args.seed)]

    def key(i):
        return f"{frames[i].drive}/{frames[i].frame}"

    def scale(i):
        w, h = meta["orig_size"][key(i)]
        return CACHE_W / w, CACHE_H / h

    imgs = torch.from_numpy(np.stack([arr[i] for i in sub])).to(dev)  # uint8 [N, H, W, 3] on the GPU
    tgts = []
    for i in sub:
        b, lab = training_targets(Boxes2D.from_dict(meta["labels"][key(i)]), *scale(i))
        tgts.append((torch.from_numpy(b).to(dev), torch.from_numpy(lab).to(dev)))

    ssl_state = load_backbone_state(str(Path(args.ckpt).expanduser())) if args.init == "ssl" else None
    model = build_detector(args.init, ssl_state, freeze_backbone=args.freeze).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    lr_s = cosine_schedule(args.lr, 0.0, args.steps, warmup_steps=min(300, args.steps // 5), warmup_start=args.lr * 0.001)
    scaler = torch.amp.GradScaler()
    rng = np.random.default_rng(args.seed)

    t0 = time.time()
    order, pos, last = rng.permutation(len(sub)), 0, {}
    model.train()
    if args.freeze:
        model.backbone.body.eval()
    for step in range(args.steps):
        idx = []
        while len(idx) < args.batch:  # cycle through the subset in shuffled epochs (small subsets repeat)
            if pos == len(order):
                order, pos = rng.permutation(len(sub)), 0
            idx.append(order[pos])
            pos += 1
        x = imgs[idx].permute(0, 3, 1, 2).float().div_(255)
        flip = rng.random(len(idx)) < 0.5
        images, targets = [], []
        for k, j in enumerate(idx):
            b, lab = tgts[j]
            if flip[k]:
                images.append(x[k].flip(-1))
                b = hflip_targets(b, CACHE_W)
            else:
                images.append(x[k])
            targets.append({"boxes": b, "labels": lab})
        for pg in opt.param_groups:
            pg["lr"] = lr_s[step]
        with torch.autocast("cuda", dtype=torch.float16):
            losses = model(images, targets)
            loss = sum(losses.values())
        if not torch.isfinite(loss):
            raise SystemExit(f"non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        scaler.step(opt)
        scaler.update()
        last = {k: float(v) for k, v in losses.items()}
        if (step + 1) % 250 == 0:
            print(f"step {step + 1}/{args.steps} " + " ".join(f"{k} {v:.3f}" for k, v in last.items()), flush=True)
    train_s = time.time() - t0

    preds = predict(model, arr, test_rows, dev)
    gts, dts = [], []
    for i, p in zip(test_rows, preds):
        gts.append(gt_to_eval2d(Boxes2D.from_dict(meta["labels"][key(i)])))
        dts.append(pred_to_eval2d(p["boxes"], p["scores"], p["labels"], *scale(i)))
    rows = evaluate(gts, dts, specs=EVAL_SPECS, metrics=("2d",))
    tag = args.tag or args.init
    name = f"{tag}{'_frozen' if args.freeze else ''}_f{args.fraction:g}_s{args.seed}"
    res = {
        "name": name,
        "init": args.init,
        "pretrain": tag if args.init == "ssl" else args.init,
        "freeze": args.freeze,
        "fraction": args.fraction,
        "seed": args.seed,
        "train_frames": int(len(sub)),
        "test_frames": int(len(test_rows)),
        "steps": args.steps,
        "batch": args.batch,
        "lr": args.lr,
        "train_s": round(train_s, 1),
        "gpu": torch.cuda.get_device_name(0),
        "final_losses": last,
        "headline": headline(rows),
        "ap": rows,
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / f"{name}.json", "w"), indent=1)
    print(name, json.dumps(res["headline"]), f"train {train_s:.0f}s", flush=True)


if __name__ == "__main__":
    main()
