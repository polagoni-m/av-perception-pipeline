"""Self-supervised pretraining of a ResNet-18 on unlabeled KITTI raw frames.

    python scripts/ssl_pretrain.py --method simclr --name simclr_full --steps 3000 --batch 256
    python scripts/ssl_pretrain.py --method dino --name dino_full --steps 3000

``simclr`` (main method) is contrastive: two augmented global crops of a frame are pulled together and
pushed away from the other frames in the batch. ``dino`` is self-distillation with an EMA teacher and
multi-crop; in this repository's runs it collapsed to the uniform solution (see the README).

The frames of the downstream *test* drives are never used. Writes:

* ``<save_dir>/<name>/backbone.pth``: ResNet-18 trunk (SimCLR: the network; DINO: the EMA teacher) (outside the repo, not committed)
* ``results/ssl/pretrain/<name>.json``: settings, data size, GPU, wall clock, final diagnostics
* ``results/ssl/pretrain/<name>_log.csv``: loss and collapse diagnostics every ``--log-every`` steps
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from avp.ssl.augment import MultiCrop, MultiCropConfig  # noqa: E402
from avp.ssl.data import check_drive_disjoint, open_cache, subsample_drives  # noqa: E402
from avp.ssl.dino import DINOHead, DINOLoss, MultiCropWrapper, collapse_stats, cosine_schedule, ema_update, make_teacher, resnet18_backbone  # noqa: E402
from avp.ssl.simclr import ProjectionHead, contrastive_stats, nt_xent  # noqa: E402


class Rows(Dataset):
    def __init__(self, arr, rows):
        self.arr, self.rows = arr, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.arr[self.rows[i]]))  # copy out of the read-only memmap


def param_groups(model: torch.nn.Module):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
    return [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "ssl.yaml"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--method", choices=["dino", "simclr"], default="simclr")
    ap.add_argument("--temperature", type=float, default=0.2, help="SimCLR NT-Xent temperature")
    ap.add_argument("--steps", type=int, required=True, help="optimizer steps (fixed compute budget)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--data-fraction", type=float, default=1.0, help="fraction of pretraining frames, chosen as whole drives")
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--n-local", type=int, default=4)
    ap.add_argument("--no-color", action="store_true", help="ablation: drop colour jitter and grayscale")
    ap.add_argument("--out-dim", type=int, default=4096)
    ap.add_argument("--no-head-bn", action="store_true", help="DINO head MLP without BatchNorm")
    ap.add_argument("--lr", type=float, default=None, help="peak AdamW lr at batch 256, scaled linearly (default: 1e-3 SimCLR, 5e-4 DINO)")
    ap.add_argument("--teacher-temp", type=float, default=0.04)
    ap.add_argument("--momentum", type=float, default=0.996)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--save-dir", default="~/data/av/ssl_runs")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.lr is None:
        args.lr = 1e-3 if args.method == "simclr" else 5e-4
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True

    arr, frames = open_cache(cfg["cache_dir"])
    test = set(cfg["downstream"]["test"])
    sizes = Counter(f.drive for f in frames if f.drive not in test)
    drives = subsample_drives(dict(sizes), args.data_fraction, args.data_seed) if args.data_fraction < 1 else sorted(sizes)
    rows = np.array([i for i, f in enumerate(frames) if f.drive in set(drives)], dtype=np.int64)
    check_drive_disjoint(pretrain=[frames[i] for i in rows], test=sorted(test))
    print(f"pretraining on {len(rows)} frames from {len(drives)} drives", flush=True)

    loader = DataLoader(
        Rows(arr, rows), batch_size=args.batch, shuffle=True, drop_last=True, num_workers=args.workers, pin_memory=True, persistent_workers=True
    )
    simclr = args.method == "simclr"
    n_local = 0 if simclr else args.n_local
    aug = MultiCrop(MultiCropConfig(n_local=n_local, color=not args.no_color))
    n_crops = 2 + n_local

    if simclr:
        student = MultiCropWrapper(resnet18_backbone(), ProjectionHead(512)).to(dev).to(memory_format=torch.channels_last)
        teacher, loss_fn = None, None
    else:
        student = MultiCropWrapper(resnet18_backbone(), DINOHead(512, args.out_dim, use_bn=not args.no_head_bn)).to(dev).to(memory_format=torch.channels_last)
        teacher = make_teacher(student)
        loss_fn = DINOLoss(args.out_dim, n_crops).to(dev)
    lr = args.lr * args.batch / 256
    opt = torch.optim.AdamW(param_groups(student), lr=lr)
    warm = max(1, int(0.1 * args.steps))
    lr_s = cosine_schedule(lr, 1e-6, args.steps, warmup_steps=warm)
    wd_s = cosine_schedule(0.04, 0.4, args.steps) if not simclr else np.full(args.steps, 1e-4)
    mom_s = cosine_schedule(args.momentum, 1.0, args.steps)
    freeze_last = len(loader)  # DINO: keep the prototype layer fixed for the first epoch
    scaler = torch.amp.GradScaler()
    g = torch.Generator(device=dev).manual_seed(args.seed)

    out_dir = REPO / "results" / "ssl" / "pretrain"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_dir = Path(args.save_dir).expanduser() / args.name
    save_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / f"{args.name}_log.csv", "w", newline="")
    w = csv.writer(log)
    diag_names = ["pos_top1", "neg_cos"] if simclr else ["teacher_entropy", "teacher_kl_marginal"]
    w.writerow(["step", "epoch", "loss", "lr", *diag_names, "feat_std", "imgs_per_s"])

    step, t0, t_last, run_loss = 0, time.time(), time.time(), []
    torch.cuda.reset_peak_memory_stats()
    while step < args.steps:
        for x in loader:
            if step >= args.steps:
                break
            for i, pg in enumerate(opt.param_groups):
                pg["lr"] = lr_s[step]
                if i == 0:
                    pg["weight_decay"] = wd_s[step]
            x = x.to(dev, non_blocking=True)
            with torch.no_grad():
                views = [v.contiguous(memory_format=torch.channels_last) for v in aug(x, generator=g)]
            with torch.autocast("cuda", dtype=torch.float16):
                if simclr:
                    s_out = student(views)
                    loss = nt_xent(s_out[: args.batch], s_out[args.batch :], args.temperature)
                else:
                    with torch.no_grad():
                        t_out = teacher(views[:2])
                    s_out = student(views)
                    loss = loss_fn(s_out, t_out, args.teacher_temp)
            if not math.isfinite(loss.item()):
                raise SystemExit(f"non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)
            if not simclr and step < freeze_last:
                for p in student.head.last_layer.parameters():
                    p.grad = None
            scaler.step(opt)
            scaler.update()
            if not simclr:
                ema_update(teacher, student, float(mom_s[step]))
            run_loss.append(loss.item())
            step += 1
            if step % args.log_every == 0 or step == args.steps:
                diag = contrastive_stats(s_out[: args.batch], s_out[args.batch :]) if simclr else collapse_stats(t_out, loss_fn.center, args.teacher_temp)
                eval_net = student if simclr else teacher
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    f = eval_net.backbone(views[0]).float()
                fstd = torch.nn.functional.normalize(f, dim=1).std(0).mean().item()
                ips = args.log_every * args.batch / (time.time() - t_last)
                t_last = time.time()
                row = [step, round(step * args.batch / len(rows), 3), float(np.mean(run_loss)), float(lr_s[step - 1])]
                row += [float(diag[k]) for k in (diag_names if simclr else ("entropy", "kl_marginal"))] + [fstd, ips]
                w.writerow([f"{v:.5g}" if isinstance(v, float) else v for v in row])
                log.flush()
                print(
                    f"step {step}/{args.steps} ep {row[1]:.1f} loss {row[2]:.4f} {diag_names[0]} {row[4]:.3f} {diag_names[1]} {row[5]:.3f} fstd {fstd:.4f} {ips:.0f} img/s",
                    flush=True,
                )
                run_loss = []
    wall = time.time() - t0
    log.close()
    final_net = student if simclr else teacher  # DINO evaluates the EMA teacher
    torch.save(final_net.backbone.state_dict(), save_dir / "backbone.pth")
    torch.save({"student": student.state_dict(), "teacher": teacher.state_dict() if teacher else None}, save_dir / "full.pth")
    summary = {
        "name": args.name,
        "method": "SimCLR (NT-Xent), ResNet-18" if simclr else "DINO self-distillation, ResNet-18, EMA teacher",
        "args": {k: v for k, v in vars(args).items() if k not in ("save_dir", "config")},
        "frames": int(len(rows)),
        "drives": drives,
        "n_drives": len(drives),
        "steps": args.steps,
        "epochs": round(args.steps * args.batch / len(rows), 2),
        "images_seen": args.steps * args.batch,
        "crops": f"2x{aug.cfg.global_size}px global + {n_local}x{aug.cfg.local_size}px local",
        "wall_clock_s": round(wall, 1),
        "gpu_hours": round(wall / 3600, 3),
        "gpu": torch.cuda.get_device_name(0),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "final": {k: float(v) for k, v in diag.items()} | {"loss": float(loss.item()), "feat_std": fstd},
    }
    json.dump(summary, open(out_dir / f"{args.name}.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
