#!/usr/bin/env python
"""Summary tables (results/gs_sensor_sim/summary.md) and small figures from the gs_* outputs.

Reads only files written by gs_train.py, gs_render_eval.py and gs_detect_gap.py
(plus renders/real images from work_dir for the figures). Nothing is typed in by hand.
"""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np
from gs_common import add_common_args, load, results_dir, segments, work_dir
from PIL import Image, ImageDraw

BLUE, ORANGE, GRID, INK = "#257de0", "#f47230", "#e3e3e3", "#3a3a3a"
KITTI_CREDIT = "Derived from KITTI raw data (Geiger et al., IJRR 2013), CC BY-NC-SA 3.0"


def save_with_credit(im: np.ndarray, path) -> None:
    """Save a figure made from KITTI images with the dataset licence credit in a footer strip."""
    w = im.shape[1]
    foot = Image.new("RGB", (w, 16), (0, 0, 0))
    ImageDraw.Draw(foot).text((4, 2), KITTI_CREDIT, fill=(255, 255, 255))
    Image.fromarray(np.concatenate([np.asarray(im, dtype=np.uint8), np.asarray(foot)], axis=0)).save(path, optimize=True)


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def mean(rows, k):
    v = np.array([fnum(r[k]) for r in rows if k in r and r[k] != ""], dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def f2(x, n=2):
    return "n/a" if not np.isfinite(x) else f"{x:.{n}f}"


def recon_table(cfg, segs, out, tag=""):
    lines = [
        "| Segment | Frames (train / held-out) | Path (m) | Gaussians | Train time (s) | Peak GPU mem (MB) | Held-out PSNR | Held-out SSIM | Held-out LPIPS | Train-view PSNR | Held-out PSNR, static px / moving px | Held-out depth AbsRel / δ<1.25 | Raster (ms/frame) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    summary = {}
    for s in segs:
        n = s.spec.name
        tr = json.loads((out / f"train_{n}{tag}.json").read_text())
        rj = json.loads((out / f"render_{n}{tag}.json").read_text())
        rows = read_csv(out / f"recon_{n}{tag}.csv")
        te = [r for r in rows if r["split"] == "test"]
        trn = [r for r in rows if r["split"] == "train"]
        d = {
            "psnr": mean(te, "psnr"),
            "ssim": mean(te, "ssim"),
            "lpips": mean(te, "lpips"),
            "train_psnr": mean(trn, "psnr"),
            "psnr_static": mean(te, "psnr_static_px"),
            "psnr_moving": mean(te, "psnr_moving_px"),
            "absrel": mean(te, "depth_abs_rel"),
            "d125": mean(te, "depth_delta_1.25"),
        }
        summary[n] = d
        lines.append(
            f"| {n} | {tr['n_train']} / {tr['n_test']} | {tr['path_length_m']:.0f} | {tr['final_gaussians']:,} | {tr['train_time_s']:.0f} | {tr['peak_gpu_mem_mb']:.0f} | "
            f"{f2(d['psnr'])} | {f2(d['ssim'], 3)} | {f2(d['lpips'], 3)} | {f2(d['train_psnr'])} | {f2(d['psnr_static'])} / {f2(d['psnr_moving'])} | "
            f"{f2(d['absrel'], 3)} / {f2(d['d125'], 3)} | {rj['raster_ms_mean_100']:.1f} |"
        )
    return lines, summary


def det_rows(out, tag=""):
    p = out / f"detection_gap{tag}.csv"
    return read_csv(p) if p.exists() else []


def pick(rows, **kw):
    for r in rows:
        if all(str(r[k]) == str(v) for k, v in kw.items()):
            return r
    return None


def det_table(rows, poses="test"):
    lines = [
        "| Input to the detector | Vehicle AP50, all GT | AP50, static GT only | AP70, all GT | AP70, static GT only | GT boxes (all / static) |",
        "|---|---|---|---|---|---|",
    ]
    for kind, label in (
        ("real_full", "Real image, full resolution (1242×375)"),
        ("real_down", "Real image, training resolution (621×188)"),
        ("render", "3DGS render, same pose"),
    ):
        vals = []
        ng = []
        for iou in ("0.5", "0.7"):
            for gt in ("all", "static"):
                r = pick(rows, segment="all", poses=poses, set=kind, offset="real_pose", gt=gt, iou=iou)
                vals.append(fnum(r["ap"]) if r else float("nan"))
                if iou == "0.5" and r:
                    ng.append(r["n_gt"])
        lines.append(f"| {label} | {f2(100 * vals[0], 1)} | {f2(100 * vals[1], 1)} | {f2(100 * vals[2], 1)} | {f2(100 * vals[3], 1)} | {' / '.join(ng)} |")
    g = []
    for iou in ("0.5", "0.7"):
        for gt in ("all", "static"):
            r = pick(rows, segment="all", poses=poses, set="render", offset="real_pose", gt=gt, iou=iou)
            g.append(fnum(r["gap"]) if r else float("nan"))
    lines.append(
        f"| **Gap** (real at training resolution − render) | **{f2(100 * g[0], 1)}** | **{f2(100 * g[1], 1)}** | **{f2(100 * g[2], 1)}** | **{f2(100 * g[3], 1)}** | |"
    )
    a50 = pick(rows, segment="all", poses=poses, set="agreement", iou="0.5")
    a70 = pick(rows, segment="all", poses=poses, set="agreement", iou="0.7")
    if a50:
        lines.append(
            f"| Agreement: render detections vs real-image detections (score ≥ pseudo-GT threshold) as pseudo-GT | {f2(100 * fnum(a50['ap']), 1)} | | {f2(100 * fnum(a70['ap']), 1)} | | {a50['n_gt']} pseudo-GT |"
        )
    return lines


def offset_table(rows, segs, out, tag=""):
    offs = []
    for s in segs:
        for r in read_csv(out / f"offsets_{s.spec.name}{tag}.csv"):
            offs.append(r)
    names = list(dict.fromkeys(r["offset"] for r in offs))
    ref_sharp = mean([r for r in offs if r["offset"] == "real_pose" and r["split"] == "test"], "sharpness")
    lines = [
        "| Offset | AP50 all GT (gap) | AP50 static GT (gap) | AP50 static GT, all poses (gap) | Depth AbsRel | Depth δ<1.25 | LiDAR coverage | Empty px | Sharpness vs real pose |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    table = []
    for nm in names:
        sel = [r for r in offs if r["offset"] == nm and r["split"] == "test"]
        ra = pick(rows, segment="all", poses="test", set="render", offset=nm, gt="all", iou="0.5")
        rs = pick(rows, segment="all", poses="test", set="render", offset=nm, gt="static", iou="0.5")
        rall = pick(rows, segment="all", poses="all", set="render", offset=nm, gt="static", iou="0.5")
        rec = {
            "offset": nm,
            "lateral": fnum(sel[0]["lateral_m"]),
            "yaw": fnum(sel[0]["yaw_deg"]),
            "ap_all": fnum(ra["ap"]) if ra else np.nan,
            "gap_all": fnum(ra["gap"]) if ra else np.nan,
            "ap_static": fnum(rs["ap"]) if rs else np.nan,
            "gap_static": fnum(rs["gap"]) if rs else np.nan,
            "ap_static_allposes": fnum(rall["ap"]) if rall else np.nan,
            "gap_static_allposes": fnum(rall["gap"]) if rall else np.nan,
            "absrel": mean(sel, "depth_abs_rel"),
            "d125": mean(sel, "depth_delta_1.25"),
            "coverage": mean(sel, "depth_coverage"),
            "empty": mean(sel, "empty_px_frac"),
            "sharp": mean(sel, "sharpness") / ref_sharp,
        }
        table.append(rec)
        lines.append(
            f"| {nm} | {f2(100 * rec['ap_all'], 1)} ({f2(100 * rec['gap_all'], 1)}) | {f2(100 * rec['ap_static'], 1)} ({f2(100 * rec['gap_static'], 1)}) | "
            f"{f2(100 * rec['ap_static_allposes'], 1)} ({f2(100 * rec['gap_static_allposes'], 1)}) | {f2(rec['absrel'], 3)} | {f2(rec['d125'], 3)} | {f2(rec['coverage'], 3)} | {f2(rec['empty'], 3)} | {f2(rec['sharp'], 2)} |"
        )
    return lines, table


def fig_gap_vs_offset(table, path, table_ablation=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.2), sharey="row")
    for col, (key, xl) in enumerate((("lateral", "lateral offset (m, + = left)"), ("yaw", "yaw offset (deg, + = left)"))):
        other = "yaw" if key == "lateral" else "lateral"
        sel = sorted([t for t in table if t[other] == 0], key=lambda t: t[key])
        x = [t[key] for t in sel]
        ax = axes[0, col]
        for k, c, lab in (("ap_all", BLUE, "all vehicles"), ("ap_static", ORANGE, "static vehicles only")):
            y = [100 * t[k] for t in sel]
            ax.plot(x, y, color=c, lw=2, marker="o", ms=5, mec="white", mew=1.5)
            ax.annotate(lab, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
        ax.set_ylabel("vehicle AP50 on renders" if col == 0 else "")
        ax.set_title(f"Detector AP vs {key} offset", fontsize=9, color=INK, loc="left")
        ax2 = axes[1, col]
        y = [t["d125"] for t in sel]
        ax2.plot(x, y, color=BLUE, lw=2, marker="o", ms=5, mec="white", mew=1.5)
        ax2.annotate("with LiDAR depth loss", (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
        if table_ablation:
            sa = sorted([t for t in table_ablation if t[other] == 0], key=lambda t: t[key])
            ya = [t["d125"] for t in sa]
            ax2.plot([t[key] for t in sa], ya, color="#7a7a7a", lw=2, ls="--", marker="s", ms=5, mec="white", mew=1.5)
            ax2.annotate("without", (sa[-1][key], ya[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
        ax2.set_ylabel("depth δ<1.25 vs LiDAR" if col == 0 else "")
        ax2.set_xlabel(xl)
        for a in (ax, ax2):
            a.grid(True, color=GRID, lw=0.8)
            a.set_axisbelow(True)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
            a.axvline(0, color="#9c9c9c", lw=0.8, ls=":")
        ax.set_xlim(min(x) - 0.1 * (max(x) - min(x)), max(x) + 0.45 * (max(x) - min(x)))
        ax2.set_xlim(ax.get_xlim())
        for a in (ax, ax2):
            a.set_xticks([v for v in x if float(v).is_integer() and (key == "lateral" or v % 5 == 0)])
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_recon(seg, wd, raw, path):
    real = np.asarray(Image.open(wd / "real_down" / f"{raw:010d}.png").convert("RGB")).astype(np.float32)
    rend = np.asarray(Image.open(wd / "renders" / "real_pose" / f"{raw:010d}.png").convert("RGB")).astype(np.float32)
    err = np.clip(np.abs(real - rend).mean(axis=2) * 3, 0, 255)
    err = np.stack([err] * 3, axis=-1)
    im = np.concatenate([real, rend, err], axis=0).astype(np.uint8)
    pil = Image.fromarray(im)
    dr = ImageDraw.Draw(pil)
    h = real.shape[0]
    for i, t in enumerate(("real (held-out)", "3DGS render", "|error| x3")):
        dr.rectangle([2, i * h + 2, 8 + 7 * len(t), i * h + 16], fill=(0, 0, 0))
        dr.text((5, i * h + 4), t, fill=(255, 255, 255))
    save_with_credit(np.asarray(pil), path)


def fig_offsets(wd, raw, names, path, scale=0.6):
    tiles = []
    for nm in names:
        im = Image.open(wd / "renders" / nm / f"{raw:010d}.png").convert("RGB")
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.BILINEAR)
        d = ImageDraw.Draw(im)
        d.rectangle([2, 2, 8 + 6 * len(nm), 15], fill=(0, 0, 0))
        d.text((5, 3), nm, fill=(255, 255, 255))
        tiles.append(np.asarray(im))
    cols = 2
    rows = [np.concatenate(tiles[i : i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i : i + cols])), axis=1) for i in range(0, len(tiles), cols)]
    save_with_credit(np.concatenate(rows, axis=0), path)


def fig_detections(seg, wd, raw, path):
    out = []
    for kind, nm, f in (
        ("real_down", "real_pose", wd / "real_down" / f"{raw:010d}.png"),
        ("render", "real_pose", wd / "renders" / "real_pose" / f"{raw:010d}.png"),
    ):
        im = Image.open(f).convert("RGB")
        dets = json.loads((wd / f"dets_{kind}_{nm}.json").read_text())[str(raw)]
        d = ImageDraw.Draw(im)
        for b, s, n in zip(dets["boxes"], dets["scores"], dets["names"]):
            if n in ("car", "truck", "bus") and s >= 0.5:
                d.rectangle(b, outline=(37, 125, 224), width=2)
        d.rectangle([2, 2, 150, 15], fill=(0, 0, 0))
        d.text((5, 3), f"{'real' if kind == 'real_down' else '3DGS render'}: vehicles >= 0.5", fill=(255, 255, 255))
        out.append(np.asarray(im))
    save_with_credit(np.concatenate(out, axis=0), path)


def main():
    ap = add_common_args(argparse.ArgumentParser(description=__doc__.splitlines()[0]))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    cfg = load(args)
    out = results_dir(cfg)
    segs = segments(cfg, args.segment)
    rows = det_rows(out)
    md = ["# 3DGS sensor simulation: results summary", "", "Generated by `scripts/gs_report.py` from the files in this folder.", ""]
    md += ["## Reconstruction quality (held-out frames, recorded poses)", ""]
    rl, _ = recon_table(cfg, segs, out)
    md += rl + [""]
    md += ["## Camera detector on real images vs 3DGS renders (held-out poses, both segments pooled)", ""]
    md += det_table(rows, "test") + [""]
    md += ["## Same, over all frames of both segments (training poses included)", ""]
    md += det_table(rows, "all") + [""]
    md += ["## Gap and render quality vs novel-view offset (held-out poses unless stated)", ""]
    ol, table = offset_table(rows, segs, out)
    md += ol + [""]
    abl = det_rows(out, "_nodepth")
    if abl:
        md += ["## Ablation: same pipeline without the LiDAR depth loss (`train.depth_lambda=0`)", ""]
        rl2, _ = recon_table(cfg, segs, out, "_nodepth")
        md += rl2 + [""] + det_table(abl, "test") + [""]
        ol2, table2 = offset_table(abl, segs, out, "_nodepth")
        md += ol2 + [""]
        (out / "offset_table_nodepth.json").write_text(json.dumps(table2, indent=2) + "\n")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "offset_table.json").write_text(json.dumps(table, indent=2) + "\n")
    print("\n".join(md))
    if args.no_figures:
        return
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    abl_p = out / "offset_table_nodepth.json"
    fig_gap_vs_offset(table, fig_dir / "gap_vs_offset.png", json.loads(abl_p.read_text()) if abl_p.exists() else None)
    for s in segs:
        wd = work_dir(cfg, s)
        mid = int(s.frames[s.split.test[len(s.split.test) // 2]])
        fig_recon(s, wd, mid, fig_dir / f"recon_{s.spec.name}.png")
    s = segs[0]
    wd = work_dir(cfg, s)
    mid = int(s.frames[s.split.test[len(s.split.test) // 2]])
    fig_offsets(wd, mid, ["real_pose", "lat+1.0m", "lat+2.0m", "lat-2.0m", "yaw+10.0deg", "yaw-10.0deg"], fig_dir / f"offsets_{s.spec.name}.png")
    fig_detections(s, wd, mid, fig_dir / f"detections_{s.spec.name}.png")
    print("figures:", sorted(p.name for p in fig_dir.iterdir()))


if __name__ == "__main__":
    main()
