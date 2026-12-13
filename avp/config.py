"""YAML configs with dotted command-line overrides and run tracking."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def _set(d: dict, dotted: str, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Load YAML; ``overrides`` are ``a.b=value`` strings parsed as YAML scalars.

    The environment variable ``AVP_WORK_DIR``, if set, replaces ``work_dir`` (caches,
    ONNX model, TensorRT engines), so a second checkout can run without touching the first.
    """
    cfg = yaml.safe_load(Path(path).read_text())
    if "work_dir" in cfg and os.environ.get("AVP_WORK_DIR"):
        cfg["work_dir"] = os.environ["AVP_WORK_DIR"]
    for ov in overrides or []:
        k, v = ov.split("=", 1)
        _set(cfg, k, yaml.safe_load(v))
    return cfg


def expand(p: str | Path) -> Path:
    return Path(os.path.expandvars(str(p))).expanduser()


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
        # results/ holds the outputs being written, so only code/config changes count as dirty
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def log_experiment(row: dict, path: str | Path = REPO / "results" / "experiments.csv") -> None:
    """Append one row to the experiment table (CSV). New columns extend the header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": git_commit(), **row}
    rows = list(csv.DictReader(open(path))) if path.exists() else []
    fields = list(rows[0].keys()) if rows else []
    for k in row:
        if k not in fields:
            fields.append(k)
    rows.append({k: row.get(k, "") for k in fields})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
