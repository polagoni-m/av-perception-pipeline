"""The committed data manifest and checksums are consistent with configs/data.yaml."""

import csv
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((REPO / "configs" / "data.yaml").read_text())


def rows():
    return list(csv.DictReader(open(REPO / CFG["manifest"])))


def test_manifest_columns_and_uniqueness():
    r = rows()
    assert len(r) > 0
    assert {"split", "drive", "frame", "n_points", "n_car", "velo_sha256", "image_sha256"} <= set(r[0])
    keys = [(x["drive"], int(x["frame"])) for x in r]
    assert len(keys) == len(set(keys))
    assert all(len(x["velo_sha256"]) == 16 and len(x["image_sha256"]) == 16 for x in r)


def test_splits_are_drive_disjoint_and_match_config():
    r = rows()
    by_split = {}
    for x in r:
        by_split.setdefault(x["split"], set()).add(x["drive"])
    assert set(by_split) == set(CFG["splits"])
    for s, drives in CFG["splits"].items():
        assert by_split[s] == {f"{CFG['date']}_drive_{d}_sync" for d in drives}
    names = list(by_split)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert not (by_split[names[i]] & by_split[names[j]])


def test_frame_step_respected():
    assert all(int(x["frame"]) % CFG["frame_step"] == 0 for x in rows())


def test_every_archive_has_a_checksum():
    sums = (REPO / CFG["checksums"]).read_text()
    for d in [d for v in CFG["splits"].values() for d in v]:
        assert f"{CFG['date']}_drive_{d}_sync.zip" in sums
        assert f"{CFG['date']}_drive_{d}_tracklets.zip" in sums
    assert f"{CFG['date']}_calib.zip" in sums
    for line in sums.splitlines():
        if line and not line.startswith("#"):
            digest, _ = line.split()
            assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
