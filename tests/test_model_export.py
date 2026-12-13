"""PointPillars graph pieces and ONNX-vs-PyTorch output tolerance.

Uses a randomly initialised network (pretrained weights are not part of the
repo). The CUDA comparison is skipped when no GPU is available; the check on
the real checkpoint runs only when the weights are on disk.
"""

import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from avp.anchors import decode_boxes, generate_anchors  # noqa: E402
from avp.pointpillars import PointPillarsNet, decode_torch  # noqa: E402
from avp.pointpillars_cfg import PointPillarsConfig  # noqa: E402
from avp.postprocess import postprocess  # noqa: E402
from avp.voxelize import voxelize  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def scene(seed=0, n=15000):
    rng = np.random.default_rng(seed)
    p = np.zeros((n, 4), np.float32)
    p[:, 0] = rng.uniform(0, 69, n)
    p[:, 1] = rng.uniform(-39, 39, n)
    p[:, 2] = rng.uniform(-2.5, 0.5, n)
    p[:, 3] = rng.uniform(0, 1, n)
    return p


def pillars(cfg, seed=0):
    v, c, n = voxelize(scene(seed), cfg.voxel_size, cfg.pc_range, cfg.max_points, cfg.max_voxels)
    return v, n.astype(np.int32), c.astype(np.int32)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = PointPillarsNet(PointPillarsConfig())
    for mod in m.modules():
        if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            mod.running_mean.normal_(0, 0.1)
            mod.running_var.uniform_(0.5, 1.5)
    with torch.no_grad():  # spread the class scores so top-K has few near-ties
        m.bbox_head.conv_cls.weight.mul_(20.0)
    return m.eval()


def assert_topk_close(o, t, atol=1e-4):
    """Top-K outputs are equal up to the order of near-tied candidates."""
    so, st = np.sort(o[1].max(1))[::-1], np.sort(t[1].max(1))[::-1]
    np.testing.assert_allclose(so, st, atol=atol)
    # every ORT candidate has a PyTorch twin with the same box and scores
    d = np.abs(o[0][:, None, :] - t[0][None, :, :]).max(-1)
    j = d.argmin(1)
    assert np.mean(d[np.arange(len(j)), j] < 1e-3) >= 0.98
    np.testing.assert_allclose(o[1], t[1][j], atol=atol)


@pytest.fixture(scope="module")
def onnx_file(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("onnx") / "pp.onnx"
    v, n, c = pillars(model.cfg)
    torch.onnx.export(
        model,
        (torch.from_numpy(v), torch.from_numpy(n), torch.from_numpy(c)),
        str(path),
        input_names=["voxels", "num_points", "coords"],
        output_names=["boxes", "scores", "dir_labels"],
        dynamic_axes={k: {0: "P"} for k in ["voxels", "num_points", "coords"]},
        opset_version=17,
        dynamo=False,
    )
    return path


def test_anchor_layout_and_decode_match_torch():
    cfg = PointPillarsConfig()
    a = generate_anchors(cfg.feature_size, cfg.anchor_ranges, cfg.anchor_sizes, cfg.anchor_rotations)
    H, W = cfg.feature_size
    assert a.shape == (H * W * 6, 7)
    # first anchor: pedestrian size, rot 0, at the first cell centre
    np.testing.assert_allclose(a[0], [0.16, -39.52, -0.6, 0.8, 0.6, 1.73, 0.0], atol=1e-5)
    np.testing.assert_allclose(a[5], [0.16, -39.52, -1.78, 3.9, 1.6, 1.56, 1.57], atol=1e-5)
    d = np.random.default_rng(0).normal(0, 0.3, a[:1000].shape).astype(np.float32)
    np.testing.assert_allclose(decode_boxes(a[:1000], d), decode_torch(torch.from_numpy(a[:1000]), torch.from_numpy(d)).numpy(), rtol=1e-5, atol=1e-5)


def test_scatter_places_pillar_features(model):
    feats = torch.arange(6, dtype=torch.float32).view(2, 3).repeat(1, 22)[:, :64]
    coords = torch.tensor([[0, 5, 7], [0, 100, 300]], dtype=torch.int32)
    bev = model.scatter(feats, coords)
    assert bev.shape == (1, 64, 496, 432)
    assert torch.equal(bev[0, :, 5, 7], feats[0])
    assert torch.equal(bev[0, :, 100, 300], feats[1])
    assert bev.abs().sum() == feats.abs().sum()


def test_onnx_cpu_matches_pytorch(model, onnx_file):
    sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    for seed in (1, 2):  # different pillar counts than the export sample (dynamic axis)
        v, n, c = pillars(model.cfg, seed)
        o = sess.run(None, {"voxels": v, "num_points": n, "coords": c})
        with torch.inference_mode():
            t = [x.numpy() for x in model(torch.from_numpy(v), torch.from_numpy(n), torch.from_numpy(c))]
        assert_topk_close(o, t)
        # end-to-end after NMS
        a = postprocess(*o, model.cfg)
        b = postprocess(*t, model.cfg)
        assert len(a) == len(b)
        np.testing.assert_allclose(a.boxes, b.boxes, atol=1e-3)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_onnx_cuda_matches_pytorch_cuda(model, onnx_file):
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("onnxruntime without CUDA EP")
    torch.backends.cudnn.allow_tf32 = False
    sess = ort.InferenceSession(str(onnx_file), providers=[("CUDAExecutionProvider", {"use_tf32": 0})])
    m = model.cuda()
    v, n, c = pillars(model.cfg, 3)
    o = sess.run(None, {"voxels": v, "num_points": n, "coords": c})
    with torch.inference_mode():
        t = [x.cpu().numpy() for x in m(torch.from_numpy(v).cuda(), torch.from_numpy(n).cuda(), torch.from_numpy(c).cuda())]
    model.cpu()
    assert_topk_close(o, t)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_pretrained_checkpoint_loads_strict():
    import yaml

    from avp.config import expand
    from avp.pointpillars import load_mmdet3d_checkpoint

    cfg = yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())
    path = expand(cfg["weights"]["pointpillars"]["path"])
    if not path.exists() or os.environ.get("AVP_SKIP_WEIGHTS"):
        pytest.skip("pretrained weights not downloaded")
    m = PointPillarsNet(PointPillarsConfig())
    load_mmdet3d_checkpoint(m, str(path))  # raises on any missing/unexpected key
