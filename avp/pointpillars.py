"""PointPillars in plain PyTorch.

The layer layout and parameter names mirror mmdet3d's
``PillarFeatureNet -> PointPillarsScatter -> SECOND -> SECONDFPN -> Anchor3DHead``
so the public mmdet3d KITTI checkpoints load with ``strict=True``. No mmcv or
mmdet3d code is needed at run time.

``PointPillarsNet.forward`` takes already-voxelized pillars and returns a fixed
number of top-scoring, decoded candidate boxes. Everything inside ``forward`` is
plain tensor algebra, so it exports to ONNX (and builds in TensorRT) as one graph.
Voxelization before it and rotated NMS after it run on the CPU (see
``avp.voxelize`` and ``avp.postprocess``).
"""

from __future__ import annotations

import torch
from torch import nn

from .anchors import generate_anchors
from .pointpillars_cfg import PointPillarsConfig


def _bn(c: int, dim: int = 2) -> nn.Module:
    return (nn.BatchNorm2d if dim == 2 else nn.BatchNorm1d)(c, eps=1e-3, momentum=0.01)


class PFNLayer(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.linear = nn.Linear(cin, cout, bias=False)
        self.norm = _bn(cout, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [P, N, C]
        x = self.linear(x)
        x = self.norm(x.permute(0, 2, 1)).permute(0, 2, 1)
        x = torch.relu(x)
        return x.max(dim=1).values  # [P, C]


class PillarFeatureNet(nn.Module):
    """Point decoration + PFN.

    Matches mmdet3d's ``legacy=True`` behaviour, in which the raw x, y, z channels
    are overwritten by their offsets from the pillar centre. The 10 input
    features are therefore ``[xyz - pillar_centre, r, xyz - cluster_mean, xyz - pillar_centre]``.
    """

    def __init__(self, cfg: PointPillarsConfig):
        super().__init__()
        self.pfn_layers = nn.ModuleList([PFNLayer(10, 64)])
        vx, vy, vz = cfg.voxel_size
        self.register_buffer("voxel_size", torch.tensor([vx, vy, vz], dtype=torch.float32), persistent=False)
        offs = [vx / 2 + cfg.pc_range[0], vy / 2 + cfg.pc_range[1], vz / 2 + cfg.pc_range[2]]
        self.register_buffer("offset", torch.tensor(offs, dtype=torch.float32), persistent=False)
        self.max_points = cfg.max_points

    def forward(self, voxels: torch.Tensor, num_points: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        xyz = voxels[:, :, :3]
        npts = num_points.to(voxels.dtype).clamp(min=1.0).view(-1, 1, 1)
        mean = xyz.sum(dim=1, keepdim=True) / npts
        f_cluster = xyz - mean
        # coords are (z, y, x) -> centre in (x, y, z)
        centre = coords.flip(1).to(voxels.dtype) * self.voxel_size + self.offset
        f_center = xyz - centre.unsqueeze(1)
        feats = torch.cat([f_center, voxels[:, :, 3:4], f_cluster, f_center], dim=-1)
        idx = torch.arange(voxels.shape[1], device=voxels.device).view(1, -1)
        mask = (idx < num_points.view(-1, 1)).to(voxels.dtype).unsqueeze(-1)
        feats = feats * mask
        x = feats
        for pfn in self.pfn_layers:
            x = pfn(x)
        return x  # [P, 64]


class SECOND(nn.Module):
    def __init__(self, cin=64, out_channels=(64, 128, 256), layer_nums=(3, 5, 5), strides=(2, 2, 2)):
        super().__init__()
        blocks = []
        cins = [cin, *out_channels[:-1]]
        for i, n in enumerate(layer_nums):
            layers = [nn.Conv2d(cins[i], out_channels[i], 3, stride=strides[i], padding=1, bias=False), _bn(out_channels[i]), nn.ReLU(inplace=True)]
            for _ in range(n):
                layers += [nn.Conv2d(out_channels[i], out_channels[i], 3, padding=1, bias=False), _bn(out_channels[i]), nn.ReLU(inplace=True)]
            blocks.append(nn.Sequential(*layers))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        outs = []
        for b in self.blocks:
            x = b(x)
            outs.append(x)
        return outs


class SECONDFPN(nn.Module):
    def __init__(self, in_channels=(64, 128, 256), out_channels=(128, 128, 128), strides=(1, 2, 4)):
        super().__init__()
        self.deblocks = nn.ModuleList(
            [
                nn.Sequential(nn.ConvTranspose2d(ci, co, s, stride=s, bias=False), _bn(co), nn.ReLU(inplace=True))
                for ci, co, s in zip(in_channels, out_channels, strides)
            ]
        )

    def forward(self, xs):
        return torch.cat([d(x) for d, x in zip(self.deblocks, xs)], dim=1)


class Anchor3DHead(nn.Module):
    def __init__(self, cin: int, num_anchors: int, num_classes: int):
        super().__init__()
        self.conv_cls = nn.Conv2d(cin, num_anchors * num_classes, 1)
        self.conv_reg = nn.Conv2d(cin, num_anchors * 7, 1)
        self.conv_dir_cls = nn.Conv2d(cin, num_anchors * 2, 1)

    def forward(self, x):
        return self.conv_cls(x), self.conv_reg(x), self.conv_dir_cls(x)


class PointPillarsNet(nn.Module):
    """Pillars in, top-K decoded candidates out.

    Inputs:
        voxels      float32 [P, max_points, 4]
        num_points  int32   [P]
        coords      int32   [P, 3]  (z, y, x) pillar indices
    Outputs:
        boxes       float32 [K, 7]  decoded (x, y, z_bottom, dx, dy, dz, yaw) before direction fix
        scores      float32 [K, C]  per-class sigmoid scores
        dir_labels  int32   [K]     direction-classifier argmax
    """

    def __init__(self, cfg: PointPillarsConfig | None = None, topk: int | None = None):
        super().__init__()
        self.cfg = cfg or PointPillarsConfig()
        c = self.cfg
        self.topk = topk or c.nms_pre
        self.voxel_encoder = PillarFeatureNet(c)
        self.backbone = SECOND()
        self.neck = SECONDFPN()
        self.bbox_head = Anchor3DHead(384, c.num_anchors_per_loc, c.num_classes)
        self.ny, self.nx = c.grid_size
        anchors = generate_anchors(c.feature_size, c.anchor_ranges, c.anchor_sizes, c.anchor_rotations)
        self.register_buffer("anchors", torch.from_numpy(anchors), persistent=False)

    def scatter(self, feats: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        C = feats.shape[1]
        idx = (coords[:, 1].long() * self.nx + coords[:, 2].long()).view(1, -1).expand(C, -1)
        canvas = torch.zeros(C, self.ny * self.nx, dtype=feats.dtype, device=feats.device)
        canvas = canvas.scatter(1, idx, feats.t())
        return canvas.view(1, C, self.ny, self.nx)

    def forward_maps(self, voxels, num_points, coords):
        feats = self.voxel_encoder(voxels, num_points, coords)
        bev = self.scatter(feats, coords)
        x = self.neck(self.backbone(bev))
        return self.bbox_head(x)

    def forward(self, voxels, num_points, coords):
        cls, reg, dirc = self.forward_maps(voxels, num_points, coords)
        C = self.cfg.num_classes
        cls = cls[0].permute(1, 2, 0).reshape(-1, C)
        reg = reg[0].permute(1, 2, 0).reshape(-1, 7)
        dirc = dirc[0].permute(1, 2, 0).reshape(-1, 2)
        scores = torch.sigmoid(cls)
        top = scores.max(dim=1).values.topk(self.topk).indices
        scores = scores[top]
        boxes = decode_torch(self.anchors[top], reg[top])
        d = dirc[top]
        dir_labels = (d[:, 1] > d[:, 0]).to(torch.int32)
        return boxes, scores, dir_labels


def decode_torch(anchors: torch.Tensor, deltas: torch.Tensor) -> torch.Tensor:
    xa, ya, za, wa, la, ha, ra = anchors.unbind(-1)
    xt, yt, zt, wt, lt, ht, rt = deltas.unbind(-1)
    za = za + ha / 2
    diag = torch.sqrt(la**2 + wa**2)
    xg = xt * diag + xa
    yg = yt * diag + ya
    zg = zt * ha + za
    lg = torch.exp(lt) * la
    wg = torch.exp(wt) * wa
    hg = torch.exp(ht) * ha
    rg = rt + ra
    zg = zg - hg / 2
    return torch.stack([xg, yg, zg, wg, lg, hg, rg], dim=-1)


def load_mmdet3d_checkpoint(model: PointPillarsNet, path: str) -> dict:
    """Load an mmdet3d PointPillars checkpoint (``state_dict`` keys map 1:1)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    return ckpt.get("meta", {})
