// Fast geometry kernels for the perception pipeline (C++17, pybind11).
//
//  * bev_iou:     rotated-rectangle IoU matrix in the ground plane
//  * iou3d:       rotated 3D IoU (BEV overlap x vertical overlap)
//  * nms_bev:     greedy rotated NMS
//  * voxelize:    hard pillar voxelization with the same semantics as mmcv's
//                 `Voxelization` (first-come pillar order, points beyond
//                 max_points dropped, pillars beyond max_voxels dropped)
//
// Every function has a pure-Python reference in avp/box_ops.py and avp/voxelize.py;
// tests check that both give the same answer.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

namespace {

struct Pt {
  double x, y;
};

using Poly = std::vector<Pt>;

// Box [x, y, dx, dy, yaw] -> 4 counter-clockwise corners.
std::array<Pt, 4> corners(const double* b) {
  const double c = std::cos(b[4]), s = std::sin(b[4]);
  const double hx = b[2] / 2.0, hy = b[3] / 2.0;
  const double lx[4] = {hx, -hx, -hx, hx};
  const double ly[4] = {hy, hy, -hy, -hy};
  std::array<Pt, 4> out{};
  for (int i = 0; i < 4; ++i) {
    out[i] = {b[0] + lx[i] * c - ly[i] * s, b[1] + lx[i] * s + ly[i] * c};
  }
  return out;
}

inline double cross(const Pt& a, const Pt& b, const Pt& p) {
  return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}

double area(const Poly& p) {
  double a = 0.0;
  const size_t n = p.size();
  for (size_t i = 0; i < n; ++i) {
    const Pt& u = p[i];
    const Pt& v = p[(i + 1) % n];
    a += u.x * v.y - v.x * u.y;
  }
  return 0.5 * std::fabs(a);
}

// Sutherland-Hodgman: clip convex polygon `subject` by convex CCW polygon `clip`.
double intersection_area(const std::array<Pt, 4>& A, const std::array<Pt, 4>& B) {
  Poly out(A.begin(), A.end());
  for (int e = 0; e < 4 && !out.empty(); ++e) {
    const Pt& c0 = B[e];
    const Pt& c1 = B[(e + 1) % 4];
    Poly in;
    in.swap(out);
    const size_t n = in.size();
    for (size_t i = 0; i < n; ++i) {
      const Pt& cur = in[i];
      const Pt& prev = in[(i + n - 1) % n];
      const double dc = cross(c0, c1, cur);
      const double dp = cross(c0, c1, prev);
      if (dc >= 0) {
        if (dp < 0) {
          const double t = dp / (dp - dc);
          out.push_back({prev.x + t * (cur.x - prev.x), prev.y + t * (cur.y - prev.y)});
        }
        out.push_back(cur);
      } else if (dp >= 0) {
        const double t = dp / (dp - dc);
        out.push_back({prev.x + t * (cur.x - prev.x), prev.y + t * (cur.y - prev.y)});
      }
    }
  }
  return out.size() < 3 ? 0.0 : area(out);
}

double bev_iou_pair(const double* a, const double* b) {
  const double area_a = a[2] * a[3], area_b = b[2] * b[3];
  // Cheap reject with circumscribed circles.
  const double ra = 0.5 * std::hypot(a[2], a[3]), rb = 0.5 * std::hypot(b[2], b[3]);
  if (std::hypot(a[0] - b[0], a[1] - b[1]) > ra + rb) return 0.0;
  const double inter = intersection_area(corners(a), corners(b));
  const double uni = area_a + area_b - inter;
  return uni > 0 ? inter / uni : 0.0;
}

py::array_t<double> bev_iou(py::array_t<double, py::array::c_style | py::array::forcecast> a,
                            py::array_t<double, py::array::c_style | py::array::forcecast> b) {
  if (a.ndim() != 2 || a.shape(1) != 5 || b.ndim() != 2 || b.shape(1) != 5)
    throw std::runtime_error("bev_iou expects [N,5] and [M,5] arrays (x, y, dx, dy, yaw)");
  const auto n = a.shape(0), m = b.shape(0);
  py::array_t<double> out({n, m});
  auto o = out.mutable_unchecked<2>();
  const double* pa = a.data();
  const double* pb = b.data();
  for (py::ssize_t i = 0; i < n; ++i)
    for (py::ssize_t j = 0; j < m; ++j) o(i, j) = bev_iou_pair(pa + 5 * i, pb + 5 * j);
  return out;
}

// Boxes are [x, y, z_bottom, dx, dy, dz, yaw].
py::array_t<double> iou3d(py::array_t<double, py::array::c_style | py::array::forcecast> a,
                          py::array_t<double, py::array::c_style | py::array::forcecast> b) {
  if (a.ndim() != 2 || a.shape(1) != 7 || b.ndim() != 2 || b.shape(1) != 7)
    throw std::runtime_error("iou3d expects [N,7] and [M,7] arrays");
  const auto n = a.shape(0), m = b.shape(0);
  py::array_t<double> out({n, m});
  auto o = out.mutable_unchecked<2>();
  const double* pa = a.data();
  const double* pb = b.data();
  for (py::ssize_t i = 0; i < n; ++i) {
    const double* A = pa + 7 * i;
    const double ba[5] = {A[0], A[1], A[3], A[4], A[6]};
    for (py::ssize_t j = 0; j < m; ++j) {
      const double* B = pb + 7 * j;
      const double bb[5] = {B[0], B[1], B[3], B[4], B[6]};
      const double zo = std::min(A[2] + A[5], B[2] + B[5]) - std::max(A[2], B[2]);
      if (zo <= 0) {
        o(i, j) = 0.0;
        continue;
      }
      const double ra = 0.5 * std::hypot(ba[2], ba[3]), rb = 0.5 * std::hypot(bb[2], bb[3]);
      if (std::hypot(ba[0] - bb[0], ba[1] - bb[1]) > ra + rb) {
        o(i, j) = 0.0;
        continue;
      }
      const double inter = intersection_area(corners(ba), corners(bb)) * zo;
      const double uni = A[3] * A[4] * A[5] + B[3] * B[4] * B[5] - inter;
      o(i, j) = uni > 0 ? inter / uni : 0.0;
    }
  }
  return out;
}

py::array_t<int64_t> nms_bev(py::array_t<double, py::array::c_style | py::array::forcecast> boxes,
                             py::array_t<double, py::array::c_style | py::array::forcecast> scores,
                             double thr) {
  if (boxes.ndim() != 2 || boxes.shape(1) != 5) throw std::runtime_error("nms_bev expects [N,5] boxes");
  const auto n = boxes.shape(0);
  if (scores.ndim() != 1 || scores.shape(0) != n) throw std::runtime_error("scores must be [N]");
  const double* pb = boxes.data();
  const double* ps = scores.data();
  std::vector<int64_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int64_t i, int64_t j) { return ps[i] > ps[j]; });
  std::vector<char> removed(n, 0);
  std::vector<int64_t> keep;
  for (py::ssize_t k = 0; k < n; ++k) {
    const int64_t i = order[k];
    if (removed[i]) continue;
    keep.push_back(i);
    for (py::ssize_t l = k + 1; l < n; ++l) {
      const int64_t j = order[l];
      if (!removed[j] && bev_iou_pair(pb + 5 * i, pb + 5 * j) > thr) removed[j] = 1;
    }
  }
  py::array_t<int64_t> out(static_cast<py::ssize_t>(keep.size()));
  std::copy(keep.begin(), keep.end(), out.mutable_data());
  return out;
}

py::tuple voxelize(py::array_t<float, py::array::c_style | py::array::forcecast> points,
                   std::vector<double> voxel_size, std::vector<double> pc_range, int max_points,
                   int max_voxels) {
  if (points.ndim() != 2) throw std::runtime_error("points must be [N, C]");
  if (voxel_size.size() != 3 || pc_range.size() != 6) throw std::runtime_error("bad voxel_size / range");
  const auto n = points.shape(0);
  const auto c = points.shape(1);
  const int gx = static_cast<int>(std::lround((pc_range[3] - pc_range[0]) / voxel_size[0]));
  const int gy = static_cast<int>(std::lround((pc_range[4] - pc_range[1]) / voxel_size[1]));
  const int gz = static_cast<int>(std::lround((pc_range[5] - pc_range[2]) / voxel_size[2]));
  const float* p = points.data();

  std::vector<float> voxels;
  voxels.reserve(static_cast<size_t>(std::min<py::ssize_t>(n, max_voxels)) * max_points * c / 4 + 1);
  std::vector<int32_t> coords;  // (z, y, x)
  std::vector<int32_t> counts;
  std::unordered_map<int64_t, int32_t> index;
  index.reserve(static_cast<size_t>(max_voxels) * 2);
  int32_t nv = 0;
  for (py::ssize_t i = 0; i < n; ++i) {
    const float* q = p + i * c;
    // float32 arithmetic to mirror mmcv's CUDA/CPU kernel (floor((p - min) / size)).
    const int cx = static_cast<int>(std::floor((q[0] - static_cast<float>(pc_range[0])) / static_cast<float>(voxel_size[0])));
    const int cy = static_cast<int>(std::floor((q[1] - static_cast<float>(pc_range[1])) / static_cast<float>(voxel_size[1])));
    const int cz = static_cast<int>(std::floor((q[2] - static_cast<float>(pc_range[2])) / static_cast<float>(voxel_size[2])));
    if (cx < 0 || cx >= gx || cy < 0 || cy >= gy || cz < 0 || cz >= gz) continue;
    const int64_t key = (static_cast<int64_t>(cz) * gy + cy) * gx + cx;
    auto it = index.find(key);
    int32_t vid;
    if (it == index.end()) {
      if (nv >= max_voxels) continue;
      vid = nv++;
      index.emplace(key, vid);
      coords.insert(coords.end(), {cz, cy, cx});
      counts.push_back(0);
      voxels.resize(static_cast<size_t>(nv) * max_points * c, 0.0f);
    } else {
      vid = it->second;
    }
    if (counts[vid] < max_points) {
      std::copy(q, q + c, voxels.begin() + (static_cast<size_t>(vid) * max_points + counts[vid]) * c);
      ++counts[vid];
    }
  }
  py::array_t<float> v({static_cast<py::ssize_t>(nv), static_cast<py::ssize_t>(max_points), c});
  std::copy(voxels.begin(), voxels.begin() + static_cast<size_t>(nv) * max_points * c, v.mutable_data());
  py::array_t<int32_t> co({static_cast<py::ssize_t>(nv), static_cast<py::ssize_t>(3)});
  std::copy(coords.begin(), coords.end(), co.mutable_data());
  py::array_t<int32_t> cnt(static_cast<py::ssize_t>(nv));
  std::copy(counts.begin(), counts.end(), cnt.mutable_data());
  return py::make_tuple(v, co, cnt);
}

}  // namespace

PYBIND11_MODULE(_ops, m) {
  m.doc() = "C++ geometry kernels: rotated IoU, rotated NMS, pillar voxelization";
  m.def("bev_iou", &bev_iou, py::arg("a"), py::arg("b"));
  m.def("iou3d", &iou3d, py::arg("a"), py::arg("b"));
  m.def("nms_bev", &nms_bev, py::arg("boxes"), py::arg("scores"), py::arg("thr"));
  m.def("voxelize", &voxelize, py::arg("points"), py::arg("voxel_size"), py::arg("pc_range"),
        py::arg("max_points"), py::arg("max_voxels"));
}
