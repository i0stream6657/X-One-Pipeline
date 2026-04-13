# -*- coding: utf-8 -*-
"""
Glove + Camera Data Collection UI (No OpenGL)
Based on collect_visual.py with runtime-configurable robot config.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path


def _configure_qt_plugin_env():
    """Prefer PyQt5 Qt plugins over OpenCV Qt plugins to avoid xcb conflicts."""
    conda_prefix = os.environ.get("CONDA_PREFIX")
    candidates = []

    if conda_prefix:
        prefix_path = Path(conda_prefix)
        py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
        candidates.append(prefix_path / "lib" / py_ver / "site-packages" / "PyQt5" / "Qt5" / "plugins")
        candidates.extend((prefix_path / "lib").glob("python*/site-packages/PyQt5/Qt5/plugins"))

    # Fallbacks for non-conda execution.
    candidates.append(Path(sys.prefix) / "lib" / "python3" / "site-packages" / "PyQt5" / "Qt5" / "plugins")

    chosen_plugins_dir = None
    for c in candidates:
        platforms_dir = c / "platforms"
        if platforms_dir.exists() and (platforms_dir / "libqxcb.so").exists():
            chosen_plugins_dir = c
            break

    if chosen_plugins_dir is not None:
        os.environ["QT_PLUGIN_PATH"] = str(chosen_plugins_dir)
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(chosen_plugins_dir / "platforms")


_configure_qt_plugin_env()

import matplotlib.colors as mcolors
import numpy as np
import pyqtgraph as pg
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.path import Path as MplPath
from matplotlib.patches import Ellipse
from PyQt5 import QtCore, QtWidgets


def _prefer_pyqt5_plugins_runtime():
    """Re-apply plugin path at runtime in case other libs mutate Qt env."""
    try:
        plugins_dir = Path(QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath))
        platforms_dir = plugins_dir / "platforms"
        if platforms_dir.exists() and (platforms_dir / "libqxcb.so").exists():
            os.environ["QT_PLUGIN_PATH"] = str(plugins_dir)
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platforms_dir)
            os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    except Exception:
        pass


_prefer_pyqt5_plugins_runtime()

import cv2

# OpenCV may override Qt plugin env on import; force PyQt5 path again.
_prefer_pyqt5_plugins_runtime()

# Resolve repository root robustly so running from any cwd works.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT))


HAND_REGION_ORDER = [
    "palm",
    "thumb_tip",
    "index_tip",
    "middle_tip",
    "ring_tip",
    "little_tip",
]

# 手心视角归一化坐标：x,y in [0,1]，y 向下。
# 左右手可独立调整，不做镜像共享。
LEFT_HAND_REGION_LAYOUT = {
    "palm": {"center": (0.50, 0.72), "rx": 0.25, "ry": 0.20, "angle_deg": 0.0, "sigma": 0.080},
    "thumb_tip": {"center": (0.84, 0.50), "rx": 0.065, "ry": 0.080, "angle_deg": 18.0, "sigma": 0.050},
    "index_tip": {"center": (0.64, 0.22), "rx": 0.055, "ry": 0.075, "angle_deg": 0.0, "sigma": 0.045},
    "middle_tip": {"center": (0.52, 0.16), "rx": 0.055, "ry": 0.080, "angle_deg": 0.0, "sigma": 0.045},
    "ring_tip": {"center": (0.39, 0.20), "rx": 0.055, "ry": 0.075, "angle_deg": 0.0, "sigma": 0.045},
    "little_tip": {"center": (0.24, 0.31), "rx": 0.052, "ry": 0.070, "angle_deg": 0.0, "sigma": 0.045},
}

RIGHT_HAND_REGION_LAYOUT = {
    "palm": {"center": (0.50, 0.72), "rx": 0.25, "ry": 0.20, "angle_deg": 0.0, "sigma": 0.080},
    "thumb_tip": {"center": (0.16, 0.50), "rx": 0.065, "ry": 0.080, "angle_deg": -18.0, "sigma": 0.050},
    "index_tip": {"center": (0.36, 0.22), "rx": 0.055, "ry": 0.075, "angle_deg": 0.0, "sigma": 0.045},
    "middle_tip": {"center": (0.48, 0.16), "rx": 0.055, "ry": 0.080, "angle_deg": 0.0, "sigma": 0.045},
    "ring_tip": {"center": (0.61, 0.20), "rx": 0.055, "ry": 0.075, "angle_deg": 0.0, "sigma": 0.045},
    "little_tip": {"center": (0.76, 0.31), "rx": 0.052, "ry": 0.070, "angle_deg": 0.0, "sigma": 0.045},
}

LEFT_HAND_REGION_SENSOR_MATRIX_IDS = {
    "palm": [[207,206,205,204,203,202,201,200,199,198,197,196,0,0,0],
             [191,190,189,188,187,186,185,184,183,182,181,180,179,178,177],
             [175,174,173,172,171,170,169,168,167,166,165,164,163,162,161],
             [159,158,157,156,155,154,153,152,151,150,149,148,147,146,145],
             [143,142,141,140,139,138,137,136,135,134,133,132,131,130,129]
            ],
    "thumb_tip": [[19,18,17],[3,2,1],[243,242,241],[227,226,225]],
    "index_tip": [[22,21,20],[6,5,4],[246,245,244],[230,229,228]],
    "middle_tip": [[25,24,23],[9,8,7],[249,248,247],[233,232,231]],
    "ring_tip": [[28,27,26],[12,11,10],[252,251,250],[236,235,234]],
    "little_tip": [[31,30,29],[15,14,13],[255,254,253],[239,238,237]],
}

RIGHT_HAND_REGION_SENSOR_MATRIX_IDS = {
    "palm": [[0,0,0,61,60,59,58,57,56,55,54,53,52,51,50],
             [80,79,78,77,76,75,74,73,72,71,70,69,68,67,66],
             [96,95,94,93,92,91,90,89,88,87,86,85,84,83,82],
             [112,111,110,109,108,107,106,105,104,103,102,101,100,99,98],
             [128,127,126,125,124,123,122,121,120,119,118,117,116,115,114]
            ],
    "thumb_tip": [[240,239,238],[256,255,254],[16,15,14],[32,31,30]],
    "index_tip": [[237,236,235],[253,252,251],[13,12,11],[29,28,27]],
    "middle_tip": [[234,233,232],[250,249,248],[10,9,8],[26,25,24]],
    "ring_tip": [[231,230,229],[247,246,245],[7,6,5],[23,22,21]],
    "little_tip": [[228,227,226],[244,243,242],[4,3,2],[20,19,18]],
}

MARKER_HEX = ["AA", "55", "03", "99"]
HEAT_STOPS = [
    (0.00, (0, 0, 139)),
    (0.20, (0, 255, 255)),
    (0.40, (0, 200, 0)),
    (0.65, (255, 255, 0)),
    (0.82, (255, 165, 0)),
    (1.00, (139, 0, 0)),
]

FINGER_OUTLINE_SHIFT = 0.024
NONLINEAR_X1 = 0.08
NONLINEAR_X2 = 0.40
NONLINEAR_Y1 = 0.10
NONLINEAR_Y2 = 0.90
HEATMAP_SMOOTH_SIGMA = 0.0
HEATMAP_POINT_SIGMA_SCALE = 0.5


class GloveHeatmapCanvas(FigureCanvas):
    def __init__(self, hand_side="left", parent=None, grid_h=240, grid_w=200):
        self._hand_side = hand_side
        self._grid_h = grid_h
        self._grid_w = grid_w

        figure = Figure(figsize=(3.0, 3.0), dpi=100, facecolor="#111111")
        super().__init__(figure)
        if parent is not None:
            self.setParent(parent)

        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.updateGeometry()

        self.axes = figure.add_subplot(111)
        self.axes.set_xticks([])
        self.axes.set_yticks([])
        self.axes.set_aspect("equal")
        self.axes.set_facecolor("#111111")
        self.axes.set_xlim(0.0, 1.0)
        self.axes.set_ylim(1.0, 0.0)

        cmap_stops = [
            (pos, tuple(channel / 255.0 for channel in rgb))
            for pos, rgb in HEAT_STOPS
        ]
        heat_cmap = mcolors.LinearSegmentedColormap.from_list("glove_heat", cmap_stops)
        heat_cmap.set_bad((0.0, 0.0, 0.0, 0.0))

        self._region_layout, self._region_sensor_matrix_ids = self._select_hand_config(hand_side)

        # Use one unified geometry source for both heatmap projection and outline drawing
        # to avoid visual misalignment when finger centers are shifted for contour logic.
        self._outline_region_layout = self._build_outline_region_layout()

        self._region_sensor_matrices = self._normalize_region_sensor_matrices(self._region_sensor_matrix_ids)

        ys = np.linspace(0.0, 1.0, self._grid_h, dtype=np.float32)
        xs = np.linspace(0.0, 1.0, self._grid_w, dtype=np.float32)
        self._grid_x, self._grid_y = np.meshgrid(xs, ys)

        self._region_interpolators = self._build_region_interpolators()

        self._finger_zero_fill_mask = self._build_finger_zero_fill_mask(self._outline_region_layout)

        init = np.full((self._grid_h, self._grid_w), np.nan, dtype=np.float32)

        self._image = self.axes.imshow(
            init,
            cmap=heat_cmap,
            vmin=0,
            vmax=127,
            interpolation="bicubic",
            origin="upper",
            aspect="equal",
            extent=(0.0, 1.0, 1.0, 0.0),
        )
        self._draw_region_outlines()
        figure.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)

    @staticmethod
    def _select_hand_config(hand_side):
        if hand_side == "left":
            return LEFT_HAND_REGION_LAYOUT, LEFT_HAND_REGION_SENSOR_MATRIX_IDS
        return RIGHT_HAND_REGION_LAYOUT, RIGHT_HAND_REGION_SENSOR_MATRIX_IDS

    def _build_region_interpolators(self):
        interpolators = []

        for region in HAND_REGION_ORDER:
            spec = self._outline_region_layout.get(region)
            if spec is None:
                continue

            sensor_id_matrix = self._region_sensor_matrices.get(region)
            if sensor_id_matrix is None:
                continue

            sensor_indices, centers = self._matrix_points_from_sensor_matrix(sensor_id_matrix, spec)
            if sensor_indices.size == 0:
                continue

            region_mask = self._build_ellipse_region_mask(spec)
            sigma = max(1e-4, float(spec.get("sigma", 0.05)) * HEATMAP_POINT_SIGMA_SCALE)
            basis, basis_sum = self._build_sensor_point_basis(centers, region_mask, sigma)
            interpolators.append((sensor_indices, basis, basis_sum))

        return interpolators

    def update_heatmap(self, values):
        values = self._normalize_sensor_values(values)
        field = self._interpolate_sensor_field(values)

        # Smooth sensor-point transitions while preserving NaN background via normalized blur.
        field = self._smooth_continuous_field(field, sigma=HEATMAP_SMOOTH_SIGMA)

        field = self._apply_zero_fill(field)
        field = self._apply_visual_curve(field)

        self._image.set_data(field)
        self.draw_idle()

    @staticmethod
    def _normalize_sensor_values(values):
        if values is None:
            values = np.zeros(256, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        if values.size < 256:
            padded = np.zeros(256, dtype=np.float32)
            padded[: values.size] = values
            values = padded
        elif values.size > 256:
            values = values[:256]
        return values

    def _interpolate_sensor_field(self, values):
        field_sum = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)
        field_count = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)

        for sensor_indices, basis, basis_sum in self._region_interpolators:
            if sensor_indices.size == 0:
                continue

            sensor_values = values[sensor_indices]
            field_sum += np.tensordot(sensor_values, basis, axes=(0, 0))
            field_count += basis_sum

        field = np.full((self._grid_h, self._grid_w), np.nan, dtype=np.float32)
        valid = field_count > 0
        field[valid] = field_sum[valid] / field_count[valid]
        return field

    def _apply_zero_fill(self, field):
        fill_zero = np.isnan(field) & self._finger_zero_fill_mask
        field[fill_zero] = 0.0
        return field

    def _apply_visual_curve(self, field):
        display_mask = np.isfinite(field)
        if np.any(display_mask):
            normalized = np.clip(field[display_mask] / 127.0, 0.0, 1.0)
            mapped = self._apply_piecewise_nonlinear_curve(normalized)
            field[display_mask] = mapped * 127.0
        return field

    @staticmethod
    def _smooth_continuous_field(field, sigma=1.0):
        if sigma is None or sigma <= 0:
            return field

        valid = np.isfinite(field)
        if not np.any(valid):
            return field

        src = np.where(valid, field, 0.0).astype(np.float32)
        w = valid.astype(np.float32)

        smooth_src = cv2.GaussianBlur(src, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_DEFAULT)
        smooth_w = cv2.GaussianBlur(w, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_DEFAULT)

        out = np.full_like(field, np.nan, dtype=np.float32)
        np.divide(smooth_src, smooth_w, out=out, where=smooth_w > 1e-6)
        out[~valid] = np.nan
        return out

    @staticmethod
    def _smoothstep01(t):
        t = np.clip(t, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    @staticmethod
    def _apply_piecewise_nonlinear_curve(x):
        x = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)

        x1 = float(NONLINEAR_X1)
        x2 = float(NONLINEAR_X2)
        y1 = float(NONLINEAR_Y1)
        y2 = float(NONLINEAR_Y2)

        # Guard against accidental invalid parameter ordering.
        x1 = min(max(x1, 1e-6), 0.999)
        x2 = min(max(x2, x1 + 1e-6), 0.999999)
        y1 = min(max(y1, 0.0), 1.0)
        y2 = min(max(y2, y1), 1.0)

        y = np.empty_like(x, dtype=np.float32)

        m1 = x <= x1
        if np.any(m1):
            t1 = x[m1] / x1
            y[m1] = y1 * GloveHeatmapCanvas._smoothstep01(t1)

        m2 = (x > x1) & (x <= x2)
        if np.any(m2):
            t2 = (x[m2] - x1) / (x2 - x1)
            y[m2] = y1 + (y2 - y1) * GloveHeatmapCanvas._smoothstep01(t2)

        m3 = x > x2
        if np.any(m3):
            t3 = (x[m3] - x2) / (1.0 - x2)
            y[m3] = y2 + (1.0 - y2) * GloveHeatmapCanvas._smoothstep01(t3)

        return np.clip(y, 0.0, 1.0)

    def _build_ellipse_region_mask(self, spec):
        cx, cy = spec["center"]
        rx = max(1e-6, float(spec["rx"]))
        ry = max(1e-6, float(spec["ry"]))
        angle = np.deg2rad(float(spec.get("angle_deg", 0.0)))

        dx = self._grid_x - cx
        dy = self._grid_y - cy
        xr = dx * np.cos(angle) + dy * np.sin(angle)
        yr = -dx * np.sin(angle) + dy * np.cos(angle)
        x_norm = xr / rx
        y_norm = yr / ry
        return x_norm**2 + y_norm**2 <= 1.0

    @staticmethod
    def _normalize_sensor_matrix(sensor_matrix):
        if not isinstance(sensor_matrix, (list, tuple)) or len(sensor_matrix) == 0:
            return None

        width = None
        normalized_rows = []
        for row in sensor_matrix:
            if not isinstance(row, (list, tuple)):
                return None
            if width is None:
                width = len(row)
            if width is None or width <= 0 or len(row) != width:
                return None

            out_row = []
            for sensor_id in row:
                try:
                    sid = int(sensor_id)
                except Exception:
                    sid = 0
                if sid < 1 or sid > 256:
                    sid = 0
                out_row.append(sid)
            normalized_rows.append(out_row)

        return np.asarray(normalized_rows, dtype=np.int32)

    def _normalize_region_sensor_matrices(self, region_sensor_matrix_ids):
        normalized = {}
        if not isinstance(region_sensor_matrix_ids, dict):
            return normalized

        for region in HAND_REGION_ORDER:
            sensor_matrix = self._normalize_sensor_matrix(region_sensor_matrix_ids.get(region, []))
            if sensor_matrix is not None:
                normalized[region] = sensor_matrix

        return normalized

    @staticmethod
    def _matrix_points_from_sensor_matrix(sensor_id_matrix, spec):
        rows, cols = sensor_id_matrix.shape
        if rows <= 0 or cols <= 0:
            return np.zeros((0,), dtype=np.int32), np.zeros((0, 2), dtype=np.float32)

        rr, cc = np.where(sensor_id_matrix > 0)
        if rr.size == 0:
            return np.zeros((0,), dtype=np.int32), np.zeros((0, 2), dtype=np.float32)

        sensor_ids = sensor_id_matrix[rr, cc].astype(np.int32)
        sensor_indices = sensor_ids - 1

        u = (cc.astype(np.float32) + 0.5) / float(cols)
        v = (rr.astype(np.float32) + 0.5) / float(rows)

        x_norm = (u - 0.5) * 2.0
        y_norm = (v - 0.5) * 2.0

        cx, cy = spec["center"]
        rx = float(spec["rx"])
        ry = float(spec["ry"])
        angle = np.deg2rad(float(spec.get("angle_deg", 0.0)))

        ex = x_norm * rx
        ey = y_norm * ry

        ca = np.cos(angle)
        sa = np.sin(angle)
        x = cx + ca * ex - sa * ey
        y = cy + sa * ex + ca * ey

        centers = np.stack([x, y], axis=1).astype(np.float32)
        return sensor_indices.astype(np.int32), centers

    def _build_sensor_point_basis(self, centers, region_mask, sigma):
        if centers.size == 0:
            shape = (0, self._grid_h, self._grid_w)
            return np.zeros(shape, dtype=np.float32), np.zeros((self._grid_h, self._grid_w), dtype=np.float32)

        dx = self._grid_x[None, :, :] - centers[:, 0][:, None, None]
        dy = self._grid_y[None, :, :] - centers[:, 1][:, None, None]
        basis = np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).astype(np.float32)

        region_mask_f = region_mask.astype(np.float32)
        basis *= region_mask_f[None, :, :]
        basis_sum = basis.sum(axis=0)
        return basis, basis_sum

    @staticmethod
    def _ellipse_support_value(spec, normal):
        n = np.asarray(normal, dtype=np.float64)
        n_norm = np.linalg.norm(n)
        if n_norm < 1e-12:
            return 0.0
        n = n / n_norm

        cx, cy = spec["center"]
        rx = max(1e-6, float(spec["rx"]))
        ry = max(1e-6, float(spec["ry"]))
        angle = np.deg2rad(float(spec.get("angle_deg", 0.0)))

        ca = np.cos(angle)
        sa = np.sin(angle)
        nx_l = ca * n[0] + sa * n[1]
        ny_l = -sa * n[0] + ca * n[1]

        radial = np.sqrt((rx * nx_l) ** 2 + (ry * ny_l) ** 2)
        return cx * n[0] + cy * n[1] + radial

    @staticmethod
    def _ellipse_support_point(spec, normal):
        n = np.asarray(normal, dtype=np.float64)
        n_norm = np.linalg.norm(n)
        cx, cy = spec["center"]
        if n_norm < 1e-12:
            return np.array([cx, cy], dtype=np.float64)
        n = n / n_norm

        rx = max(1e-6, float(spec["rx"]))
        ry = max(1e-6, float(spec["ry"]))
        angle = np.deg2rad(float(spec.get("angle_deg", 0.0)))

        ca = np.cos(angle)
        sa = np.sin(angle)
        nx_l = ca * n[0] + sa * n[1]
        ny_l = -sa * n[0] + ca * n[1]

        denom = np.sqrt((rx * nx_l) ** 2 + (ry * ny_l) ** 2)
        if denom < 1e-12:
            return np.array([cx, cy], dtype=np.float64)

        px_l = (rx * rx * nx_l) / denom
        py_l = (ry * ry * ny_l) / denom

        px = cx + ca * px_l - sa * py_l
        py = cy + sa * px_l + ca * py_l
        return np.array([px, py], dtype=np.float64)

    def _find_common_tangent_normals(self, spec_a, spec_b, sample_count=720):
        def gap(phi):
            n = np.array([np.cos(phi), np.sin(phi)], dtype=np.float64)
            return self._ellipse_support_value(spec_a, n) - self._ellipse_support_value(spec_b, n)

        phis = np.linspace(-np.pi, np.pi, sample_count + 1)
        vals = np.array([gap(phi) for phi in phis], dtype=np.float64)

        roots = []
        for i in range(sample_count):
            p0 = phis[i]
            p1 = phis[i + 1]
            v0 = vals[i]
            v1 = vals[i + 1]

            if abs(v0) < 1e-7:
                roots.append(p0)
                continue

            if v0 * v1 > 0.0:
                continue

            lo, hi = p0, p1
            flo, fhi = v0, v1
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                fm = gap(mid)

                if abs(fm) < 1e-7 or abs(hi - lo) < 1e-7:
                    lo = mid
                    hi = mid
                    break

                if flo * fm <= 0.0:
                    hi = mid
                    fhi = fm
                else:
                    lo = mid
                    flo = fm

            roots.append(0.5 * (lo + hi))

        unique_roots = []
        for phi in roots:
            is_duplicate = False
            for ref in unique_roots:
                dphi = np.arctan2(np.sin(phi - ref), np.cos(phi - ref))
                if abs(dphi) < 1e-3:
                    is_duplicate = True
                    break
            if not is_duplicate:
                unique_roots.append(phi)

        return [np.array([np.cos(phi), np.sin(phi)], dtype=np.float64) for phi in unique_roots]

    def _pick_tangent_segment_by_side(self, finger_spec, palm_spec, side):
        normals = self._find_common_tangent_normals(finger_spec, palm_spec)
        if len(normals) == 0:
            return None

        best = None
        best_score = -1e18

        for n in normals:
            p_finger = self._ellipse_support_point(finger_spec, n)
            p_palm = self._ellipse_support_point(palm_spec, n)

            # Pick tangent touching the requested global x-side on finger ellipse.
            score = float(p_finger[0] if side == "right" else -p_finger[0])
            if score > best_score:
                best_score = score
                best = (p_finger, p_palm, n)

        return best

    @staticmethod
    def _ellipse_side_point(spec, side):
        if side == "left":
            normal = np.array([-1.0, 0.0], dtype=np.float64)
        else:
            normal = np.array([1.0, 0.0], dtype=np.float64)
        return GloveHeatmapCanvas._ellipse_support_point(spec, normal)

    @staticmethod
    def _intersect_line_with_ellipse(spec, p0, d):
        p0 = np.asarray(p0, dtype=np.float64)
        d = np.asarray(d, dtype=np.float64)
        dn = np.linalg.norm(d)
        if dn < 1e-12:
            return None
        d = d / dn

        cx, cy = spec["center"]
        rx = max(1e-6, float(spec["rx"]))
        ry = max(1e-6, float(spec["ry"]))
        angle = np.deg2rad(float(spec.get("angle_deg", 0.0)))

        ca = np.cos(angle)
        sa = np.sin(angle)

        rel = p0 - np.array([cx, cy], dtype=np.float64)
        px = ca * rel[0] + sa * rel[1]
        py = -sa * rel[0] + ca * rel[1]

        dx = ca * d[0] + sa * d[1]
        dy = -sa * d[0] + ca * d[1]

        a = (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry)
        if a < 1e-12:
            return None

        b = 2.0 * (px * dx / (rx * rx) + py * dy / (ry * ry))
        c = (px * px) / (rx * rx) + (py * py) / (ry * ry) - 1.0

        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            return None

        sqrt_disc = np.sqrt(max(disc, 0.0))
        t0 = (-b - sqrt_disc) / (2.0 * a)
        t1 = (-b + sqrt_disc) / (2.0 * a)

        candidates = [t for t in (t0, t1) if t > 1e-6]
        if not candidates:
            return None

        t = min(candidates)
        return p0 + t * d

    @staticmethod
    def _shift_finger_spec_outward(finger_spec, palm_center, shift_dist):
        shifted = dict(finger_spec)
        center = np.asarray(finger_spec["center"], dtype=np.float64)
        palm_center = np.asarray(palm_center, dtype=np.float64)
        direction = center - palm_center
        norm = np.linalg.norm(direction)
        if norm < 1e-12:
            direction = np.array([0.0, -1.0], dtype=np.float64)
        else:
            direction = direction / norm

        moved_center = center + shift_dist * direction
        shifted["center"] = (float(moved_center[0]), float(moved_center[1]))
        return shifted

    def _build_outline_region_layout(self):
        outline_layout = {region: dict(spec) for region, spec in self._region_layout.items()}
        palm_spec = outline_layout.get("palm")
        if palm_spec is None:
            return outline_layout

        palm_center = np.asarray(palm_spec["center"], dtype=np.float64)
        for region in ("thumb_tip", "index_tip", "middle_tip", "ring_tip", "little_tip"):
            spec = outline_layout.get(region)
            if spec is None:
                continue
            outline_layout[region] = self._shift_finger_spec_outward(spec, palm_center, FINGER_OUTLINE_SHIFT)

        return outline_layout

    @staticmethod
    def _normalize_vector(vec, fallback=None):
        v = np.asarray(vec, dtype=np.float64)
        n = np.linalg.norm(v)
        if n < 1e-12:
            if fallback is None:
                return np.array([0.0, -1.0], dtype=np.float64)
            fb = np.asarray(fallback, dtype=np.float64)
            fb_n = np.linalg.norm(fb)
            if fb_n < 1e-12:
                return np.array([0.0, -1.0], dtype=np.float64)
            return fb / fb_n
        return v / n

    def _compute_tangent_and_parallel_segments(self, finger_spec, palm_spec, tangent_side, opposite_side_as_tangent=False):
        tangent_seg = self._pick_tangent_segment_by_side(finger_spec, palm_spec, tangent_side)
        if tangent_seg is None:
            return []

        p_finger_tan, p_palm_tan, tangent_normal = tangent_seg

        if opposite_side_as_tangent:
            p_finger_other = self._ellipse_support_point(finger_spec, -tangent_normal)
        else:
            opposite_side = "left" if tangent_side == "right" else "right"
            p_finger_other = self._ellipse_side_point(finger_spec, opposite_side)

        tangent_dir = self._normalize_vector(p_finger_tan - p_palm_tan)

        palm_center = np.asarray(palm_spec["center"], dtype=np.float64)
        if np.dot(palm_center - p_finger_other, tangent_dir) < 0.0:
            tangent_dir = -tangent_dir

        p_palm_other = self._intersect_line_with_ellipse(palm_spec, p_finger_other, tangent_dir)
        if p_palm_other is None:
            proj_len = np.dot(palm_center - p_finger_other, tangent_dir)
            p_palm_other = p_finger_other + proj_len * tangent_dir

        return [(p_palm_tan, p_finger_tan), (p_palm_other, p_finger_other)]

    def _compute_vertical_segments(self, finger_spec, palm_spec):
        palm_center = np.asarray(palm_spec["center"], dtype=np.float64)
        segments = []
        for side in ("left", "right"):
            p_finger = self._ellipse_side_point(finger_spec, side)
            vertical_dir = np.array([0.0, 1.0], dtype=np.float64)
            if np.dot(palm_center - p_finger, vertical_dir) < 0.0:
                vertical_dir = -vertical_dir

            p_palm = self._intersect_line_with_ellipse(palm_spec, p_finger, vertical_dir)
            if p_palm is None:
                p_palm = np.array([p_finger[0], palm_center[1]], dtype=np.float64)

            segments.append((p_palm, p_finger))

        return segments

    def _get_finger_outline_segments(self, outline_layout):
        palm_spec = outline_layout.get("palm")
        if palm_spec is None:
            return {}

        segments = {}
        thumb_tangent_side = "right" if self._hand_side == "left" else "left"
        little_tangent_side = "left" if self._hand_side == "left" else "right"

        thumb_spec = outline_layout.get("thumb_tip")
        if thumb_spec is not None:
            segments["thumb_tip"] = self._compute_tangent_and_parallel_segments(
                thumb_spec,
                palm_spec,
                thumb_tangent_side,
                opposite_side_as_tangent=True,
            )

        little_spec = outline_layout.get("little_tip")
        if little_spec is not None:
            segments["little_tip"] = self._compute_tangent_and_parallel_segments(
                little_spec,
                palm_spec,
                little_tangent_side,
                opposite_side_as_tangent=False,
            )

        for region in ("index_tip", "middle_tip", "ring_tip"):
            spec = outline_layout.get(region)
            if spec is None:
                continue
            segments[region] = self._compute_vertical_segments(spec, palm_spec)

        return segments

    @staticmethod
    def _polygon_mask_from_points(grid_x, grid_y, polygon_points):
        if len(polygon_points) < 3:
            return np.zeros_like(grid_x, dtype=bool)

        poly = np.asarray(polygon_points, dtype=np.float64)
        path = MplPath(poly)
        points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
        mask = path.contains_points(points)
        return mask.reshape(grid_x.shape)

    def _build_finger_zero_fill_mask(self, outline_layout):
        mask = np.zeros((self._grid_h, self._grid_w), dtype=bool)
        palm_spec = outline_layout.get("palm")
        if palm_spec is None:
            return mask

        palm_region_mask = self._build_ellipse_region_mask(palm_spec)

        palm_center = np.asarray(palm_spec["center"], dtype=np.float64)
        all_segments = self._get_finger_outline_segments(outline_layout)

        for region, segments in all_segments.items():
            if len(segments) != 2:
                continue

            finger_spec = outline_layout.get(region)
            if finger_spec is None:
                continue

            finger_region_mask = self._build_ellipse_region_mask(finger_spec)

            (p_palm_a, p_finger_a), (p_palm_b, p_finger_b) = segments
            finger_center = np.asarray(finger_spec["center"], dtype=np.float64)
            axis = self._normalize_vector(finger_center - palm_center)

            tip_on_ellipse = self._ellipse_support_point(finger_spec, axis)
            tip_extension = 0.42 * min(float(finger_spec["rx"]), float(finger_spec["ry"]))
            tip_apex = tip_on_ellipse + axis * tip_extension

            poly_mask = self._polygon_mask_from_points(
                self._grid_x,
                self._grid_y,
                [p_palm_a, p_palm_b, p_finger_b, tip_apex, p_finger_a],
            )
            mask |= poly_mask & (~palm_region_mask) & (~finger_region_mask)

        return mask

    def _draw_segments(self, segments):
        for p_palm, p_finger in segments:
            self._draw_line(p_palm, p_finger)

    def _draw_line(self, p0, p1):
        self.axes.plot(
            [p0[0], p1[0]],
            [p0[1], p1[1]],
            color=(1.0, 1.0, 1.0, 0.68),
            linewidth=1.35,
            solid_capstyle="round",
            zorder=2,
        )

    def _draw_finger_contour_lines(self, outline_layout):
        palm_spec = outline_layout.get("palm")
        if palm_spec is None:
            return

        thumb_spec = outline_layout.get("thumb_tip")
        little_spec = outline_layout.get("little_tip")
        index_spec = outline_layout.get("index_tip")
        middle_spec = outline_layout.get("middle_tip")
        ring_spec = outline_layout.get("ring_tip")

        thumb_tangent_side = "right" if self._hand_side == "left" else "left"
        little_tangent_side = "left" if self._hand_side == "left" else "right"

        if thumb_spec is not None:
            segments = self._compute_tangent_and_parallel_segments(
                thumb_spec,
                palm_spec,
                thumb_tangent_side,
                opposite_side_as_tangent=True,
            )
            self._draw_segments(segments)
        if little_spec is not None:
            segments = self._compute_tangent_and_parallel_segments(
                little_spec,
                palm_spec,
                little_tangent_side,
                opposite_side_as_tangent=False,
            )
            self._draw_segments(segments)

        for spec in (index_spec, middle_spec, ring_spec):
            if spec is None:
                continue
            segments = self._compute_vertical_segments(spec, palm_spec)
            self._draw_segments(segments)

    def _draw_region_outlines(self):
        outline_layout = self._outline_region_layout

        for region in HAND_REGION_ORDER:
            spec = outline_layout.get(region)
            if spec is None:
                continue

            cx, cy = spec["center"]
            rx = spec["rx"]
            ry = spec["ry"]
            angle = spec.get("angle_deg", 0.0)

            patch = Ellipse(
                xy=(cx, cy),
                width=2.0 * rx,
                height=2.0 * ry,
                angle=angle,
                fill=False,
                linewidth=1.2,
                edgecolor=(1.0, 1.0, 1.0, 0.70),
                zorder=3,
            )
            self.axes.add_patch(patch)

        self._draw_finger_contour_lines(outline_layout)

        self.axes.set_xlim(0.0, 1.0)
        self.axes.set_ylim(1.0, 0.0)


class StopWorker(QtCore.QThread):
    finished = QtCore.pyqtSignal()

    def __init__(self, robot, is_save=False):
        super().__init__()
        self.robot = robot
        self.is_save = is_save

    def run(self):
        if self.is_save:
            self.robot.reset()
            self.robot.finish()
        elif getattr(self.robot, "first_start", False):
            self.robot.first_start = False
            self.robot.reset()
        self.finished.emit()


class DataCollectorUI(QtWidgets.QWidget):
    def __init__(self, robot, preset_task_name=None):
        super().__init__()
        self.setWindowTitle("Glove + Camera Data Collection UI")
        self.is_running = False
        self.robot = robot
        self.robot.first_start = True
        self.last_glove_frame_count = 0
        self._last_left_sensor_values = None
        self._last_right_sensor_values = None

        if hasattr(self.robot, "_change_mode"):
            self.robot._change_mode(teleop=False)

        # Data collection metadata
        self.data_type = "Normal"  # Normal or Trial
        self.worker_name = ""  # Worker name
        self.head_zoom = 1.0

        # Layout
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)
        main_layout.setSizeConstraint(QtWidgets.QLayout.SetNoConstraint)

        # --- 0. Top Bar (Reload Cameras + Normal/Trial Toggle) ---
        top_bar_layout = QtWidgets.QHBoxLayout()

        # Left: Reload Cameras button
        self.btn_reload_cameras = QtWidgets.QPushButton("Reload Cameras")
        self.btn_reload_cameras.setFixedSize(140, 35)
        self._apply_button_style(self.btn_reload_cameras, "#607D8B", 13, 8)
        top_bar_layout.addWidget(self.btn_reload_cameras)

        # Head Crop Button
        self.btn_crop_head = QtWidgets.QPushButton("Head Zoom: 1.0X")
        self.btn_crop_head.setFixedSize(140, 35)
        self._apply_button_style(self.btn_crop_head, "#607D8B", 13, 8)
        self.btn_crop_head.clicked.connect(self.cycle_head_zoom)
        top_bar_layout.addWidget(self.btn_crop_head)

        top_bar_layout.addStretch()

        # Info Label (Task | Worker | Stats | Glove)
        self.lbl_info = QtWidgets.QLabel("Task: None | Worker: None | Today: 0.00h | GloveFrames: 0")
        self.lbl_info.setStyleSheet("font-size: 16px; font-weight: bold; color: #1976D2;")
        self.lbl_info.setAlignment(QtCore.Qt.AlignCenter)
        top_bar_layout.addWidget(self.lbl_info)

        top_bar_layout.addStretch()

        # Right: Current collection type label and toggle button
        type_label = QtWidgets.QLabel("当前采集: ")
        type_label.setStyleSheet("font-size: 13px; font-weight: bold;")
        top_bar_layout.addWidget(type_label)

        # Toggle button for Normal/Trial
        self.btn_toggle_type = QtWidgets.QPushButton("Normal")
        self.btn_toggle_type.setFixedSize(100, 35)
        self._set_data_type_button_style()
        self.btn_toggle_type.clicked.connect(self.toggle_data_type)
        top_bar_layout.addWidget(self.btn_toggle_type)

        main_layout.addLayout(top_bar_layout)

        # --- 1. Camera Views ---
        cam_layout = QtWidgets.QHBoxLayout()
        cam_layout.setContentsMargins(0, 0, 0, 0)
        cam_layout.setSpacing(8)

        self.img_main = pg.ImageView()
        self.img_main.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.left_glove_canvas = self._build_glove_heatmap_canvas(hand_side="left")
        self.right_glove_canvas = self._build_glove_heatmap_canvas(hand_side="right")

        for img in [self.img_main]:
            img.ui.histogram.hide()
            img.ui.roiBtn.hide()
            img.ui.menuBtn.hide()

        def add_cam(layout, label, widget):
            v = QtWidgets.QVBoxLayout()
            v.setContentsMargins(0, 0, 0, 0)
            v.setSpacing(0)
            lbl = QtWidgets.QLabel(label)
            lbl.setAlignment(QtCore.Qt.AlignCenter)
            lbl.setStyleSheet("font-weight: bold; font-size: 14px;")
            v.addWidget(lbl)
            v.addWidget(widget, 1)
            layout.addLayout(v, stretch=1)

        # Order: Left Glove, Camera, Right Glove
        add_cam(cam_layout, "Left Glove", self.left_glove_canvas)
        add_cam(cam_layout, "Camera", self.img_main)
        add_cam(cam_layout, "Right Glove", self.right_glove_canvas)

        main_layout.addLayout(cam_layout, stretch=2)

        # --- 2. Buttons ---
        btn_layout = QtWidgets.QHBoxLayout()
        self.btn_start = QtWidgets.QPushButton("Start")
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_abort = QtWidgets.QPushButton("Abort")

        right_btn_layout = QtWidgets.QVBoxLayout()
        self.btn_set_dataset = QtWidgets.QPushButton("Set Dataset")
        self.btn_set_worker = QtWidgets.QPushButton("Set Worker")

        base_style = "font-size: 24px; font-weight: bold; border-radius: 12px; margin: 5px;"
        disabled_style = "QPushButton:disabled { background-color: #A9A9A9; color: #E0E0E0; }"

        for btn in [self.btn_start, self.btn_stop, self.btn_abort]:
            btn.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        for btn in [self.btn_set_dataset, self.btn_set_worker]:
            btn.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        self._apply_large_action_style(self.btn_start, "#4CAF50", base_style, disabled_style)
        self._apply_large_action_style(self.btn_stop, "#f44336", base_style, disabled_style)
        self._apply_large_action_style(self.btn_abort, "#FF9800", base_style, disabled_style)
        self._apply_large_action_style(self.btn_set_dataset, "#2196F3", base_style, disabled_style)
        self._apply_large_action_style(self.btn_set_worker, "#9C27B0", base_style, disabled_style)

        right_btn_layout.addWidget(self.btn_set_dataset)
        right_btn_layout.addWidget(self.btn_set_worker)

        btn_layout.addWidget(self.btn_start)
        btn_layout.addWidget(self.btn_stop)
        btn_layout.addWidget(self.btn_abort)
        btn_layout.addLayout(right_btn_layout)

        main_layout.addLayout(btn_layout, stretch=1)

        # Connections
        self.btn_start.clicked.connect(self.start_capture)
        self.btn_stop.clicked.connect(self.stop_capture)
        self.btn_abort.clicked.connect(self.abort_capture)
        self.btn_set_dataset.clicked.connect(self.set_dataset)
        self.btn_set_worker.clicked.connect(self.set_worker)
        self.btn_reload_cameras.clicked.connect(self.reload_cameras)

        # Timer
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_views)

        self.set_initial_state(dataset_set=False)

        # Auto-open set dataset when task name not pre-specified.
        if preset_task_name:
            self.robot.collector.collect_cfg["task_name"] = preset_task_name
            self.robot.collector.episode_index = self.robot.collector._get_next_episode_index()
            self.set_initial_state(dataset_set=True)
            self.update_stats()
        else:
            QtCore.QTimer.singleShot(100, self.set_dataset)

        self.showMaximized()
        QtCore.QTimer.singleShot(0, self._ensure_window_inside_screen)
        QtCore.QTimer.singleShot(0, self._sync_glove_tables_square_cells)

    def _sync_glove_tables_square_cells(self):
        # Matplotlib canvas handles scaling by layout itself.
        return

    def _sync_one_glove_table_square_cells(self, table):
        # Kept for compatibility with existing resize hooks.
        return

    def _ensure_window_inside_screen(self):
        # Guard against oversized minimum size hints from child widgets.
        screen = QtWidgets.QApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        g = self.frameGeometry()

        overflow = (
            g.width() > avail.width()
            or g.height() > avail.height()
            or g.left() < avail.left()
            or g.top() < avail.top()
            or g.right() > avail.right()
            or g.bottom() > avail.bottom()
        )
        if overflow:
            self.setGeometry(avail)
            self.showMaximized()
        self._sync_glove_tables_square_cells()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_glove_tables_square_cells()

    def set_initial_state(self, dataset_set=False):
        if not dataset_set:
            self.btn_start.setEnabled(False)
            self.btn_stop.setEnabled(False)
            self.btn_abort.setEnabled(False)
            self.btn_set_dataset.setEnabled(True)
            self.btn_set_worker.setEnabled(True)
            self.btn_crop_head.setEnabled(True)
        else:
            can_start = bool(self.worker_name)
            self.btn_start.setEnabled(can_start)
            self.btn_stop.setEnabled(False)
            self.btn_abort.setEnabled(True)
            self.btn_set_dataset.setEnabled(True)
            self.btn_set_worker.setEnabled(True)
            self.btn_crop_head.setEnabled(True)

    def set_capture_state(self):
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_abort.setEnabled(True)
        self.btn_set_dataset.setEnabled(False)
        self.btn_set_worker.setEnabled(False)
        self.btn_crop_head.setEnabled(False)

    def show_message(self, title, text, timeout=2000):
        self.msg = QtWidgets.QMessageBox(self)
        self.msg.setWindowTitle(title)
        self.msg.setText(text)
        self.msg.setStandardButtons(QtWidgets.QMessageBox.NoButton)
        self.msg.setWindowModality(QtCore.Qt.NonModal)
        self.msg.show()
        QtCore.QTimer.singleShot(timeout, self.msg.accept)

    def update_stats(self):
        task_name = self.robot.collector.collect_cfg.get("task_name", "None")
        if not task_name:
            task_name = "None"

        worker_name = self.worker_name if self.worker_name else "None"
        hours = 0.0

        if self.worker_name and task_name != "None":
            ratings_file = self._get_ratings_file_path(task_name)

            total_frames = 0
            today_str = datetime.now().strftime("%Y-%m-%d")

            if os.path.exists(ratings_file):
                try:
                    ratings = self._load_ratings(ratings_file)

                    for _, val in ratings.items():
                        if val.get("worker") != self.worker_name:
                            continue

                        ts = val.get("timestamp", "")
                        if not ts.startswith(today_str):
                            continue

                        total_frames += val.get("frames", 0)
                except Exception as e:
                    print(f"Error reading ratings for stats: {e}")

            hours = total_frames / 30 / 3600

        self.lbl_info.setText(
            f"Task: {task_name} | Worker: {worker_name} | Today: {hours:.2f}h | "
            f"GloveFrames: {self.last_glove_frame_count}"
        )

    def cycle_head_zoom(self):
        zooms = [1.0, 1.5, 2.0, 2.5, 3.0]
        try:
            idx = zooms.index(self.head_zoom)
            next_idx = (idx + 1) % len(zooms)
            self.head_zoom = zooms[next_idx]
        except ValueError:
            self.head_zoom = 1.0

        self.btn_crop_head.setText(f"Head Zoom: {self.head_zoom}X")

    def toggle_data_type(self):
        self.data_type = "Trial" if self.data_type == "Normal" else "Normal"
        self._set_data_type_button_style()

    def set_worker(self):
        workers = ["Default Worker", "Alice", "Bob", "Charlie", "David"]
        worker, ok = QtWidgets.QInputDialog.getItem(self, "Set Worker", "Select Worker:", workers, 0, False)
        if ok and worker:
            self.worker_name = worker
            print(f"Worker set to: {worker}")
            self.show_message("Info", f"Worker: {worker}", 2000)
            self.update_stats()
            self.set_initial_state(dataset_set=True)

    def set_dataset(self):
        text, ok = QtWidgets.QInputDialog.getText(self, "Set Dataset", "Dataset Name:")
        if ok and text:
            self.robot.collector.collect_cfg["task_name"] = text
            self.robot.collector.episode_index = self.robot.collector._get_next_episode_index()

            print(f"Dataset set to: {text}, Next Episode ID: {self.robot.collector.episode_index}")

            self.update_stats()
            self.set_initial_state(dataset_set=True)

    def start_capture(self):
        if self.is_running:
            return

        self.robot.collector.episode = []

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_abort.setEnabled(False)
        self.btn_set_dataset.setEnabled(False)
        self.btn_set_worker.setEnabled(False)

        self.stop_worker = StopWorker(self.robot, is_save=False)
        self.stop_worker.finished.connect(self.on_start_finished)
        self.stop_worker.start()

        # 33ms ~= 30Hz UI refresh.
        self.timer.start(33)

    def on_start_finished(self):
        self.is_running = True
        self.set_capture_state()
        self.show_message("Info", "Start processing finished!", 2000)
        if hasattr(self.robot, "_change_mode"):
            self.robot._change_mode(teleop=True)

    def stop_capture(self):
        if not self.is_running:
            return
        self.is_running = False

        self.last_episode_frames = len(self.robot.collector.episode)

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_abort.setEnabled(False)
        self.btn_set_dataset.setEnabled(False)
        self.btn_set_worker.setEnabled(False)

        if hasattr(self.robot, "_change_mode"):
            self.robot._change_mode(teleop=False)

        self.stop_worker = StopWorker(self.robot, is_save=True)
        self.stop_worker.finished.connect(self.on_stop_finished)
        self.stop_worker.start()

    def on_stop_finished(self):
        self.save_ratings_json()
        self.update_stats()
        self.set_initial_state(dataset_set=True)
        self.show_message("Info", "Stop processing finished!", 2000)

    def save_ratings_json(self):
        task_name = self.robot.collector.collect_cfg["task_name"]
        ratings_file = self._get_ratings_file_path(task_name)
        ratings = self._load_ratings(ratings_file)

        episode_idx = self.robot.collector.episode_index - 1
        file_name = f"{episode_idx}.hdf5"

        ratings[file_name] = {
            "type": self.data_type,
            "worker": self.worker_name,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "frames": getattr(self, "last_episode_frames", 0),
            "glove_frame_count": self.last_glove_frame_count,
        }

        self._save_ratings(ratings_file, ratings)

        print(f"Saved ratings for {file_name}: type={self.data_type}, worker={self.worker_name}")

    def remove_from_ratings_json(self, file_name):
        task_name = self.robot.collector.collect_cfg["task_name"]
        ratings_file = self._get_ratings_file_path(task_name)

        if os.path.exists(ratings_file):
            ratings = self._load_ratings(ratings_file)

            if file_name in ratings:
                del ratings[file_name]

                self._save_ratings(ratings_file, ratings)

                print(f"Removed ratings for {file_name}")
            else:
                print(f"Rating entry for {file_name} not found in ratings.json")
        else:
            print(f"ratings.json not found at {ratings_file}")

    def _get_ratings_file_path(self, task_name):
        save_dir = self.robot.collector.collect_cfg["save_dir"]
        dataset_path = os.path.join(save_dir, task_name)
        return os.path.join(dataset_path, "ratings.json")

    def _load_ratings(self, ratings_file):
        if os.path.exists(ratings_file):
            with open(ratings_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save_ratings(self, ratings_file, ratings):
        with open(ratings_file, "w", encoding="utf-8") as f:
            json.dump(ratings, f, indent=4, ensure_ascii=False)

    def abort_capture(self):
        if self.is_running:
            self.is_running = False
            self.robot.collector.episode = []

            self.stop_worker = StopWorker(self.robot, is_save=False)
            self.stop_worker.finished.connect(self.on_abort_reset_finished)
            self.stop_worker.start()

            self.btn_start.setEnabled(False)
            self.btn_stop.setEnabled(False)
            self.btn_abort.setEnabled(False)
            self.btn_set_dataset.setEnabled(False)
            self.btn_set_worker.setEnabled(False)

        else:
            idx = self.robot.collector.episode_index - 1
            if idx < 0:
                self.show_message("Warning", "No previous data to discard!", 2000)
                return

            save_dir = self.robot.collector.collect_cfg["save_dir"]
            task_name = self.robot.collector.collect_cfg["task_name"]
            collect_type = self.robot.collector.collect_cfg["type"]
            file_path = os.path.join(save_dir, task_name, collect_type, f"{idx}.hdf5")

            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                    self.remove_from_ratings_json(f"{idx}.hdf5")
                    self.robot.collector.episode_index = idx
                    self.update_stats()
                    self.show_message("Info", f"Discarded episode {idx}", 2000)
                except Exception as e:
                    self.show_message("Error", f"Failed to delete: {e}", 2000)
            else:
                self.show_message("Warning", f"File not found: {idx}.hdf5", 2000)

    def on_abort_reset_finished(self):
        self.set_initial_state(dataset_set=True)
        self.show_message("Info", "Aborted and Reset!", 2000)

    def update_views(self):
        data = self.robot.get_obs()
        if self.is_running:
            self.robot.collect(data)

        sensor_obs = data[1] if isinstance(data, (list, tuple)) and len(data) > 1 else {}
        glove_data = self._resolve_glove_data_for_visual(sensor_obs)

        self.last_glove_frame_count = int(glove_data.get("frame_count", 0) or 0)

        vis_obs = dict(sensor_obs) if isinstance(sensor_obs, dict) else {}
        vis_obs["glove"] = glove_data

        self.update_images(vis_obs)
        self.update_stats()

    def _build_glove_heatmap_canvas(self, hand_side):
        return GloveHeatmapCanvas(hand_side=hand_side, parent=self)

    def _extract_latest_pressure_tokens(self, glove_payload, hand):
        if glove_payload is None:
            return None

        if isinstance(glove_payload, bytes):
            text = glove_payload.decode("ascii", errors="ignore").strip()
        else:
            text = str(glove_payload).strip()

        if not text:
            return None

        tokens = text.split()
        if len(tokens) < 284:
            return None

        if hand == "left":
            header1, header2 = "01", "01"
            header3, header4 = "02", "01"
        elif hand == "right":
            header1, header2 = "01", "02"
            header3, header4 = "02", "02"
        else:
            return None

        # Each glove frame has 284 tokens:
        # c1(130) + marker(4) + c2(146) + marker(4)
        # Payload is assembled from complete frames in glove_sensor, so
        # split by fixed-size blocks and pick the latest valid frame.
        latest = None
        frame_num = len(tokens) // 284
        for i in range(frame_num):
            candidate = tokens[i * 284 : (i + 1) * 284]

            if (
                candidate[130:134] == MARKER_HEX
                and candidate[280:284] == MARKER_HEX
                and len(candidate) == 284
                and candidate[0].upper() == header1
                and candidate[1].upper() == header2
                and candidate[134].upper() == header3
                and candidate[135].upper() == header4
            ):
                latest = candidate

        if latest is None:
            return None

        # pressure bytes = c1[2:130] + c2[2:130] -> total 256 bytes
        pressure_tokens = latest[2:130] + latest[136:264]
        if len(pressure_tokens) != 256:
            return None

        return [x.upper().zfill(2) for x in pressure_tokens]

    def _pressure_tokens_to_values(self, pressure_tokens):
        if pressure_tokens is None:
            return None

        values = np.zeros(256, dtype=np.float32)
        for i, token in enumerate(pressure_tokens[:256]):
            try:
                val = int(token, 16)
            except Exception:
                val = 0
            values[i] = max(0, min(127, val))
        return values

    def _update_glove_heatmap(self, canvas, sensor_values):
        if canvas is None or sensor_values is None:
            return
        canvas.update_heatmap(sensor_values)

    def _resolve_glove_data_for_visual(self, sensor_obs):
        glove_data = sensor_obs.get("glove", {}) if isinstance(sensor_obs, dict) else {}

        if self.is_running and getattr(self.robot, "collector", None) is not None:
            episode = getattr(self.robot.collector, "episode", None)
            if isinstance(episode, list) and len(episode) > 0:
                latest_saved = episode[-1]
                if isinstance(latest_saved, dict) and isinstance(latest_saved.get("glove"), dict):
                    glove_data = latest_saved.get("glove", glove_data)
        return glove_data

    def _apply_button_style(self, button, color, font_size, radius):
        button.setStyleSheet(
            f"""
            QPushButton {{
                font-size: {font_size}px;
                font-weight: bold;
                border-radius: {radius}px;
                background-color: {color};
                color: white;
            }}
            QPushButton:hover {{
                background-color: {color};
            }}
        """
        )

    def _set_data_type_button_style(self):
        if self.data_type == "Trial":
            self.btn_toggle_type.setText("Trial")
            self._apply_button_style(self.btn_toggle_type, "#FF9800", 14, 8)
        else:
            self.btn_toggle_type.setText("Normal")
            self._apply_button_style(self.btn_toggle_type, "#4CAF50", 14, 8)

    def _apply_large_action_style(self, button, color, base_style, disabled_style):
        button.setStyleSheet(
            f"""
            QPushButton {{
                {base_style}
                background-color: {color};
                color: white;
            }}
            {disabled_style}
        """
        )

    def _decode_jpeg_or_array(self, raw):
        if raw is None:
            return None
        if isinstance(raw, np.ndarray):
            return raw
        try:
            nparr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(nparr, 1)
            return img
        except Exception:
            return None

    def _show_image_if_available(self, view, image, apply_zoom=False):
        if image is None:
            return

        disp = np.transpose(image, (1, 0, 2))
        view.setImage(disp, autoRange=not apply_zoom)

        if apply_zoom:
            w, h = disp.shape[0], disp.shape[1]
            center_w, center_h = w / 2, h / 2
            span_w = w / self.head_zoom
            span_h = h / self.head_zoom
            view.getView().setRange(
                xRange=(center_w - span_w / 2, center_w + span_w / 2),
                yRange=(center_h - span_h / 2, center_h + span_h / 2),
                padding=0,
            )

    def update_images(self, data):
        if not isinstance(data, dict):
            return

        cam_head = self._decode_jpeg_or_array(data.get("cam_head", {}).get("color"))
        glove_data = data.get("glove", {}) if isinstance(data.get("glove", {}), dict) else {}
        left_glove_payload = glove_data.get("left_glove")
        right_glove_payload = glove_data.get("right_glove")

        left_pressure_tokens = self._extract_latest_pressure_tokens(left_glove_payload, hand="left")
        right_pressure_tokens = self._extract_latest_pressure_tokens(right_glove_payload, hand="right")

        left_values = self._pressure_tokens_to_values(left_pressure_tokens)
        right_values = self._pressure_tokens_to_values(right_pressure_tokens)

        # Keep the latest valid frame to avoid flicker when one refresh has incomplete payload.
        if left_values is not None:
            self._last_left_sensor_values = left_values
        if right_values is not None:
            self._last_right_sensor_values = right_values

        self._show_image_if_available(self.img_main, cam_head, apply_zoom=True)
        self._update_glove_heatmap(self.left_glove_canvas, self._last_left_sensor_values)
        self._update_glove_heatmap(self.right_glove_canvas, self._last_right_sensor_values)

    def reload_cameras(self):
        if hasattr(self.robot, "reload_cameras"):
            self.robot.reload_cameras()
            self.show_message("Info", "Cameras reloaded!", 1000)
        else:
            self.show_message("Warning", "Current robot does not support camera reload.", 1500)


# ------------ Mock Robot for Testing ------------
class MockCollection:
    def __init__(self):
        self.episode = []
        self.episode_index = 0
        self.collect_cfg = {
            "save_dir": "./save/",
            "task_name": "abc",
            "type": "x-one-camera-glove",
        }

    def _get_next_episode_index(self):
        return self.episode_index


class MockRobot:
    def __init__(self):
        self.collector = MockCollection()
        self.first_start = True

    def set_up(self, teleop=True):
        print(f"Mock Robot Setup (teleop={teleop})")

    def reset(self):
        print("Mock Robot Reset")

    def finish(self):
        self.collector.episode_index += 1
        print("Mock Robot Finish")

    def get_obs(self):
        h, w = 480, 640
        img_head = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        images = {
            "cam_head": {"color": img_head},
            "glove": {"frame_count": int(np.random.randint(0, 10))},
        }
        return [None, images]

    def collect(self, data):
        self.collector.episode.append(data)

    def _change_mode(self, teleop=True):
        return


def parse_args():
    parser = argparse.ArgumentParser(description="Glove + Camera visual data collection UI")
    parser.add_argument("--base_cfg", type=str, default="x-one-camera-glove", help="config/<base_cfg>.yml")
    parser.add_argument("--task_name", type=str, default=None, help="optional preset task name")
    parser.add_argument("--test_mode", action="store_true", help="run with built-in mock robot")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.test_mode:
        robot = MockRobot()
    else:
        from robot.robot import get_robot
        from robot.utils.base.load_file import load_yaml

        cfg_path = REPO_ROOT / "config" / f"{args.base_cfg}.yml"
        base_cfg = load_yaml(str(cfg_path))
        robot = get_robot(base_cfg)

    robot.set_up(teleop=True)

    app = QtWidgets.QApplication(sys.argv)
    ui = DataCollectorUI(robot, preset_task_name=args.task_name)
    ui.show()
    sys.exit(app.exec_())
