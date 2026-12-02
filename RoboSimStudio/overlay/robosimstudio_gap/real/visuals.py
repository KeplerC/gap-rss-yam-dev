# SPDX-License-Identifier: Apache-2.0
"""Pure helpers for drawing what the graph perceived: mask overlays and fitted boxes.

No viser here, so the geometry is testable on its own. The studio calls these
from its tool-result hook and hands the results to the scene.
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass

import numpy as np

__all__ = ["Box", "fit_box", "overlay_mask", "series_color"]


@dataclass(frozen=True)
class Box:
    """An oriented box: yaw about world z, extents along its own axes."""

    center: tuple[float, float, float]
    extents: tuple[float, float, float]
    yaw: float

    @property
    def wxyz(self) -> tuple[float, float, float, float]:
        half = 0.5 * self.yaw
        return (float(np.cos(half)), 0.0, 0.0, float(np.sin(half)))


def fit_box(points: np.ndarray, *, low: float = 2.0, high: float = 98.0) -> Box | None:
    """The oriented box a point cloud fills, robust to stray points.

    Yaw from the principal axis of the points in the ground plane; extents
    from the ``low``..``high`` percentiles along the fitted axes and in z,
    so a few wild depth pixels do not stretch the box (the same reading a
    graph's own plan makes of the cloud, which is the point of drawing it).
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 8:
        return None
    # The axis comes from the core of the cloud: a single depth pixel read
    # metres away would otherwise be the principal direction.
    lo_all, hi_all = np.percentile(pts, [low, high], axis=0)
    core = pts[np.all((pts >= lo_all) & (pts <= hi_all), axis=1)]
    if len(core) >= 8:
        pts = core
    xy = pts[:, :2]
    center_xy = np.median(xy, axis=0)
    centred = xy - center_xy
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    axis = vt[0]
    yaw = float(np.arctan2(axis[1], axis[0]))
    rot = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
    local = centred @ rot.T
    lo = np.percentile(local, low, axis=0)
    hi = np.percentile(local, high, axis=0)
    z_lo, z_hi = np.percentile(pts[:, 2], [low, high])
    mid_local = 0.5 * (lo + hi)
    mid_xy = center_xy + rot.T @ mid_local
    return Box(
        center=(float(mid_xy[0]), float(mid_xy[1]), float(0.5 * (z_lo + z_hi))),
        extents=(float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(max(z_hi - z_lo, 1e-3))),
        yaw=yaw,
    )


def series_color(index: int) -> tuple[int, int, int]:
    """A distinct colour per series, cycling the hue."""
    hue = (index * 0.37) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return (int(255 * r), int(255 * g), int(255 * b))


def overlay_mask(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    *,
    alpha: float = 0.45,
    box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """*rgb* with *mask* tinted and, if given, a ``(x1, y1, x2, y2)`` box outlined.

    ``mask`` may be at the image's resolution or an integer multiple of it
    (the panels show a downscaled frame); it is subsampled to match.
    """
    out = np.asarray(rgb).copy()
    h, w = out.shape[:2]
    m = np.asarray(mask)
    if m.shape[:2] != (h, w):
        sy = max(1, int(round(m.shape[0] / h)))
        sx = max(1, int(round(m.shape[1] / w)))
        m = m[::sy, ::sx][:h, :w]
        if m.shape[:2] != (h, w):
            padded = np.zeros((h, w), dtype=m.dtype)
            padded[: m.shape[0], : m.shape[1]] = m
            m = padded
    hit = m > 0
    tint = np.array(color, dtype=np.float32)
    out[hit] = (out[hit].astype(np.float32) * (1.0 - alpha) + tint * alpha).astype(np.uint8)
    if box is not None:
        scale_x = w / max(1, mask.shape[1]) if np.asarray(mask).shape[:2] != (h, w) else 1.0
        scale_y = h / max(1, mask.shape[0]) if np.asarray(mask).shape[:2] != (h, w) else 1.0
        x1, y1, x2, y2 = (int(box[0] * scale_x), int(box[1] * scale_y), int(box[2] * scale_x), int(box[3] * scale_y))
        x1, x2 = sorted((max(0, min(w - 1, x1)), max(0, min(w - 1, x2))))
        y1, y2 = sorted((max(0, min(h - 1, y1)), max(0, min(h - 1, y2))))
        out[y1 : y1 + 2, x1:x2] = color
        out[max(0, y2 - 1) : y2 + 1, x1:x2] = color
        out[y1:y2, x1 : x1 + 2] = color
        out[y1:y2, max(0, x2 - 1) : x2 + 1] = color
    return out
