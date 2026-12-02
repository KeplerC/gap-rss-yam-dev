# SPDX-License-Identifier: Apache-2.0
"""Solving a depth camera's range gain from the one plane whose height is known.

A stereo depth camera used past its designed range reads a few percent too
far, uniformly: the D405, built for 7-50 cm, put a bench 0.45-0.7 m away
13 mm below its true height, 11 mm at the near edge and 19 mm at the far.
That is a *scale* error (the bias grows with range), and one multiplicative
gain on the depth takes it out. The work surface is the reference: the twin
states its height, the calibrated camera pose says where the camera is, and
the surface is the largest planar region in an overhead view.

Nothing here is hardware-specific: it is a plane fit and a division.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["DepthGainFit", "fit_depth_gain"]


@dataclass(frozen=True)
class DepthGainFit:
    """The outcome of one fit.

    Attributes:
        gain: The multiplier that puts the fitted plane at the known height.
        pixels: How many depth pixels the plane was fitted on.
        bias_m: How far below (negative) the known height the plane sat before
            the gain, at the fit's centroid.
        tilt_deg: The fitted plane's normal off the world vertical: what a
            gain cannot fix, and what a camera pose error looks like.
        residual_m: The plane's RMS thickness after the fit.
    """

    gain: float
    pixels: int
    bias_m: float
    tilt_deg: float
    residual_m: float


def fit_depth_gain(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    pose_matrix: np.ndarray,
    surface_z: float,
    *,
    band_m: float = 0.04,
    stride: int = 4,
    min_pixels: int = 2000,
    rows: slice | None = None,
) -> DepthGainFit | None:
    """The gain that puts the dominant plane near *surface_z* exactly at it.

    Args:
        depth: HxW metres, 0 where unread.
        intrinsics: Pinhole ``K``.
        pose_matrix: The camera's 4x4 in the world (OpenCV camera convention).
        surface_z: The world height of the work surface.
        band_m: Pixels whose world height is within this of *surface_z* are
            taken as surface candidates.
        stride: Subsampling of the depth image.
        min_pixels: Fewer candidates than this and there is no fit.
        rows: Optionally restrict to image rows (a view whose bottom is the
            robot's own base should leave it out).

    Returns:
        The fit, or ``None`` when the surface is not visible enough.
    """
    depth = np.asarray(depth, dtype=np.float64)
    k = np.asarray(intrinsics, dtype=np.float64)
    pose = np.asarray(pose_matrix, dtype=np.float64)
    height, width = depth.shape[:2]
    v, u = np.mgrid[0:height:stride, 0:width:stride]
    d = depth[::stride, ::stride]
    ok = np.isfinite(d) & (d > 0.0)
    if rows is not None:
        mask_rows = np.zeros(height, dtype=bool)
        mask_rows[rows] = True
        ok &= mask_rows[::stride][:, None]
    if not np.any(ok):
        return None
    x = (u[ok] - k[0, 2]) * d[ok] / k[0, 0]
    y = (v[ok] - k[1, 2]) * d[ok] / k[1, 1]
    cam = np.stack([x, y, d[ok]], axis=1)
    world = cam @ pose[:3, :3].T + pose[:3, 3]
    candidates = np.abs(world[:, 2] - float(surface_z)) < float(band_m)
    if int(candidates.sum()) < int(min_pixels):
        return None
    cam = cam[candidates]
    world = world[candidates]
    # Two passes of a least-squares plane: the second on the first's inliers,
    # so an object standing inside the band does not tilt it.
    centroid, normal = _plane(world)
    inliers = np.abs((world - centroid) @ normal) < 0.01
    if int(inliers.sum()) < int(min_pixels) // 2:
        return None
    cam, world = cam[inliers], world[inliers]
    centroid, normal = _plane(world)
    residual = float(np.sqrt(np.mean(((world - centroid) @ normal) ** 2)))
    tilt = float(np.degrees(np.arccos(np.clip(abs(normal[2]), -1.0, 1.0))))
    bias = float(centroid[2] - surface_z)
    # world_z = (R @ (g * cam))_z + t_z  ==  surface_z   =>  g = (surface_z - t_z) / (R_z . cam)
    along = cam @ pose[2, :3]
    valid = np.abs(along) > 1e-6
    if not np.any(valid):
        return None
    gain = float(np.median((float(surface_z) - pose[2, 3]) / along[valid]))
    return DepthGainFit(gain=gain, pixels=int(inliers.sum()), bias_m=bias, tilt_deg=tilt, residual_m=residual)


def _plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centroid = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centroid, full_matrices=False)
    normal = vt[2]
    if normal[2] < 0:
        normal = -normal
    return centroid, normal
