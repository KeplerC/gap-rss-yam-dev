"""Where the grab bar runs, and which stretch of it carries the marker stripe.

Vision only: SAM3 text masks back-projected through the camera calibration.
The bar's own centreline supplies the lateral position of the wipe line -- a
stripe mask is a few pixels wide and its centroid wanders off the bar -- while
the stripe supplies only the span along the axis. When no stripe segments, the
whole bar minus an end margin is wiped, which is the same motion over a longer
stretch rather than a different behaviour.

The line is fitted to the whole trimmed mask with a median centre, not to a
band under the rail's top. Restricting the fit to the crown was tried last run
and cost it: the band is selected off `top_z`, so any mask that carries the
wall the bar is bolted to selects the *wall* and hands back its direction,
while the median over the whole cloud is already robust to the end mounts. The
fitted axis came back the same 8 deg off `+y` either way, so the band bought
nothing and could lose everything.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

BAR_QUERIES = ("grab bar", "metal bar", "horizontal rail")
STRIPE_QUERIES = ("black marker stripe on the bar", "marker stripe", "dark line on the bar")


class Output(TypedDict):
    bar_center: dict[str, float]
    bar_axis: dict[str, float]
    bar_top_z: float
    wipe_p0: dict[str, float]
    wipe_p1: dict[str, float]
    bar_end_low: dict[str, float]
    bar_end_high: dict[str, float]
    stripe_found: bool


def _vec(values: Any) -> dict[str, float]:
    return {"x": float(values[0]), "y": float(values[1]), "z": float(values[2])}


def _camera(cameras: list[dict[str, Any]], camera_name: str = "") -> dict[str, Any]:
    """The view to perceive from: the overhead one when the rig has it."""
    frames = list(cameras.values()) if isinstance(cameras, dict) else list(cameras or [])
    if not frames:
        raise ValueError("the observation carries no cameras")
    if camera_name:
        for frame in frames:
            if str(frame.get("name", "")) == camera_name:
                return frame
        raise ValueError(f"the observation has no camera named {camera_name!r}")

    def rank(frame: dict[str, Any]) -> int:
        name = str(frame.get("name", "")).lower()
        if "overhead" in name or "top" in name:
            return 0
        if "wrist" in name or "eye_in_hand" in name or "in_hand" in name:
            return 3
        return 1

    return sorted(frames, key=rank)[0]


def _beyond_the_hand(mask: Any, depth: Any, near_fraction: float = 0.6) -> np.ndarray:
    """The mask without the pixels whose depth is the hand's, not the object's.

    On a wrist camera the open fingers stand a few centimetres from the lens, and
    a mask that touches them in the image -- the sponge did, on the first live
    look -- carries their depth along its edge: 27 mm of finger becomes a tail of
    points 0.27 m above the table, and a percentile "top" rides it. Anything on
    the bench is several times further away than that, so a pixel nearer than
    ``near_fraction`` of the mask's median depth is dropped.
    """
    grid = np.asarray(mask)
    grid = grid.reshape(grid.shape[-2], grid.shape[-1]) > 0
    d = np.asarray(depth, dtype=np.float64)
    d = d.reshape(d.shape[0], d.shape[1]) if d.ndim > 2 else d
    if d.shape != grid.shape:
        return grid.astype(np.uint8)
    valid = grid & np.isfinite(d) & (d > 0.0)
    if not np.any(valid):
        return grid.astype(np.uint8)
    near = np.isfinite(d) & (d > 0.0) & (d < float(near_fraction) * float(np.median(d[valid])))
    return (grid & ~near).astype(np.uint8)


def _cloud(ctx: NodeContext, camera: dict[str, Any], mask: Any) -> np.ndarray:
    result = ctx.tool(
        "geometry.mask_to_world_points",
        mask=_beyond_the_hand(mask, camera["depth"]),
        depth=camera["depth"],
        intrinsics=camera["intrinsics"],
        camera_pose=camera["pose"],
    )
    points = np.asarray(result["points"]["points"], dtype=np.float64).reshape(-1, 3)
    return points[np.all(np.isfinite(points), axis=1)]


def _best_cloud(
    ctx: NodeContext,
    camera: dict[str, Any],
    queries: tuple[str, ...],
    min_points: int,
    score_min: float,
    good_score: float = 0.35,
) -> tuple[float, np.ndarray, str] | None:
    """The highest-scoring mask over the queries that carries real depth."""
    best: tuple[float, np.ndarray, str] | None = None
    for query in queries:
        result = ctx.tool("sam3.segment_text", image=camera["rgb"], query=query, max_results=3)
        for mask, score in zip(result.get("masks") or [], result.get("scores") or []):
            value = float(score)
            if value < score_min:
                continue
            points = _cloud(ctx, camera, mask)
            if len(points) < min_points:
                continue
            if best is None or value > best[0]:
                best = (value, points, query)
        if best is not None and best[0] >= good_score:
            break
    return best


def _trim(points: np.ndarray) -> np.ndarray:
    """Drop the per-axis tails a single-view mask always carries."""
    if len(points) < 8:
        return points
    low = np.percentile(points, 2.0, axis=0)
    high = np.percentile(points, 98.0, axis=0)
    kept = points[np.all((points >= low) & (points <= high), axis=1)]
    return kept if len(kept) >= 8 else points


def _horizontal_axis(centered: np.ndarray) -> np.ndarray:
    """The bar's direction, flattened into the horizontal plane."""
    _, _, right = np.linalg.svd(centered, full_matrices=False)
    axis = np.asarray(right[0], dtype=np.float64)
    if abs(float(axis[2])) > 0.5:
        print("[locate_bar] the fitted bar axis is not horizontal; wiping along its ground track")
        _, vectors = np.linalg.eigh(np.cov(centered[:, :2].T))
        axis = np.array([float(vectors[0, -1]), float(vectors[1, -1]), 0.0])
    axis = np.array([float(axis[0]), float(axis[1]), 0.0])
    norm = float(np.linalg.norm(axis))
    if norm < 1.0e-6:
        raise ValueError("the grab bar cloud has no usable horizontal axis")
    axis /= norm
    if axis[0] < 0.0 or (abs(axis[0]) < 1.0e-9 and axis[1] < 0.0):
        axis = -axis
    return axis


def _straight_run(
    points: np.ndarray,
    center: np.ndarray,
    axis: np.ndarray,
    bin_m: float,
    drop_m: float,
    min_bin: int,
    max_gap: int = 3,
) -> tuple[float, float, float, float] | None:
    """The stretch of the bar, along ``axis``, where it is still the straight tube.

    A grab bar's mask carries both elbows down into its blocks, and an end taken
    at the mask's extent is the bottom of an elbow -- 5 cm past where the tube
    turns, on the first overhead run, and that is where the hold was being sent.
    Per ``bin_m`` slice the upper envelope (80th percentile of height) follows
    the crown on the straight run and falls away on an elbow.

    The crown is fitted as a LINE in height along the bar, not a level: the
    first overhead run read it 15 mm higher at one end of 24 cm than at the
    other (a tilt, or the stereo range bias across the frame), and a flat
    threshold cut 6 cm of straight tube off the low end. Slices within
    ``drop_m`` under the line are straight; the run is the contiguous stretch of
    them around the bar's middle.

    Returns ``(low, high, slope, intercept)``: the run's ends along ``axis`` and
    the crown line ``z = intercept + slope * along``.
    """
    along = (points - center) @ axis
    edges = np.arange(float(along.min()), float(along.max()) + bin_m, bin_m)
    if len(edges) < 4:
        return None
    centres, crowns = [], []
    for low in edges[:-1]:
        inside = (along >= low) & (along < low + bin_m)
        if int(np.count_nonzero(inside)) >= min_bin:
            centres.append(low + 0.5 * bin_m)
            crowns.append(float(np.percentile(points[inside, 2], 80.0)))
    if len(centres) < 4:
        return None
    u, c = np.asarray(centres), np.asarray(crowns)
    inlier = np.ones(len(u), dtype=bool)
    for _ in range(4):
        slope, intercept = np.polyfit(u[inlier], c[inlier], 1)
        residual = c - (intercept + slope * u)
        updated = residual >= -drop_m
        if updated.sum() < 3 or np.array_equal(updated, inlier):
            break
        inlier = updated
    straight = residual >= -drop_m
    candidates = np.flatnonzero(straight)
    if candidates.size == 0:
        return None
    # Grow outward from the middle, stepping over a dip of up to `max_gap`
    # slices when straight tube resumes past it: chrome throws reflection bands
    # that read a few slices low mid-tube (three, 2 cm under the crown, on the
    # first overhead run), while an elbow falls away and never comes back.
    mid = int(candidates[np.argmin(np.abs(u[candidates]))])
    first = last = mid
    while True:
        ahead = [i for i in range(last + 1, min(last + 2 + max_gap, len(u))) if straight[i]]
        if not ahead:
            break
        last = ahead[0]
    while True:
        behind = [i for i in range(first - 1, max(first - 2 - max_gap, -1), -1) if straight[i]]
        if not behind:
            break
        first = behind[0]
    return float(u[first] - 0.5 * bin_m), float(u[last] + 0.5 * bin_m), float(slope), float(intercept)


def _on_tube(
    points: np.ndarray,
    center: np.ndarray,
    axis: np.ndarray,
    crown: tuple[float, float],
    lateral_m: float,
    below_m: float,
    above_m: float,
) -> np.ndarray:
    """The points a 25 mm tube could have returned, under a crown at ``crown``.

    Stereo depth on chrome is wrong across the whole surface, not just at the
    silhouette: reflections give the matcher false disparities, and on the first
    overhead run 4.5% of the tube's interior pixels (5.6% of its edge) landed
    more than 25 mm off it, down to 67 mm under the crown. So the points kept
    are the ones within ``lateral_m`` of the axis and inside a band from
    ``below_m`` under the crown line ``(slope, intercept)`` to ``above_m`` over it.
    """
    rel = points[:, :2] - center[:2]
    across = np.array([-axis[1], axis[0]])
    lateral = np.abs(rel @ across)
    dz = points[:, 2] - (crown[1] + crown[0] * (rel @ axis[:2]))
    return (lateral <= lateral_m) & (dz >= -below_m) & (dz <= above_m)


def run(
    ctx: NodeContext,
    cameras: list[dict[str, Any]],
    camera_name: str = "",
    score_min: float = 0.05,
    # The pad on each end of the segmented stripe used to be 20 mm, and on a
    # 115 mm stripe that is 40 mm of clean rail added to a line the arm cannot
    # cover in the first place: the last run's wrist stood on 93 mm of a 155 mm
    # commanded line and cleaned 0.585, so every millimetre of pad was a
    # millimetre of marker left on the bar. The over-travel a stripe's end patch
    # needs is already there for free -- the sponge's own face reaches ~35 mm
    # past the wrist along the rail -- so the pad only has to cover what the
    # percentile trim of the mask shaved off its ends.
    stripe_margin_m: float = 0.01,
    end_margin_m: float = 0.03,
    stripe_lateral_m: float = 0.06,
    min_bar_points: int = 40,
    min_stripe_points: int = 12,
    reserve_end: str = "",
    reserve_m: float = 0.09,
    wipe_fraction: float = 1.0,
    find_stripe: bool = True,
    bin_m: float = 0.015,
    elbow_drop_m: float = 0.012,
    tube_lateral_m: float = 0.020,
    tube_below_m: float = 0.030,
    tube_above_m: float = 0.010,
) -> Output:
    camera = _camera(cameras, camera_name)
    found = _best_cloud(ctx, camera, BAR_QUERIES, min_bar_points, score_min)
    if found is None:
        raise ValueError("no grab bar with usable depth is in view")
    score, points, query = found
    raw_count = len(points)
    points = _trim(points)
    center = np.median(points, axis=0)
    axis = _horizontal_axis(points - center)
    top_z = float(np.percentile(points[:, 2], 92.0))
    along = (points - center) @ axis
    span_low = float(np.percentile(along, 2.0))
    span_high = float(np.percentile(along, 98.0))

    # The straight run, not the mask's extent; and only points a tube could have
    # given, refitting the axis and crown from them (see the two helpers).
    end_z: tuple[float, float] | None = None
    run_span = _straight_run(points, center, axis, bin_m, elbow_drop_m, min_bin=20)
    if run_span is not None and run_span[1] - run_span[0] >= 0.05:
        low, high, slope, intercept = run_span
        along = (points - center) @ axis
        # Slice edges round outward; the run never extends past the mask itself.
        low = max(low, float(np.percentile(along, 2.0)))
        high = min(high, float(np.percentile(along, 98.0)))
        straight = points[(along >= low) & (along <= high)]
        kept = straight[_on_tube(straight, center, axis, (slope, intercept), tube_lateral_m, tube_below_m, tube_above_m)]
        if len(kept) >= min_bar_points:
            mask_span = float(np.percentile(along, 98.0)) - float(np.percentile(along, 2.0))
            refit_center = np.median(kept, axis=0)
            axis = _horizontal_axis(kept - refit_center)
            # The crown line again, on the kept points and the refitted axis:
            # its value at each end is that end's height.
            u = (kept - refit_center) @ axis
            top = kept[:, 2]
            slope, intercept = np.polyfit(u, top, 1)
            residual = top - (intercept + slope * u)
            intercept += float(np.percentile(residual, 92.0))
            shift = float((refit_center - center)[:2] @ axis[:2])
            span_low, span_high = low - shift, high - shift
            center = refit_center
            end_z = (float(intercept + slope * span_low), float(intercept + slope * span_high))
            top_z = float(intercept)
            print(
                f"[locate_bar] straight run {1000.0 * (span_high - span_low):.0f} mm of the "
                f"{1000.0 * mask_span:.0f} mm mask (elbows dropped); {len(kept)} of {len(straight)} points on the "
                f"tube; crown {end_z[0]:.3f} -> {end_z[1]:.3f} m end to end"
            )
    else:
        print("[locate_bar] no straight run found under the crown; using the mask's extent")
    print(
        f"[locate_bar] {query!r} score={score:.3f} points={raw_count} "
        f"length={span_high - span_low:.3f}m top_z={top_z:.3f}m"
    )

    start, end = span_low + end_margin_m, span_high - end_margin_m
    stripe_found = False
    # With find_stripe off the whole bar is the job: no stripe is looked for.
    stripe = _best_cloud(ctx, camera, STRIPE_QUERIES, min_stripe_points, score_min) if find_stripe else None
    if stripe is not None:
        offset = stripe[1] - center
        projected = offset @ axis
        lateral = np.linalg.norm(offset - np.outer(projected, axis), axis=1)
        on_bar = lateral <= stripe_lateral_m
        if int(np.count_nonzero(on_bar)) >= min_stripe_points:
            low = float(np.percentile(projected[on_bar], 3.0))
            high = float(np.percentile(projected[on_bar], 97.0))
            if high - low >= 0.01:
                start = max(span_low, low - stripe_margin_m)
                end = min(span_high, high + stripe_margin_m)
                stripe_found = True
                print(
                    f"[locate_bar] stripe {stripe[2]!r} score={stripe[0]:.3f} "
                    f"spans {end - start:.3f}m of the bar"
                )
    if not stripe_found:
        print("[locate_bar] " + ("no marker stripe segmented; " if find_stripe else "") + "wiping the whole bar")
    if end - start < 0.03:
        middle = 0.5 * (span_low + span_high)
        half = max(0.05, 0.25 * (span_high - span_low))
        start, end = middle - half, middle + half

    # A stretch at one end of the bar is kept for the steadying hand: "left" is
    # the +y end (the left arm's side, the left of an overhead view of the
    # bench), "right" the -y end. The wipe never enters it, stripe or not.
    if reserve_end in ("left", "right"):
        high_is_left = float((center + span_high * axis)[1]) >= float((center + span_low * axis)[1])
        reserve_high = high_is_left == (reserve_end == "left")
        if reserve_high:
            end = min(end, span_high - float(reserve_m))
        else:
            start = max(start, span_low + float(reserve_m))
        if end - start < 0.03:
            raise ValueError(
                f"only {1000.0 * (span_high - span_low):.0f} mm of bar in view: no room to wipe beside the "
                f"{1000.0 * float(reserve_m):.0f} mm kept for the {reserve_end} hand"
            )
        print(f"[locate_bar] the {reserve_end} {1000.0 * float(reserve_m):.0f} mm of the bar is kept for the hold")
        # Only the far share of the bar from the hold is wiped: a stroke run up
        # to the steadying hand put the two hands into each other (the twin
        # preview, with ~10 cm between them along the bar).
        if float(wipe_fraction) < 1.0:
            share = float(wipe_fraction) * (span_high - span_low)
            if reserve_high:
                end = min(end, span_low + share)
            else:
                start = max(start, span_high - share)
            print(f"[locate_bar] wiping the {100.0 * float(wipe_fraction):.0f}% of the bar away from the hold "
                  f"({1000.0 * (end - start):.0f} mm)")

    first = center + start * axis
    last = center + end * axis
    first[2] = top_z
    last[2] = top_z
    # The bar's own ends, on the crown: the steadying hand takes the bar on the
    # stretch between one of these and the stripe, so it needs both.
    end_low = center + span_low * axis
    end_high = center + span_high * axis
    end_low[2] = top_z if end_z is None else end_z[0]
    end_high[2] = top_z if end_z is None else end_z[1]
    return {
        "bar_center": _vec(center),
        "bar_axis": _vec(axis),
        "bar_top_z": top_z,
        "wipe_p0": _vec(first),
        "wipe_p1": _vec(last),
        "bar_end_low": _vec(end_low),
        "bar_end_high": _vec(end_high),
        "stripe_found": bool(stripe_found),
    }
