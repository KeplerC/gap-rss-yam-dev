"""The sponge, and every pose the rest of the episode needs.

Three decisions live here, all of them measured rather than assumed:

- **The closing heading is chosen for the hold, not for the wipe.** It used to
  be put across the bar so the fingers would straddle the rail, and that cost
  the last run the whole stripe: jaws across the rail meet the traverse -- which
  runs along it -- on the pad faces, and the sponge was dragged out of them
  47 mm of hand travel to 7 mm of sponge. The wipe stage turns the wrist onto
  its own frame now, so the pick is free to take the firmest hold there is: the
  sponge's own narrowest axis, with the bar-perpendicular width kept only as the
  fallback for a principal-axis fit the hand will not span.
- **The press height comes from the sponge, not from a constant.** The hand
  holds the sponge ``grasp_z - bottom_z`` above its bottom face, so pressing
  that face onto the bar puts the TCP at ``bar_top_z + that distance``, less the
  interference the foam is asked to take.

  ``bottom_z`` used to be ``robot.describe_workspace``'s ``surface_z``, and that
  is what cost the last run every episode. The packet's own numbers: the press
  height worked out to 0.9074 against a bar top of 0.8926, so the policy
  believed it was holding the sponge 22.8 mm above its bottom face -- while the
  sponge it put back down came to rest with its bottom at 0.7608 and its top,
  perceived to the millimetre, at 0.7908. A 30 mm sponge, held 12 mm above its
  own underside, was being carried to the rail on a 40.8 mm model of itself.
  **The stated ``surface_z`` is 10.8 mm below the surface this sponge stands
  on**, so every press was commanded ~11 mm high: the sponge hovered over the
  stripe and four traverses rubbed nothing. Only the ``max_press_m`` clamp
  bottoming out put the one episode that cleaned anything onto the bar at all.

  So the surface under the sponge is **measured** here rather than stated: the
  sponge hides its own underside from every camera, but the thing it is
  standing on is in plain view a few pixels outside its silhouette, in the same
  depth frame the sponge was found in. The stated height stays as the fallback
  for a ring that resolves no depth.
- **Where it came from is recorded now**, while the sponge is still on its spot:
  the place pose is the grasp pose, a few millimetres high so the sponge drops
  onto the surface rather than being driven into it.
- **The wrist walks the stripe minus the sponge, not the stripe.** The face
  reaches half its own length past the wrist along the rail in *both*
  directions, so a traverse whose ends are pulled in by that half-length still
  sweeps the marker end to end. Walking the whole stripe instead buys nothing
  and costs the hold: the last run's first pass moved the hand 110 mm along the
  rail and the sponge 15, and the arm ran out on the way -- the transit's reach
  probe stood on 81 mm of a 135 mm stripe, and every stroke after the first
  finished 150-180 mm short of the end it asked for, rubbing an empty hand. The
  one episode on record that cleaned its stripe outright traversed 45 mm. So
  the ends are inset by the sponge's own half-length, less a margin that keeps
  the end patches under *moving* sponge rather than grazed at one extreme of
  the stroke, and the walk is floored so there is always a rub to make.
"""

from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

SPONGE_QUERIES = ("white sponge", "sponge", "white foam block", "white block")


class Output(TypedDict):
    grasp_pose: dict[str, Any]
    grasp_rotation_flipped: dict[str, float]
    place_pose: dict[str, Any]
    wipe_a: dict[str, Any]
    wipe_b: dict[str, Any]
    grip_width: float
    approach_dir: dict[str, float]


def _camera(cameras: list[dict[str, Any]], camera_name: str = "") -> dict[str, Any]:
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
) -> tuple[float, np.ndarray, str, Any] | None:
    """The best mask, its cloud, and the mask itself -- the surface fit needs it."""
    best: tuple[float, np.ndarray, str, Any] | None = None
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
                best = (value, points, query, mask)
        if best is not None and best[0] >= good_score:
            break
    return best


def _ring_mask(mask: Any, gap_fraction: float = 0.10, band_fraction: float = 0.35) -> Any:
    """A frame of pixels standing off the object's silhouette box.

    The gap keeps the frame clear of the mask's own edge, where a single view's
    depth runs off the object onto nothing; the band is wide enough to carry
    depth of its own. Both scale with the object, so the frame sits the same
    distance out whatever the camera makes the sponge look like.
    """
    grid = np.asarray(mask)
    if grid.ndim > 2:
        grid = grid.reshape(grid.shape[-2], grid.shape[-1])
    filled = grid > 0
    rows = np.flatnonzero(filled.any(axis=1))
    cols = np.flatnonzero(filled.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    reach = max(int(rows[-1] - rows[0]), int(cols[-1] - cols[0]))
    gap = max(4, int(round(float(gap_fraction) * reach)))
    band = max(8, int(round(float(band_fraction) * reach)))
    height, width = filled.shape
    ring = np.zeros((height, width), dtype=np.uint8)
    ring[
        max(0, int(rows[0]) - gap - band) : min(height, int(rows[-1]) + gap + band + 1),
        max(0, int(cols[0]) - gap - band) : min(width, int(cols[-1]) + gap + band + 1),
    ] = 1
    ring[
        max(0, int(rows[0]) - gap) : min(height, int(rows[-1]) + gap + 1),
        max(0, int(cols[0]) - gap) : min(width, int(cols[-1]) + gap + 1),
    ] = 0
    return ring


def _support_z(
    ctx: NodeContext,
    camera: dict[str, Any],
    mask: Any,
    top_z: float,
    min_points: int = 40,
    max_height_m: float = 0.15,
) -> float | None:
    """The height of whatever the object is standing on, read around its edge.

    Median rather than mean, and only over points below the object's own top: a
    frame drawn around a silhouette can clip a neighbour or the rail, and one
    intruder must not move the answer.
    """
    ring = _ring_mask(mask)
    if ring is None:
        return None
    points = _cloud(ctx, camera, ring)
    if len(points) < int(min_points):
        return None
    under = points[
        (points[:, 2] < float(top_z) - 0.002) & (points[:, 2] > float(top_z) - float(max_height_m))
    ]
    if len(under) < int(min_points):
        return None
    return float(np.median(under[:, 2]))


def _trim(points: np.ndarray) -> np.ndarray:
    if len(points) < 8:
        return points
    low = np.percentile(points, 2.0, axis=0)
    high = np.percentile(points, 98.0, axis=0)
    kept = points[np.all((points >= low) & (points <= high), axis=1)]
    return kept if len(kept) >= 8 else points


def _width_along(xy: np.ndarray, center: np.ndarray, direction: np.ndarray) -> float:
    projected = (xy - center) @ direction
    return float(np.percentile(projected, 98.0) - np.percentile(projected, 2.0))


def run(
    ctx: NodeContext,
    cameras: list[dict[str, Any]],
    bar_axis: dict[str, float],
    bar_top_z: float,
    wipe_p0: dict[str, float],
    wipe_p1: dict[str, float],
    camera_name: str = "",
    arm_id: int = 0,
    score_min: float = 0.05,
    grip_depth_m: float = 0.018,
    press_m: float = 0.006,
    max_press_fraction: float = 0.35,
    max_depth_fraction: float = 0.45,
    reach_bias_m: float = 0.0,
    place_clearance_m: float = 0.005,
    end_overhang_m: float = 0.012,
    min_travel_m: float = 0.04,
    min_points: int = 30,
    jaws_on_bar: str = "across",
    approach_tilt_deg: float = 0.0,
    pad_half_width_m: float = 0.010,
) -> Output:
    camera = _camera(cameras, camera_name)
    found = _best_cloud(ctx, camera, SPONGE_QUERIES, min_points, score_min)
    if found is None:
        raise ValueError("no white sponge with usable depth is in view")
    score, points, query, mask = found
    points = _trim(points)

    workspace = ctx.tool("robot.describe_workspace", arm_id=arm_id)
    hand = ctx.tool("robot.describe_gripper", arm_id=arm_id)
    surface_z = float(workspace["surface_z"])
    max_width = float(hand["max_grasp_width_m"])
    min_width = float(hand["min_grasp_width_m"])

    # A single view sees only the sponge's top face, so its underside is the
    # surface it stands on rather than anything in the cloud -- and that surface
    # is measured beside it, not taken from the cell's stated one, which sat
    # 11 mm low and lifted every press clean off the rail.
    top_z = float(np.percentile(points[:, 2], 95.0))
    bottom_z = _support_z(ctx, camera, mask, top_z)
    if bottom_z is None:
        bottom_z = surface_z
        print("[plan] no depth around the sponge to stand it on; using the stated surface height")
    else:
        print(
            f"[plan] the sponge stands on z={bottom_z:.4f}, "
            f"{1000.0 * (bottom_z - surface_z):+.0f} mm off the stated surface"
        )
    height = top_z - bottom_z
    if not 0.005 < height < 0.15:
        print(f"[plan] implausible sponge height {height:.3f}m against the surface; assuming 40 mm")
        height = 0.04
        bottom_z = top_z - height

    xy = points[:, :2]
    center = np.mean(xy, axis=0)
    axis = np.array([float(bar_axis["x"]), float(bar_axis["y"])], dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    across = np.array([-axis[1], axis[0]]) / norm if norm > 1.0e-6 else np.array([1.0, 0.0])
    _, vectors = np.linalg.eigh(np.cov((xy - center).T))
    short = np.array([float(vectors[0, 0]), float(vectors[1, 0])], dtype=np.float64)

    ceiling = 0.92 * max_width
    width_across = _width_along(xy, center, across)
    width_short = _width_along(xy, center, short)
    if width_short <= ceiling:
        close_dir, grip_width = short, width_short
    elif width_across <= ceiling:
        close_dir, grip_width = across, width_across
        print(
            f"[plan] the sponge's own short axis is {width_short * 1000.0:.0f} mm, past the hand; "
            "closing across the bar-perpendicular width instead"
        )
    else:
        raise ValueError(
            f"the sponge is wider than the hand on every axis "
            f"({width_short * 1000.0:.0f} mm > {ceiling * 1000.0:.0f} mm)"
        )
    grip_width = float(min(max(grip_width, min_width), max_width))
    heading = float(np.degrees(np.arctan2(close_dir[1], close_dir[0])))
    # `approach_tilt_deg` leans the fingers out away from the arm instead of
    # straight down, so the wrist stays inboard: a sponge far out from the base
    # was grasped top-down and then could not be lifted (the straight 12 cm
    # climb at (0.604, -0.491) missed by 60 mm). The lean is about the closing
    # axis only -- the pads still meet the same two faces square -- and toward
    # whichever side of the slot faces away from the arm's home hand, which on
    # the folded YAM stands over its base. The sponge rides in the hand at that
    # lean; the transit reads it back off the carried rotation.
    approach = np.array([0.0, 0.0, -1.0])
    if float(approach_tilt_deg) > 0.0:
        home = ctx.tool("robot.describe_arm", arm_id=arm_id)["home_pose"]["position"]
        outward = center - np.array([float(home["x"]), float(home["y"])])
        outward = outward / max(float(np.linalg.norm(outward)), 1.0e-9)
        slot = np.array([-close_dir[1], close_dir[0]], dtype=np.float64)
        if float(slot @ outward) < 0.0:
            slot = -slot
        t = np.radians(float(approach_tilt_deg))
        approach = np.array([np.sin(t) * slot[0], np.sin(t) * slot[1], -np.cos(t)])
        print(
            f"[plan] grasping {float(approach_tilt_deg):.0f} deg off vertical, leaning away from the arm "
            f"({float(slot @ outward):.2f} of the lean is radial)"
        )
    frame = ctx.tool(
        "robot.grasp_frame",
        approach={"x": float(approach[0]), "y": float(approach[1]), "z": float(approach[2])},
        close_heading_deg=heading,
        arm_id=arm_id,
    )
    rotation = dict(frame["rotation"])
    flipped = dict(frame["rotation_flipped"])

    # How deep the pad tips go under the sponge's top, never deeper than
    # `max_depth_fraction` of its height: what is left under the jaws is the
    # foam the press works through, and with too little of it the pad tips
    # meet the bar before the sponge does.
    grasp_z = top_z - min(float(grip_depth_m), float(max_depth_fraction) * height)
    # Leaning, the pads' downhill corners stand lower than the tool point.
    grasp_z += float(pad_half_width_m) * float(np.sqrt(max(0.0, 1.0 - approach[2] ** 2)))
    position = {"x": float(center[0]), "y": float(center[1]), "z": float(grasp_z)}
    # `reach_bias_m` sends the hand that much lower than the geometry says,
    # because on the bench it lands high; the place pose and the wipe's press
    # geometry below keep the measured grasp height, which is where the hand
    # is expected to actually end up.
    grasp_pose = {"position": {**position, "z": float(grasp_z - float(reach_bias_m))}, "rotation": dict(rotation)}
    place_pose = {
        "position": {**position, "z": float(grasp_z + place_clearance_m)},
        "rotation": dict(rotation),
    }

    # The interference is taken out of the foam standing *below the jaws*, so it
    # is bounded by that and not only by a constant: press a third of it and the
    # fingers still straddle the rail with room, press all of it and they land
    # on the bar. On this sponge the fraction is slack and `press_m` binds.
    hold_above_bottom = float(grasp_z - bottom_z)
    press = min(float(press_m), float(max_press_fraction) * max(hold_above_bottom, 0.0))
    wipe_z = float(bar_top_z) + hold_above_bottom - press
    if wipe_z <= surface_z + 0.01:
        raise ValueError("the computed press height is at or under the work surface")

    first = np.array([float(wipe_p0["x"]), float(wipe_p0["y"])], dtype=np.float64)
    last = np.array([float(wipe_p1["x"]), float(wipe_p1["y"])], dtype=np.float64)
    stroke = last - first
    length = float(np.linalg.norm(stroke))
    if length < 0.02:
        raise ValueError(f"the wipe stretch is only {length * 1000.0:.0f} mm long")
    stroke /= length

    # **The wrist walks the stripe minus the sponge.** The wipe stage turns the
    # jaws across the rail, so the dimension of the sponge that ends up lying
    # along the stripe is the one square to the closing direction -- and half of
    # it hangs past the wrist at each end of the traverse for free. Pulling the
    # stroke ends in by that half-length sweeps the same marker over a shorter
    # walk: shorter is what the arm can actually stand on (the last run's probe
    # reached 81 mm of a 135 mm stripe) and what the grip can hold (110 mm of
    # hand to 15 mm of sponge on the pass that lost it).
    #
    # `end_overhang_m` is how much sponge is still allowed past the stripe's end
    # at the extreme of the stroke. It is what makes the end patches get rubbed
    # rather than touched: with a zero margin the last millimetre of marker is
    # only ever under the sponge at one instant of a traverse.
    # With the wipe's jaws along the bar (`jaws_on_bar="along"`, the transit's
    # `jaws`) it is the gripped width that lies along the stripe instead.
    perpendicular = np.array([-close_dir[1], close_dir[0]], dtype=np.float64)
    sponge_along = _width_along(xy, center, close_dir if jaws_on_bar == "along" else perpendicular)
    inset = max(0.0, 0.5 * sponge_along - float(end_overhang_m))
    inset = min(inset, 0.5 * max(length - float(min_travel_m), 0.0))
    first = first + inset * stroke
    last = last - inset * stroke
    wipe_a = {
        "position": {"x": float(first[0]), "y": float(first[1]), "z": wipe_z},
        "rotation": dict(rotation),
    }
    wipe_b = {
        "position": {"x": float(last[0]), "y": float(last[1]), "z": wipe_z},
        "rotation": dict(rotation),
    }
    print(
        f"[plan] {query!r} score={score:.3f} grip={grip_width * 1000.0:.0f}mm heading={heading:.0f}deg "
        f"grasp_z={grasp_z:.3f} height={height * 1000.0:.0f}mm "
        f"hold_above_bottom={hold_above_bottom * 1000.0:.0f}mm press={press * 1000.0:.0f}mm "
        f"wipe_z={wipe_z:.3f} stripe={length * 1000.0:.0f}mm "
        f"sponge_along={sponge_along * 1000.0:.0f}mm inset={inset * 1000.0:.0f}mm "
        f"walk={(length - 2.0 * inset) * 1000.0:.0f}mm"
    )
    return {
        "grasp_pose": grasp_pose,
        "grasp_rotation_flipped": flipped,
        "place_pose": place_pose,
        "wipe_a": wipe_a,
        "wipe_b": wipe_b,
        "grip_width": grip_width,
        "approach_dir": {"x": float(approach[0]), "y": float(approach[1]), "z": float(approach[2])},
    }
