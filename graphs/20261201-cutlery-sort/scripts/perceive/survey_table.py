"""Read the bench from the fixed overhead camera: the black tray, the divider laid
along it, the compartment either side, and the cutlery still lying outside.

One script in three modes, because each is the same parse of the same frame:

- ``scene`` (setup): a tray and a divider are in view and leave two
  compartments wide enough to drop cutlery into. Routes ``ready`` / ``no_tray``.
- ``pick`` (each pass of an arm's loop): of the ``target_class`` objects lying
  OUTSIDE the tray, the one with the most room round its grasp point (so the
  jaws do not come down on a neighbour); where in the ``side`` compartment it
  goes; and the loop counter. Routes ``found`` / ``none_left`` / ``give_up``.
- ``audit`` (finish): nothing of either class left outside the tray and
  nothing in the wrong compartment. Routes ``sorted`` / ``leftovers``.

**Sides are the robot's.** Looking out from the bases (+x), RIGHT of the divider
is the -y side: the right arm's (arm 0), which is also where the forks start.

The divider is whatever SAM3 calls a ruler inside the tray; without one, the
tray's own long centre line stands in, and the log says so. Footprints are cast
onto the plane the object lies on (see ``cutlery_geometry``); depth is used for
heights only -- the tray rim and the divider's top, which set how high the
place lets go, and the mat, which is logged against the stated height.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from gap import NodeContext

CLASS_QUERIES = {"fork": ("fork",), "spoon": ("spoon",)}
TRAY_QUERIES = ("black tray", "black box", "tray")
DIVIDER_QUERIES = ("wooden ruler", "ruler", "wooden stick")


def _shared() -> Any:
    path = Path(__file__).with_name("cutlery_geometry.py")
    spec = importlib.util.spec_from_file_location(f"_cutlery_geometry_{id(path)}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Output(TypedDict):
    route: str
    tries: int
    target: dict[str, Any]
    look_at: dict[str, float]
    slot: dict[str, float]
    bin: dict[str, Any]
    bins: dict[str, Any]
    remaining: int
    in_bin: int
    mat_z: float
    summary: str


def _heights(geo: Any, frame: dict[str, Any], mask: np.ndarray, low: float, high: float) -> np.ndarray:
    points = geo.depth_points(frame, mask, stride=2)
    if len(points) == 0:
        return np.zeros(0)
    z = points[:, 2]
    return z[(z > low) & (z < high)]


def _tray(geo: Any, ctx: NodeContext, frame: dict[str, Any], mat_z: float, score_min: float) -> dict[str, Any] | None:
    """The best tray-sized mask: its rim height, footprint and frame."""
    best = None
    for score, mask, query in geo.segment(ctx, frame, TRAY_QUERIES, score_min, max_results=3, stop_at_first=True):
        z = _heights(geo, frame, mask, mat_z - 0.01, mat_z + 0.20)
        rim_z = float(np.percentile(z, 90.0)) if z.size >= 50 else mat_z + 0.05
        floor_z = float(np.percentile(z, 20.0)) if z.size >= 50 else float("nan")
        points = geo.footprint(mask, frame, rim_z)
        if len(points) < 200:
            continue
        centre, major, minor = geo.principal(points)
        along = (points - centre) @ major
        across = (points - centre) @ minor
        long_m = float(np.percentile(along, 98) - np.percentile(along, 2))
        short_m = float(np.percentile(across, 98) - np.percentile(across, 2))
        if not (0.12 <= long_m <= 0.60 and 0.08 <= short_m <= 0.45):
            print(f"[survey] {query!r} mask ({score:.2f}) is {long_m * 1000:.0f} x {short_m * 1000:.0f} mm; not a tray")
            continue
        candidate = {
            "score": score, "query": query, "mask": mask, "points": points, "center": centre,
            "major": major, "rim_z": rim_z, "floor_z": floor_z, "depth_points": int(z.size),
            "long_m": long_m, "short_m": short_m,
        }
        if best is None or score > best["score"]:
            best = candidate
    return best


def _divider(geo: Any, ctx: NodeContext, frame: dict[str, Any], tray: dict[str, Any], mat_z: float,
             score_min: float) -> dict[str, Any]:
    """The divider's centre line, half-width and top, in the tray's frame."""
    centre, major = tray["center"], tray["major"]
    minor = np.array([-major[1], major[0]])
    half_long, half_short = 0.5 * tray["long_m"], 0.5 * tray["short_m"]
    for score, mask, query in geo.segment(ctx, frame, DIVIDER_QUERIES, score_min, max_results=3, stop_at_first=True):
        z = _heights(geo, frame, mask, mat_z - 0.01, mat_z + 0.25)
        top_z = float(np.percentile(z, 90.0)) if z.size >= 30 else tray["rim_z"]
        points = geo.footprint(mask, frame, float(np.median(z)) if z.size >= 30 else tray["rim_z"])
        rel = points - centre
        inside = points[(np.abs(rel @ major) <= half_long) & (np.abs(rel @ minor) <= half_short)]
        if len(inside) < 100:
            continue
        line_centre, direction, normal = geo.principal(inside)
        if abs(float(direction @ major)) < np.cos(np.radians(30.0)):
            print(f"[survey] {query!r} ({score:.2f}) runs {np.degrees(np.arccos(abs(direction @ major))):.0f} deg "
                  "off the tray's long axis; not the divider")
            continue
        offset = (inside - line_centre) @ normal
        half_width = 0.5 * float(np.percentile(offset, 98) - np.percentile(offset, 2))
        return {"center": line_centre, "axis": direction, "half_width_m": min(max(half_width, 0.005), 0.03),
                "top_z": top_z, "found": True, "query": query, "score": score, "mask": mask}
    print("[survey] no divider found inside the tray; splitting it along its own long centre line")
    return {"center": np.asarray(centre), "axis": np.asarray(major), "half_width_m": 0.012,
            "top_z": tray["rim_z"], "found": False, "query": "", "score": 0.0, "mask": None}


def _bins(tray: dict[str, Any], divider: dict[str, Any], wall_margin_m: float) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Both compartments as rectangles in the divider's frame, and that frame."""
    d = np.asarray(divider["axis"], dtype=np.float64)
    if d[0] < 0.0:
        d = -d  # pointing away from the robot
    right = np.array([d[1], -d[0]])  # d = +x gives -y: the robot's right
    origin = np.asarray(divider["center"], dtype=np.float64)
    rel = tray["points"] - origin
    u, v = rel @ d, rel @ right
    u0, u1 = float(np.percentile(u, 2)) + wall_margin_m, float(np.percentile(u, 98)) - wall_margin_m
    top_z = max(float(tray["rim_z"]), float(divider["top_z"]))
    bins: dict[str, Any] = {}
    for side, sign in (("right", 1.0), ("left", -1.0)):
        across = sign * right
        v0 = float(divider["half_width_m"]) + wall_margin_m
        v1 = float(np.percentile(sign * v, 98)) - wall_margin_m
        centre = origin + 0.5 * (u0 + u1) * d + 0.5 * (v0 + v1) * across
        bins[side] = {
            "side": side,
            "center": {"x": float(centre[0]), "y": float(centre[1])},
            "axis": {"x": float(d[0]), "y": float(d[1])},
            "across": {"x": float(across[0]), "y": float(across[1])},
            "half_length_m": max(0.0, 0.5 * (u1 - u0)),
            "half_width_m": max(0.0, 0.5 * (v1 - v0)),
            "rim_z": float(tray["rim_z"]),
            "floor_z": float(tray["floor_z"]),
            "divider_top_z": float(divider["top_z"]),
            "top_z": top_z,
        }
    return bins, origin, d, right


def _objects(geo: Any, ctx: NodeContext, frame: dict[str, Any], plane_z: float, score_min: float,
             exclude: list[np.ndarray], profile_args: dict[str, float], min_length_m: float,
             max_length_m: float) -> list[dict[str, Any]]:
    """Every fork and spoon in view, each counted once under its likelier name."""
    detections = []
    for label, queries in CLASS_QUERIES.items():
        for score, mask, query in geo.segment(ctx, frame, queries, score_min, max_results=8):
            if any(geo.iou(mask, other) > 0.4 for other in exclude):
                continue
            points = geo.footprint(mask, frame, plane_z)
            shape = geo.profile(points, **profile_args)
            if shape is None:
                continue
            if not (min_length_m <= shape["length_m"] <= max_length_m) or shape["max_width_m"] > 0.08:
                continue
            if shape["length_m"] < 2.5 * shape["head_width_m"]:
                continue
            detections.append({"label": label, "score": score, "mask": mask, "points": points, **shape})
    detections.sort(key=lambda item: -item["score"])
    kept: list[dict[str, Any]] = []
    for item in detections:
        if all(geo.iou(item["mask"], other["mask"]) < 0.3 for other in kept):
            kept.append(item)
    return kept


def _clearance(item: dict[str, Any], others: list[dict[str, Any]]) -> float:
    grasp = np.asarray(item["grasp"])
    nearest = 1.0
    for other in others:
        if other is item:
            continue
        points = other["points"][:: max(1, len(other["points"]) // 2000)]
        nearest = min(nearest, float(np.min(np.linalg.norm(points - grasp, axis=1))))
    return nearest


def run(
    ctx: NodeContext,
    cameras: Any,
    mode: str = "pick",
    target_class: str = "",
    side: str = "",
    arm_id: int = 0,
    tries: int = 0,
    max_tries: int = 9,
    camera_name: str = "overhead",
    surface_z_m: float = 0.7618,
    object_height_m: float = 0.004,
    score_min: float = 0.2,
    wall_margin_m: float = 0.015,
    min_bin_width_m: float = 0.03,
    slot_pitch_m: float = 0.015,
    grasp_from_head_fraction: float = 0.45,
    max_grip_width_m: float = 0.022,
    min_length_m: float = 0.09,
    max_length_m: float = 0.30,
    clearance_cap_m: float = 0.06,
    reach_weight: float = 0.05,
) -> Output:
    geo = _shared()
    frame = geo.camera(cameras, camera_name)
    if frame is None:
        raise ValueError(f"the observation has no {camera_name!r} camera")
    mat_z = float(surface_z_m)

    tray = _tray(geo, ctx, frame, mat_z, score_min)
    if tray is None:
        if mode == "scene":
            print("[survey] no tray in the overhead view")
            return _empty("no_tray", tries, mat_z, "no tray in view")
        raise ValueError("no tray in the overhead view")
    divider = _divider(geo, ctx, frame, tray, mat_z, score_min)
    bins, origin, d, right = _bins(tray, divider, wall_margin_m)

    # The mat, read off the frame around everything found, for the log: this
    # camera's depth has read the mat 5-12 mm high (yam-bimanual-calib, 2026-12-01),
    # so the plan stands on the stated height or a wrist measurement instead.
    found_masks = [tray["mask"]] + ([divider["mask"]] if divider["mask"] is not None else [])
    print(
        f"[survey] tray {tray['long_m'] * 1000:.0f} x {tray['short_m'] * 1000:.0f} mm ({tray['query']!r} "
        f"{tray['score']:.2f}), rim z={tray['rim_z']:.3f}, floor z={tray['floor_z']:.3f}, divider "
        f"{'found' if divider['found'] else 'ASSUMED'} at ({origin[0]:.3f}, {origin[1]:.3f}) heading "
        f"{geo.heading_deg(d):.0f} deg, top z={divider['top_z']:.3f}"
    )
    for name in ("right", "left"):
        b = bins[name]
        print(f"[survey] {name} compartment centre ({b['center']['x']:.3f}, {b['center']['y']:.3f}), "
              f"{2000 * b['half_length_m']:.0f} x {2000 * b['half_width_m']:.0f} mm usable")

    if mode == "scene":
        narrow = [n for n, b in bins.items() if 2.0 * b["half_width_m"] < float(min_bin_width_m)]
        if narrow:
            print(f"[survey] the {', '.join(narrow)} compartment is under {min_bin_width_m * 1000:.0f} mm wide")
            return _empty("no_tray", tries, mat_z, "compartment too narrow", bins=bins)
        free = geo.dilate(np.zeros_like(tray["mask"]), 0)
        for m in found_masks:
            free |= m
        free = ~geo.dilate(free, 6)
        mat = _heights(geo, frame, free, mat_z - 0.03, mat_z + 0.03)
        if mat.size >= 100:
            print(f"[survey] the overhead reads the mat at z={float(np.median(mat)):.4f}; "
                  f"planning on the stated {mat_z:.4f}")
        return _empty("ready", 0, mat_z, "tray and divider in view", bins=bins)

    profile_args = {"from_head_fraction": float(grasp_from_head_fraction), "max_grip_width_m": float(max_grip_width_m)}
    objects = _objects(geo, ctx, frame, mat_z + float(object_height_m), score_min, found_masks[1:],
                       profile_args, float(min_length_m), float(max_length_m))
    # In the tray or not, and which half, by the centre of the footprint.
    tray_rel = tray["points"] - origin
    tu, tv = tray_rel @ d, tray_rel @ right
    u_lo, u_hi = float(np.percentile(tu, 2)) - 0.01, float(np.percentile(tu, 98)) + 0.01
    v_lo, v_hi = float(np.percentile(tv, 2)) - 0.01, float(np.percentile(tv, 98)) + 0.01
    for item in objects:
        rel = np.asarray(item["center"]) - origin
        u, v = float(rel @ d), float(rel @ right)
        item["in_tray"] = u_lo <= u <= u_hi and v_lo <= v <= v_hi
        item["compartment"] = ("right" if v > 0.0 else "left") if item["in_tray"] else ""
    for item in objects:
        where = f"in the {item['compartment']} compartment" if item["in_tray"] else "outside"
        print(f"[survey] {item['label']} ({item['score']:.2f}) at ({item['center'][0]:.3f}, {item['center'][1]:.3f}), "
              f"{item['length_m'] * 1000:.0f} mm long, head {item['head_width_m'] * 1000:.0f} mm, {where}")

    if mode == "audit":
        outside = [o for o in objects if not o["in_tray"]]
        wrong = [o for o in objects if o["in_tray"] and o["compartment"] != ("right" if o["label"] == "fork" else "left")]
        counts = {
            label: {
                "right": sum(1 for o in objects if o["label"] == label and o["compartment"] == "right"),
                "left": sum(1 for o in objects if o["label"] == label and o["compartment"] == "left"),
                "outside": sum(1 for o in outside if o["label"] == label),
            }
            for label in CLASS_QUERIES
        }
        summary = (f"forks right/left/outside {counts['fork']['right']}/{counts['fork']['left']}/{counts['fork']['outside']}, "
                   f"spoons right/left/outside {counts['spoon']['right']}/{counts['spoon']['left']}/{counts['spoon']['outside']}")
        print(f"[audit] {summary}")
        return _empty("sorted" if not outside and not wrong else "leftovers", tries, mat_z, summary, bins=bins,
                      remaining=len(outside))

    if target_class not in CLASS_QUERIES:
        raise ValueError(f"target_class must be one of {sorted(CLASS_QUERIES)}, got {target_class!r}")
    if side not in bins:
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    bin_ = bins[side]
    todo = [o for o in objects if o["label"] == target_class and not o["in_tray"]]
    in_bin = sum(1 for o in objects if o["label"] == target_class and o["compartment"] == side)
    if not todo:
        print(f"[survey] no {target_class} left outside the tray ({in_bin} in the {side} compartment)")
        return _empty("none_left", tries, mat_z, f"no {target_class} left", bins=bins, bin_=bin_, in_bin=in_bin)
    if int(tries) >= int(max_tries):
        print(f"[survey] {len(todo)} {target_class}(s) still out after {tries} tries; giving up on them")
        return _empty("give_up", tries, mat_z, f"{len(todo)} {target_class} left after {tries} tries",
                      bins=bins, bin_=bin_, remaining=len(todo), in_bin=in_bin)

    base = ctx.tool("robot.describe_arm", arm_id=arm_id)["home_pose"]["position"]
    base_xy = np.array([float(base["x"]), float(base["y"])])
    for item in todo:
        item["clearance_m"] = _clearance(item, objects)
        item["reach_m"] = float(np.linalg.norm(np.asarray(item["grasp"]) - base_xy))
        item["rank"] = min(item["clearance_m"], float(clearance_cap_m)) - float(reach_weight) * item["reach_m"]
    pick = max(todo, key=lambda item: item["rank"])

    # Where it goes: the compartment's centre line, stepped across it so the
    # pieces do not all land on top of one another.
    pattern = (0, 1, -1, 2, -2)
    step = pattern[in_bin % len(pattern)] * float(slot_pitch_m)
    room = max(0.0, float(bin_["half_width_m"]) - 0.012)
    step = float(np.clip(step, -room, room))
    slot = geo.xy(bin_["center"]) + step * geo.xy(bin_["across"])

    target = {
        "label": pick["label"],
        "score": float(pick["score"]),
        "center": geo.as_xy(pick["center"]),
        "grasp": geo.as_xy(pick["grasp"]),
        "axis": geo.as_xy(pick["axis"]),
        "normal": geo.as_xy(pick["normal"]),
        "length_m": float(pick["length_m"]),
        "grip_width_m": float(pick["grip_width_m"]),
        "head_width_m": float(pick["head_width_m"]),
        "clearance_m": float(pick["clearance_m"]),
    }
    print(
        f"[survey] {target_class} {int(tries) + 1}/{max_tries}: picking the one at ({pick['center'][0]:.3f}, "
        f"{pick['center'][1]:.3f}) -- grasp ({pick['grasp'][0]:.3f}, {pick['grasp'][1]:.3f}), "
        f"{pick['grip_width_m'] * 1000:.0f} mm across, {pick['clearance_m'] * 1000:.0f} mm clear; "
        f"{len(todo)} out, {in_bin} already in the {side} compartment; slot ({slot[0]:.3f}, {slot[1]:.3f})"
    )
    return {
        "route": "found",
        "tries": int(tries) + 1,
        "target": target,
        "look_at": geo.as_xy(pick["center"]),
        "slot": geo.as_xy(slot),
        "bin": bin_,
        "bins": bins,
        "remaining": len(todo),
        "in_bin": int(in_bin),
        "mat_z": mat_z,
        "summary": f"{target_class} at ({pick['center'][0]:.3f}, {pick['center'][1]:.3f})",
    }


def _empty(route: str, tries: int, mat_z: float, summary: str, bins: dict | None = None,
           bin_: dict | None = None, remaining: int = 0, in_bin: int = 0) -> Output:
    return {
        "route": route,
        "tries": int(tries),
        "target": {},
        "look_at": {"x": 0.0, "y": 0.0},
        "slot": {"x": 0.0, "y": 0.0},
        "bin": dict(bin_ or {}),
        "bins": dict(bins or {}),
        "remaining": int(remaining),
        "in_bin": int(in_bin),
        "mat_z": float(mat_z),
        "summary": summary,
    }
