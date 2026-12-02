"""Put the support (left) hand on the bar, beside the wipe, and close on the tube.

This is the steadying hold the scripted ``surface_prep`` take makes and the
learned graph had dropped, then a light close: on a bolted bar it steadies
rather than carries, so the squeeze is small on purpose.

**From the side, aligned with the bar** (``grasp="side"``, the default). The
hand comes in square to the bar from the robot's side of it -- moving away from
its own base -- with the jaws closing across the tube and the gripper's third
axis along the bar. Reaching the tube from straight above (``grasp="top"``, the
sim take's way) drives the wrist toward its joint limits on this bench.

**Tilted, not level.** A level approach was unreachable on the first live
preview: the bar stands ~25 cm in front of the left base, and a hand held level
and pointing out there folds the arm flat -- every IK solution pinned joint 3 at
its lower limit and still missed by 9-112 mm. So the approach is pitched down by
``tilt_deg`` -- the first of ``tilts_deg`` that plans -- rotating it about the
bar's own axis: the hand comes over and behind the tube at an angle, the wrist
stands higher and further back, and the jaws still close square across the tube
with the gripper aligned along it. The hand stages ``standoff_m`` back along
that line and slides in on it with the wrist locked.

**Where it takes the bar is chosen, not fixed.** The hold goes on the stretch
between the stripe and the bar end nearer the support hand, inset from that end
and kept ``hand_clear_m`` past the stripe so no stroke -- and no sponge
overhanging the stroke's end -- runs into the pads. When that stretch is too
short (no stripe segmented, so the whole bar is the wipe; or a stripe running to
the end) there is nowhere to hold that the wipe will not hit, and the stage
says so and routes ``skipped`` with the hand home. The wipe runs either way.

Nothing here aborts the episode on its own account: every failure after the arm
has moved backs the hand off the bar and homes it before routing ``skipped``,
so the work arm never starts with the support hand half-way onto the tube.
"""

import math
from typing import Any, TypedDict

from gap import NodeContext

AXES = ("x", "y", "z")


class Output(TypedDict):
    route: str
    holding: bool
    hold_pose: dict[str, Any]
    approach_dir: dict[str, float]
    reason: str


def _point(position: dict[str, float]) -> dict[str, float]:
    return {key: float(position[key]) for key in AXES}


def _flat(one: dict[str, float], other: dict[str, float]) -> float:
    return math.hypot(float(one["x"]) - float(other["x"]), float(one["y"]) - float(other["y"]))


def _reaches(plan: Any, tolerance: float, needs_planned: bool) -> bool:
    plan = plan or {}
    if not isinstance(plan, dict) or not plan.get("trajectory"):
        return False
    if needs_planned and not plan.get("planned"):
        return False
    error = plan.get("position_error_m")
    return error is None or float(error) <= float(tolerance)


def _skipped(reason: str, hold_pose: dict[str, Any] | None = None) -> Output:
    print(f"[hold_bar] no hold: {reason}")
    return {
        "route": "skipped", "holding": False, "hold_pose": hold_pose or {},
        "approach_dir": {"x": 0.0, "y": 0.0, "z": 0.0}, "reason": reason,
    }


def _back_off(ctx: NodeContext, arm_id: int, distance_m: float, away: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> None:
    """Open, leave the tube along ``away`` (up, or back out of a side grasp) if a line plans, then home."""
    ctx.tool("robot.open_gripper", settle_steps=30, arm_id=arm_id)
    here = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    up = {"position": _point(here["position"]), "rotation": dict(here["rotation"])}
    for key, component in zip(AXES, away):
        up["position"][key] += float(distance_m) * float(component)
    for orientation, tolerance in (("lock", 0.01), ("axis", 0.02)):
        plan = ctx.tool(
            "motion.plan_linear",
            end=up,
            arm_id=arm_id,
            orientation=orientation,
            tolerance=tolerance,
            num_waypoints=8,
        )
        if _reaches(plan, 0.02, True):
            ctx.tool("robot.execute_trajectory", trajectory=plan["trajectory"], arm_id=arm_id)
            break
    ctx.tool("robot.go_home", arm_id=arm_id)


def _qmul(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    w1, x1, y1, z1 = (float(a[k]) for k in "wxyz")
    w2, x2, y2, z2 = (float(b[k]) for k in "wxyz")
    return {
        "w": w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        "x": w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        "y": w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        "z": w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    }


def _x_axis(q: dict[str, float]) -> tuple[float, float, float]:
    """The rotation's own x axis, in the world."""
    w, x, y, z = (float(q[k]) for k in "wxyz")
    return (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y))


def _about(axis: tuple[float, float, float], angle_rad: float) -> dict[str, float]:
    """A world-frame rotation of ``angle_rad`` about the unit ``axis``, as wxyz."""
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    return {"w": math.cos(half), "x": axis[0] * s, "y": axis[1] * s, "z": axis[2] * s}


def _hold_point(
    bar_axis: dict[str, float],
    bar_end_low: dict[str, float],
    bar_end_high: dict[str, float],
    wipe_p0: dict[str, float],
    wipe_p1: dict[str, float],
    hand: dict[str, float],
    end_margin_m: float,
    hand_clear_m: float,
    side: str = "",
) -> tuple[dict[str, float] | None, str]:
    """The point on the crown to hold, on the support hand's side of the stripe.

    ``side`` names the end: "left" is the +y end (the left of an overhead view),
    "right" the -y end; empty takes the end nearest the support hand.
    """
    axis = (float(bar_axis["x"]), float(bar_axis["y"]))
    norm = math.hypot(*axis)
    if norm < 1.0e-6:
        return None, "the bar axis is degenerate"
    axis = (axis[0] / norm, axis[1] / norm)
    if side in ("left", "right"):
        ends = sorted((_point(bar_end_low), _point(bar_end_high)), key=lambda end: float(end["y"]),
                      reverse=(side == "left"))
    else:
        ends = sorted((_point(bar_end_low), _point(bar_end_high)), key=lambda end: _flat(end, hand))
    near_end = ends[0]
    stripe_end = min((_point(wipe_p0), _point(wipe_p1)), key=lambda end: _flat(end, near_end))

    def along(point: dict[str, float]) -> float:
        return float(point["x"]) * axis[0] + float(point["y"]) * axis[1]

    sign = 1.0 if along(near_end) >= along(stripe_end) else -1.0
    room = sign * (along(near_end) - along(stripe_end))
    if room < float(end_margin_m) + float(hand_clear_m):
        return None, (
            f"only {room * 1000.0:.0f} mm of bar between the stripe and its end on the support side; "
            f"the hold needs {1000.0 * (float(end_margin_m) + float(hand_clear_m)):.0f}"
        )
    # As far out as the end margin allows, never nearer the stripe than the clearance.
    offset = room - float(end_margin_m)
    hold = {
        "x": float(stripe_end["x"]) + sign * offset * axis[0],
        "y": float(stripe_end["y"]) + sign * offset * axis[1],
        "z": float(near_end["z"]),
    }
    print(
        f"[hold_bar] {room * 1000.0:.0f} mm of bar past the stripe on the support side; "
        f"holding {offset * 1000.0:.0f} mm out from the stripe's end"
    )
    return hold, ""


def _settle_on(
    ctx: NodeContext,
    target: dict[str, Any],
    arm_id: int,
    tolerance_m: float = 0.003,
    max_corrections: int = 2,
    max_step_m: float = 0.02,
    commanded: list[float] | None = None,
) -> float:
    """Re-aim by the measured residual until the hand is within `tolerance_m` of `target`.

    The real arm settles off its commanded pose and stays there: the first
    live hold ended 12 mm from its target -- 11.6 mm high, 6.5 mm short along
    the approach -- and with pads 15 mm long that put the tube at the
    fingertips and the jaws closed in front of it. Each correction aims past
    the target by the residual, as a short timed straight line with the wrist
    locked, at most `max_step_m` at a time.
    """
    goal = [float(target["position"][k]) for k in AXES]
    # The command the arm was last sent toward. `None`: it has not been sent to
    # this target at all yet, so the first step is the target itself. Each
    # correction then moves the COMMAND by the measured shortfall -- command +=
    # goal - measured -- never "goal minus residual", which overshoots whenever
    # the last command was not the goal.
    command = None if commanded is None else [float(c) for c in commanded]
    error = math.inf
    for attempt in range(int(max_corrections) + 2):
        here = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]["position"]
        shortfall = [goal[i] - float(here[k]) for i, k in enumerate(AXES)]
        error = math.sqrt(sum(r * r for r in shortfall))
        if command is not None and (error <= float(tolerance_m) or attempt > int(max_corrections)):
            break
        if command is None:
            step = list(goal)
        else:
            scale = min(1.0, float(max_step_m) / max(error, 1.0e-9))
            step = [command[i] + scale * shortfall[i] for i in range(3)]
        command = step
        aim = {key: command[i] for i, key in enumerate(AXES)}
        plan = ctx.tool("motion.plan_linear", end={"position": aim, "rotation": dict(target["rotation"])},
                        arm_id=arm_id, orientation="lock", tolerance=0.004, num_waypoints=4)
        if not _reaches(plan, 0.006, True):
            break
        ctx.tool("robot.execute_trajectory", trajectory=plan["trajectory"], arm_id=arm_id)
        if attempt > 0 or commanded is not None:
            print(f"[hold_bar] {error * 1000.0:.1f} mm off the hold; command moved by the shortfall")
    return error


def _side_grasp(
    ctx: NodeContext,
    point: dict[str, float],
    bar_axis: dict[str, float],
    hand: dict[str, float],
    arm_id: int,
    tube_diameter_m: float,
    standoff_m: float,
    squeeze_m: float,
    tolerance_m: float,
    max_reach_error_m: float,
    min_fraction: float,
    tilts_deg: list[float],
    pad_center_m: float = 0.0,
    reach_bias_m: float = 0.0,
    housing_away: tuple[float, float] | None = None,
) -> Output:
    """Approach square to the bar from the hand's side, pitched down; jaws across the tube.

    ``housing_away`` (a horizontal direction along the bar) tries first the wrist
    half that hangs the gripper housing that way. The crank hand's grasp site is
    44.6 mm off the wrist axis along the site's own x, so the housing stands on
    the site's -x side; in the other half it hung over the stripe, into the
    path of the work hand's fingers at the stroke's end.
    """
    ax, ay = float(bar_axis["x"]), float(bar_axis["y"])
    norm = math.hypot(ax, ay)
    ax, ay = ax / norm, ay / norm
    # Square to the bar, pointing from the support hand toward it: the hand
    # moves away from its own base as it closes in.
    out = (-ay, ax)
    if (point["x"] - hand["x"]) * out[0] + (point["y"] - hand["y"]) * out[1] < 0.0:
        out = (ay, -ax)
    heading = math.degrees(math.atan2(ay, ax))

    ctx.tool("robot.open_gripper", settle_steps=30, arm_id=arm_id)

    # For each pitch, the approach turned down about the bar's axis -- so still
    # square to it -- and the frame built as: jaws closing ALONG the bar, turned
    # a quarter about the approach, which puts them across the tube (closing
    # axis = approach x bar) and the gripper's third axis along the bar. Stage
    # back along the approach; take the first pitch, standoff and wrist half
    # that plans cleanly with the wrist locked.
    staged = None
    tried = []
    for tilt in tilts_deg:
        t = math.radians(float(tilt))
        approach = (math.cos(t) * out[0], math.cos(t) * out[1], -math.sin(t))
        frame = ctx.tool(
            "robot.grasp_frame",
            approach={"x": approach[0], "y": approach[1], "z": approach[2]},
            close_heading_deg=heading,
            arm_id=arm_id,
        )
        quarter = _about(approach, 0.5 * math.pi)
        halves = [_qmul(quarter, dict(frame["rotation"])), _qmul(quarter, dict(frame["rotation_flipped"]))]
        if housing_away is not None:
            halves.sort(key=lambda q: _x_axis(q)[0] * housing_away[0] + _x_axis(q)[1] * housing_away[1])
        back = tuple(-c for c in approach)
        for distance in (float(standoff_m), 0.08, 0.06):
            pre = {key: point[key] + distance * back[i] for i, key in enumerate(AXES)}
            for rotation in halves:
                plan = ctx.tool("motion.plan_joint", pose={"position": pre, "rotation": rotation}, arm_id=arm_id,
                                orientation="lock")
                ok = _reaches(plan, 0.02, False) and float((plan or {}).get("rotation_error_rad", 0.0)) <= 0.15
                tried.append(f"{tilt:.0f}deg/{distance * 100:.0f}cm:"
                             f"{1000.0 * float((plan or {}).get('position_error_m', 1.0)):.0f}mm")
                if ok:
                    staged = (float(tilt), approach, back, rotation, plan)
                    break
            if staged is not None:
                break
        if staged is not None:
            break
    if staged is None:
        ctx.tool("robot.go_home", arm_id=arm_id)
        return _skipped("no staging pose beside the bar plans for the support arm at any pitch "
                        f"({', '.join(tried[:12])})", {"position": dict(point)})
    tilt, approach, back, rotation, plan = staged
    # The TCP is i2rt's grasp_site, on the pad tips: go `pad_center_m` further in
    # along the approach so the tube sits at mid-pad, not at the fingertips.
    point = {key: point[key] + float(pad_center_m) * approach[i] for i, key in enumerate(AXES)}
    # ...and `reach_bias_m` further: on the bench the hand lands short of where it is sent.
    point = {key: point[key] + float(reach_bias_m) * approach[i] for i, key in enumerate(AXES)}
    approach_dir = {"x": approach[0], "y": approach[1], "z": approach[2]}
    print(f"[hold_bar] staging {tilt:.0f} deg below level, square to the bar")
    ctx.tool("robot.execute_trajectory", trajectory=plan["trajectory"], arm_id=arm_id)
    target = {"position": dict(point), "rotation": dict(rotation)}

    # In on a straight line, the wrist held: the gripper stays aligned with the bar.
    slide = None
    for orientation, tolerance in (("lock", float(tolerance_m)), ("axis", max(float(tolerance_m), 0.01))):
        candidate = ctx.tool("motion.plan_linear", end=target, arm_id=arm_id, orientation=orientation,
                             tolerance=tolerance, num_waypoints=12)
        if _reaches(candidate, float(max_reach_error_m), True):
            slide = candidate
            break
    if slide is None:
        _back_off(ctx, arm_id, standoff_m, back)
        return _skipped("no straight slide onto the tube plans", target)
    ctx.tool("robot.execute_trajectory", trajectory=slide["trajectory"], arm_id=arm_id)

    error = _settle_on(ctx, target, arm_id, commanded=[float(target["position"][k]) for k in AXES])
    if error > float(max_reach_error_m):
        _back_off(ctx, arm_id, standoff_m, back)
        return _skipped(f"the support hand stopped {error * 1000.0:.0f} mm from the hold point", target)

    # Close on the tube. The jaw reading is logged, not judged: on this crank
    # hand it reads the COMMAND whether or not the tube is between the pads (a
    # held 25 mm tube read 20.4 mm against a 20 mm command; a clean miss read
    # 22.2 against 22), because the pads and linkage take up the squeeze while
    # the motor reaches its angle. A check built on it gave up a good grasp.
    ctx.tool("robot.set_grip", object_width_m=float(tube_diameter_m), squeeze_m=float(squeeze_m),
             ramp_steps=40, settle_steps=30, arm_id=arm_id)
    span = float(ctx.tool("robot.describe_gripper", arm_id=arm_id).get("span_m", 0.0)) or 0.075
    gap = float(ctx.tool("robot.get_gripper", arm_id=arm_id)["position"]) * span
    reached = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    print(
        f"[hold_bar] side grasp at ({point['x']:.3f}, {point['y']:.3f}, {point['z']:.3f}), {tilt:.0f} deg below "
        f"level, approach ({approach[0]:+.2f}, {approach[1]:+.2f}, {approach[2]:+.2f}), {error * 1000.0:.1f} mm out, "
        f"jaws read {gap * 1000.0:.0f} mm"
    )
    return {"route": "holding", "holding": True, "hold_pose": reached, "approach_dir": approach_dir, "reason": ""}


def run(
    ctx: NodeContext,
    bar_axis: dict[str, float],
    bar_top_z: float,
    bar_end_low: dict[str, float],
    bar_end_high: dict[str, float],
    wipe_p0: dict[str, float],
    wipe_p1: dict[str, float],
    arm_id: int = 1,
    side: str = "",
    grasp: str = "side",
    tube_diameter_m: float = 0.025,
    above_axis_m: float = 0.004,
    standoff_m: float = 0.05,
    side_standoff_m: float = 0.10,
    pad_center_m: float = 0.0,
    reach_bias_m: float = 0.0,
    tilts_deg: list[float] | None = None,
    housing_away_from_stripe: bool = False,
    end_margin_m: float = 0.03,
    hand_clear_m: float = 0.05,
    squeeze_m: float = 0.003,
    tolerance_m: float = 0.006,
    max_reach_error_m: float = 0.015,
    min_fraction: float = 0.02,
) -> Output:
    hand = _point(ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]["position"])
    point, reason = _hold_point(
        bar_axis, bar_end_low, bar_end_high, wipe_p0, wipe_p1, hand, end_margin_m, hand_clear_m, side
    )
    if point is None:
        return _skipped(reason)
    # The crown was perceived; the pads want the axis, a radius below it. The
    # crown at the held end (the bar reports each end's own height) rather than
    # the bar's single top: the overhead reads a 15 mm rise end to end.
    crown = float(point.get("z", bar_top_z)) if float(point.get("z", 0.0)) > 0.0 else float(bar_top_z)
    if grasp == "side":
        point["z"] = crown - 0.5 * float(tube_diameter_m)  # the pads close on the axis, over and under it
        away = None
        if housing_away_from_stripe:
            mid = [0.5 * (float(wipe_p0[k]) + float(wipe_p1[k])) for k in ("x", "y")]
            away = (float(point["x"]) - mid[0], float(point["y"]) - mid[1])
            norm = math.hypot(*away) or 1.0
            away = (away[0] / norm, away[1] / norm)
        return _side_grasp(
            ctx, point, bar_axis, hand, arm_id, tube_diameter_m, side_standoff_m, squeeze_m,
            tolerance_m, max_reach_error_m, min_fraction, list(tilts_deg or (45.0, 30.0, 60.0, 20.0, 70.0)),
            pad_center_m, reach_bias_m=reach_bias_m, housing_away=away,
        )
    point["z"] = crown - 0.5 * float(tube_diameter_m) + float(above_axis_m)

    # Jaws across the tube: the bar runs along `bar_axis`, so they close along
    # (-axis.y, axis.x) -- the same heading the wipe frame uses.
    heading = math.degrees(math.atan2(float(bar_axis["x"]), -float(bar_axis["y"])))
    frame = ctx.tool(
        "robot.grasp_frame",
        approach={"x": 0.0, "y": 0.0, "z": -1.0},
        close_heading_deg=heading,
        arm_id=arm_id,
    )
    halves = [dict(frame["rotation"]), dict(frame["rotation_flipped"])]
    target = {"position": dict(point), "rotation": halves[0]}

    ctx.tool("robot.open_gripper", settle_steps=30, arm_id=arm_id)

    # Over the hold first -- the trap the sim page found is a hand that came in
    # low and swept the elbow -- stepping the hover down while it will not plan.
    hovered = False
    for rise in (float(standoff_m), 0.08, 0.035):
        hover = {"position": {**point, "z": point["z"] + rise}, "rotation": halves[0]}
        transit = ctx.tool("motion.plan_joint", pose=hover, arm_id=arm_id, orientation="axis")
        if not _reaches(transit, 0.02, False):
            continue
        ctx.tool("robot.execute_trajectory", trajectory=transit["trajectory"], arm_id=arm_id)
        hovered = True
        break
    if not hovered:
        ctx.tool("robot.go_home", arm_id=arm_id)
        return _skipped("no hover over the hold point plans for the support arm", target)

    # Set the roll where the hand stands, on whichever half of the turn plans cheaper.
    here = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    best: tuple[float, dict[str, float], dict[str, Any]] | None = None
    for rotation in halves:
        plan = ctx.tool(
            "motion.plan_joint",
            pose={"position": _point(here["position"]), "rotation": rotation},
            arm_id=arm_id,
            orientation="lock",
        )
        if not (plan or {}).get("trajectory"):
            continue
        cost = float(plan.get("position_error_m", 0.0)) + 0.05 * float(plan.get("rotation_error_rad", 0.0))
        if best is None or cost < best[0]:
            best = (cost, rotation, plan)
    if best is not None:
        ctx.tool("robot.execute_trajectory", trajectory=best[2]["trajectory"], arm_id=arm_id)
        target["rotation"] = dict(best[1])
    else:
        print("[hold_bar] neither half of the across-the-tube turn planned; descending in the roll it has")
        target["rotation"] = dict(here["rotation"])

    descent = None
    for orientation, tolerance in (("lock", float(tolerance_m)), ("axis", max(float(tolerance_m), 0.01))):
        plan = ctx.tool(
            "motion.plan_linear",
            end=target,
            arm_id=arm_id,
            orientation=orientation,
            tolerance=tolerance,
            num_waypoints=10,
        )
        if _reaches(plan, float(max_reach_error_m), True):
            descent = plan
            break
    if descent is None:
        _back_off(ctx, arm_id, standoff_m)
        return _skipped("no straight descent onto the tube plans", target)
    ctx.tool("robot.execute_trajectory", trajectory=descent["trajectory"], arm_id=arm_id)

    reached = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    error = math.dist([reached["position"][k] for k in AXES], [point[k] for k in AXES])
    if error > float(max_reach_error_m):
        _back_off(ctx, arm_id, standoff_m)
        return _skipped(f"the support hand stopped {error * 1000.0:.0f} mm from the hold point", target)

    ctx.tool(
        "robot.set_grip",
        object_width_m=float(tube_diameter_m),
        squeeze_m=float(squeeze_m),
        ramp_steps=40,
        settle_steps=30,
        arm_id=arm_id,
    )
    fraction = float(ctx.tool("robot.get_gripper", arm_id=arm_id)["position"])
    if fraction <= float(min_fraction):
        _back_off(ctx, arm_id, standoff_m)
        return _skipped("the jaws closed to their stop: the tube is not between the pads", target)

    print(
        f"[hold_bar] holding the bar at ({point['x']:.3f}, {point['y']:.3f}, {point['z']:.3f}), "
        f"{error * 1000.0:.1f} mm out, jaws at {fraction:.3f}"
    )
    return {
        "route": "holding", "holding": True, "hold_pose": reached,
        "approach_dir": {"x": 0.0, "y": 0.0, "z": -1.0}, "reason": "",
    }
