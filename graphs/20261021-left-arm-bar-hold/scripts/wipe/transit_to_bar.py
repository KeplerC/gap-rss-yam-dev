"""Carry the sponge over the stripe with the roll that keeps its face flat.

Two things this stage used to inherit are commanded here instead, because the
last run showed both of them being lost:

- **The roll.** ``motion.plan_joint(orientation="axis")`` holds the approach
  direction only, and the wrist arrived at the bar 74-79 deg off the roll the
  sponge was picked up with -- the face meant to rub the stripe met it with a
  corner, so four full traverses cleaned 0.00 of the patch and the wipe force
  never left zero. The rotation measured while the sponge was held is now the
  rotation asked for, and the arrival is checked against straight-down.
- **The endpoint.** ``plan_joint`` reports ``position_error_m`` instead of
  refusing, and one episode flew to a hover 230 mm below the one it asked for
  and then failed every plan out of that posture. Nothing is executed here
  unless the plan says it lands where it was asked to.

The far end of a stripe is not always inside this arm's envelope, and the
envelope narrows as the hand climbs. So the hover steps down from the carry
height until one plans.

**The jaws stand across the rail, not along it.** Standing them along it -- one
pad in front of the sponge, one behind, so the stroke pushes the sponge into a
pad rather than dragging it across both pad faces -- is the better story and the
worse frame, and the last run separated the two cleanly:

- Episode 3, the one episode of twelve that cleaned the stripe (1.00), wiped
  with its close axis 97 deg off the bar -- *across* the rail. Its transit lost
  the commanded frame to a servo and the strokes ran in the roll the hand was
  actually in. The sponge tracked the hand to within 3 mm on every traverse:
  45/42, 45/44, 46/46, 45/45 mm of hand and sponge.
- Episode 0 held the commanded along-the-bar frame to 3 deg and cleaned 0.29.
  Its first traverse moved the hand 62 mm and the sponge 22; by the third the
  sponge was 51 mm out of the jaws, by the fourth 117 mm below them, and it
  finished the episode on the table beside the bar.

Along the rail the pads can only touch the sponge's two end faces, and they stop
at the bar's top because that is where the rail is: the drag lives at the bottom
face, well under that grip, and it rolls the sponge out from between them.
Across the rail the pads stand on the sponge's two large faces and straddle the
bar, so they hold further down, the drag is taken by friction over the whole
face rather than by a pad edge, and the sponge's long axis lies along the stripe
-- which is also where its free over-travel past the wrist comes from.

**The reach probe picks where to stand, not how far to wipe.** It asks one
question -- can the wrist stand there, *from the posture it is in now* -- and the
last run trimmed the stroke to its answer: 93 mm of a 155 mm stripe, and a
cleaned fraction of 0.585 that tracked that trim to within a percent. But the
stroke stage walks a traverse in 60 mm pieces, each replanned from where the hand
has already got to, and a point that refuses from beside the sponge routinely
plans from halfway down the rail. So the full stripe is handed on, the walk stops
itself where the arm runs out, and the probe is spent only on choosing the entry.

**A frame the wrist will not turn onto is not a frame to keep commanding.** The
two halves of the along-the-bar turn are equally face-down, and to a reach probe
that holds the approach axis and frees the roll they are indistinguishable by
construction -- so the half nearest the carried roll is the one taken, being the
one the wrist has a chance of reaching. When even that turn does not take, the
rotation handed on is the one the hand is actually in: the last run arrived
119 deg off its chosen frame and then measured every locked plan in the stroke
stage against it, each refusal falling through to a free wrist that let the roll
wander further.

**Tipping the hand along the bar is not a candidate, on purpose.** A leaning
hand meets the rail with the sponge's downhill *edge* instead of its face, and
that edge sits ``(L/2)·cos(lean) - h·sin(lean)`` from the wrist rather than the
flat ``L/2`` -- so every degree of lean costs contact reach as well as contact
area. Worse, the last run leaned *toward* the end it was trying to reach, which
puts the downhill edge on the near side of the wrist: the probe reported the
tool point standing over 100% of the stripe while the sponge was actually
sweeping a band shifted 30 mm back toward the end it had already cleaned. A flat
hand's face reaches L/2 past the wrist in both directions for free, and that is
the only over-travel the stripe's end patches need.

Nothing is given up silently: the stage reports the stretch the probe stood on
beside the stretch it handed to the strokes, so a run that still cannot cover the
bar says which of the two ran out.
"""

import math
from typing import Any, TypedDict

from gap import NodeContext

AXES = ("x", "y", "z")
# What a plan asked to hold the roll may still lose before it is worth less
# than trying the next planner in the cascade.
HELD_RAD = 0.35


class Output(TypedDict):
    turned: bool
    covered_m: float
    reach_m: float
    stripe_m: float
    tilt_deg: float
    trimmed: bool
    wipe_rotation: dict[str, float]
    wipe_a: dict[str, Any]
    wipe_b: dict[str, Any]
    hover_pose: dict[str, Any]
    press_dir: dict[str, float]
    crown_z: float
    tube_radius_m: float
    pitch_deg: float
    face_in_hand: dict[str, float]


def _quat(rotation: dict[str, float]) -> dict[str, float]:
    return {key: float(rotation.get(key, 0.0)) for key in ("w", "x", "y", "z")}


def _point(position: dict[str, float]) -> dict[str, float]:
    return {key: float(position[key]) for key in AXES}


def _tilt_deg(rotation: dict[str, float]) -> float:
    """How far the hand's approach axis has fallen away from straight down."""
    q = _quat(rotation)
    down = -(1.0 - 2.0 * (q["x"] ** 2 + q["y"] ** 2))
    return math.degrees(math.acos(max(-1.0, min(1.0, down))))


def _rotate(q: dict[str, float], v: Any) -> list[float]:
    """``v`` turned by ``q`` (w, x, y, z)."""
    w, x, y, z = q["w"], q["x"], q["y"], q["z"]
    vx, vy, vz = (float(c) for c in v)
    tx, ty, tz = 2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx)
    return [vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)]


def _mul(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    return {
        "w": a["w"] * b["w"] - a["x"] * b["x"] - a["y"] * b["y"] - a["z"] * b["z"],
        "x": a["w"] * b["x"] + a["x"] * b["w"] + a["y"] * b["z"] - a["z"] * b["y"],
        "y": a["w"] * b["y"] - a["x"] * b["z"] + a["y"] * b["w"] + a["z"] * b["x"],
        "z": a["w"] * b["z"] + a["x"] * b["y"] - a["y"] * b["x"] + a["z"] * b["w"],
    }


def _from_to(u: Any, v: Any) -> dict[str, float]:
    """The shortest turn taking unit ``u`` onto unit ``v``."""
    c = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    w = 1.0 + sum(u[i] * v[i] for i in range(3))
    norm = math.sqrt(w * w + sum(k * k for k in c)) or 1.0
    return {"w": w / norm, "x": c[0] / norm, "y": c[1] / norm, "z": c[2] / norm}


def _drift_deg(one: dict[str, float], other: dict[str, float]) -> float:
    """The turn between two orientations, either way round the half-turn."""
    a, b = _quat(one), _quat(other)
    dot = abs(sum(a[key] * b[key] for key in ("w", "x", "y", "z")))
    return math.degrees(2.0 * math.acos(max(0.0, min(1.0, dot))))


def _lerp(near: dict[str, float], far: dict[str, float], fraction: float) -> dict[str, float]:
    return {key: near[key] + fraction * (far[key] - near[key]) for key in AXES}


def _span(one: dict[str, float], other: dict[str, float]) -> float:
    return math.dist([one[key] for key in AXES], [other[key] for key in AXES])


def _reaches(
    plan: Any, tolerance: float, needs_planned: bool, max_rotation_rad: float | None = None
) -> bool:
    """A plan worth running: it exists, and it ends where it was asked to.

    A locked plan is also asked what it did with the rotation -- ``plan_joint``
    reports ``rotation_error_rad`` rather than refusing, and a lock that landed
    the wrist somewhere else is worth less than the next planner in the list.
    """
    plan = plan or {}
    if not isinstance(plan, dict) or not plan.get("trajectory"):
        return False
    if needs_planned and not plan.get("planned"):
        return False
    error = plan.get("position_error_m")
    if error is not None and float(error) > float(tolerance):
        return False
    if max_rotation_rad is not None:
        turned = plan.get("rotation_error_rad")
        if turned is not None and float(turned) > float(max_rotation_rad):
            return False
    return True


def _joint_lock(
    ctx: NodeContext, pose: dict[str, Any], arm_id: int, tolerance: float, waypoints: int
) -> Any:
    return ctx.tool("motion.plan_joint", pose=pose, arm_id=arm_id, orientation="lock")


def _joint_free(
    ctx: NodeContext, pose: dict[str, Any], arm_id: int, tolerance: float, waypoints: int
) -> Any:
    return ctx.tool("motion.plan_joint", pose=pose, arm_id=arm_id, orientation="axis")


def _line_lock(
    ctx: NodeContext, pose: dict[str, Any], arm_id: int, tolerance: float, waypoints: int
) -> Any:
    return ctx.tool(
        "motion.plan_linear",
        end=pose,
        arm_id=arm_id,
        orientation="lock",
        tolerance=float(tolerance),
        num_waypoints=int(waypoints),
    )


def _line_free(
    ctx: NodeContext, pose: dict[str, Any], arm_id: int, tolerance: float, waypoints: int
) -> Any:
    return ctx.tool(
        "motion.plan_linear",
        end=pose,
        arm_id=arm_id,
        orientation="axis",
        tolerance=max(float(tolerance), 0.02),
        num_waypoints=int(waypoints),
    )


# (planner, does a refusal count against it, how far the roll may go) -- each
# planner names its own tool, so the cascade carries functions, not names.
JOINT_LOCK = (_joint_lock, False, HELD_RAD)
LINE_LOCK = (_line_lock, True, HELD_RAD)
JOINT_FREE = (_joint_free, False, None)
LINE_FREE = (_line_free, True, None)


def _plan_hold(
    ctx: NodeContext,
    pose: dict[str, Any],
    arm_id: int,
    tolerance: float,
    prefer: str = "joint",
    waypoints: int = 10,
) -> dict[str, Any] | None:
    """Reach `pose` keeping its rotation, by whichever planner will hold it."""
    order = (
        (LINE_LOCK, LINE_FREE, JOINT_LOCK, JOINT_FREE)
        if prefer == "line"
        else (JOINT_LOCK, LINE_LOCK, JOINT_FREE, LINE_FREE)
    )
    for planner, needs_planned, max_rotation_rad in order:
        plan = planner(ctx, pose, arm_id, tolerance, waypoints)
        if _reaches(plan, tolerance, needs_planned, max_rotation_rad):
            return plan
    return None


class _Press:
    """Heights along the press direction, so one stroke routine serves a straight-down and a tilted wipe.

    Every height in this stage -- the perceived press height, the probe's bites,
    the stroke height -- is stated the way the perceive stage measured it: as
    the TCP's z for a hand pressing straight down onto the crown. With the hand
    tilted about the bar's axis (``approach`` pitched toward the bar from the
    robot's side, so the wrist stays inboard and away from the YAM's joint
    limits) the sponge's face meets the tube where the tube's surface faces it,
    not at the crown, and pushes along ``approach``. ``at`` maps a height onto
    that geometry: the face touches the tube at ``axis - r * approach``, the TCP
    stands ``press_z - crown_z`` (the measured sponge-face-to-TCP distance less
    the press) behind it along the approach, and every height above or below
    ``press_z`` is a step back or forward along the approach. ``height`` is the
    inverse, for a measured TCP. With ``approach`` straight down both reduce
    exactly to "the TCP at this xy and this z".
    """

    def __init__(self, approach: Any, crown_z: float, radius_m: float, press_z: float) -> None:
        a = [float(approach[k]) for k in AXES] if isinstance(approach, dict) else list(approach)
        norm = math.sqrt(sum(c * c for c in a)) or 1.0
        self.a = [c / norm for c in a]
        self.u = [-c for c in self.a]  # back off
        self.crown_z = float(crown_z) if crown_z and crown_z > 0.0 else float(press_z)
        self.r = float(radius_m)
        self.press_z = float(press_z)
        self.d = self.press_z - self.crown_z

    @property
    def tilted(self) -> bool:
        return abs(self.a[2] + 1.0) > 1.0e-6

    def _base(self, line_point: dict[str, float]) -> list[float]:
        axis = [float(line_point["x"]), float(line_point["y"]), self.crown_z - self.r]
        return [axis[i] - (self.r + self.d) * self.a[i] for i in range(3)]

    def at(self, line_point: dict[str, float], height: float) -> dict[str, float]:
        base = self._base(line_point)
        step = float(height) - self.press_z
        return {key: base[i] + step * self.u[i] for i, key in enumerate(AXES)}

    def height(self, tcp: dict[str, float], line_point: dict[str, float]) -> float:
        base = self._base(line_point)
        return self.press_z + sum((float(tcp[key]) - base[i]) * self.u[i] for i, key in enumerate(AXES))

    # The sponge's face normal in the hand's own frame. Picked straight down it is
    # the approach axis (local +z); picked leaning it is that lean, and the face,
    # not the fingers, is what has to meet the press direction.
    face = (0.0, 0.0, 1.0)

    def off_approach_deg(self, rotation: dict[str, float]) -> float:
        """How far the sponge's face normal is from the press direction."""
        z_axis = _rotate(_quat(rotation), self.face)
        dot = sum(z_axis[i] * self.a[i] for i in range(3))
        return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def _holds(
    ctx: NodeContext, point: dict[str, float], rotation: dict[str, float], arm_id: int, tolerance: float
) -> bool:
    """Can the arm stand at this point at all? A plan, not a move."""
    plan = ctx.tool(
        "motion.plan_joint",
        pose={"position": dict(point), "rotation": _quat(rotation)},
        arm_id=arm_id,
        orientation="axis",
    )
    return _reaches(plan, tolerance, False)


def _reach_span(
    ctx: NodeContext,
    first: dict[str, float],
    last: dict[str, float],
    rotation: dict[str, float],
    arm_id: int,
    tolerance: float,
    samples: tuple[float, ...],
    press: "_Press | None" = None,
) -> tuple[float, float] | None:
    """Which stretch of `first`->`last` this posture can stand on, as fractions."""

    def stand(f: float) -> dict[str, float]:
        point = _lerp(first, last, f)
        return press.at(point, press.press_z) if press is not None else point

    held = [f for f in samples if _holds(ctx, stand(f), rotation, arm_id, tolerance)]
    if not held:
        return None
    return min(held), max(held)


def _half_turns(
    ctx: NodeContext,
    along: dict[str, float],
    held: dict[str, float],
    arm_id: int,
    approach: tuple[float, float, float] = (0.0, 0.0, -1.0),
    jaws: str = "across",
    face: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> list[dict[str, float]]:
    """Both flat wipe frames -- jaws across the bar, face down -- nearest roll first.

    `robot.grasp_frame` hands back both halves of the turn and they are not
    interchangeable to the arm, so the half nearest the carried roll is the one
    taken: it is the one the wrist has a chance of actually turning onto, and
    both halves close along the same line, so they are the same frame to the
    sponge. The heading is the world direction the jaws close along, and it is
    square to the bar -- the bar runs along `along`, so the jaws close along
    (-along.y, along.x). That puts a pad on each of the sponge's large faces and
    the rail between them, which is the frame the one cleaned stripe of the last
    run was wiped in; see this module's header for the numbers.

    ``jaws="along"`` closes them along the bar instead. On this rig's crank hand
    the wrist camera stands 83 mm out square to the jaw line, so across the bar
    it points along the bar -- at the steadying arm, which it came within 4 mm
    of on the bench -- and along the bar it points toward or away from the robot.
    """
    if jaws == "along":
        heading = math.degrees(math.atan2(float(along["y"]), float(along["x"])))
    else:
        heading = math.degrees(math.atan2(float(along["x"]), -float(along["y"])))
    frame = ctx.tool(
        "robot.grasp_frame",
        # Tilted about the bar's axis the jaws still close square across it: the
        # heading is orthogonalised against the approach by grasp_frame.
        approach={"x": float(approach[0]), "y": float(approach[1]), "z": float(approach[2])},
        close_heading_deg=float(heading),
        arm_id=arm_id,
    )
    halves = [_quat(frame["rotation"]), _quat(frame["rotation_flipped"])]
    if abs(face[2] - 1.0) > 1.0e-9:
        # A sponge picked leaning rides in the hand at that lean: turn each half
        # so the face, rather than the fingers, points along the approach. The
        # lean was about the closing axis, so the jaws still close where asked.
        lean = _from_to(face, (0.0, 0.0, 1.0))
        halves = [_mul(half, lean) for half in halves]
    return sorted(halves, key=lambda half: _drift_deg(half, held))


def _roomiest_half(
    ctx: NodeContext,
    halves: list[dict[str, float]],
    points: list[dict[str, float]],
    press: "_Press",
    arm_id: int,
) -> dict[str, float]:
    """Of the two wipe frames (the same jaw line, the wrist rolled half a turn), the one with joint room.

    Both put the sponge on the bar the same way, so the choice is the arm's.
    Nearest-to-the-carried-roll used to decide it, and for a wipe tilted toward
    the robot that half rode joint 6 at its limit the whole stroke: the driver
    clamps there, and the hand would have rolled off the frame mid-traverse.
    So each half is solved at the stripe's ends and middle, and the one whose
    worst joint stands furthest from its limit is taken; a half that will not
    solve somewhere loses to one that does.
    """
    arm = ctx.tool("robot.describe_arm", arm_id=arm_id)
    lower, upper = arm["joint_limits"]["lower"], arm["joint_limits"]["upper"]
    best: tuple[float, dict[str, float]] | None = None
    for half in halves:
        room = math.inf
        for point in points:
            plan = ctx.tool("motion.plan_joint", pose={"position": press.at(point, press.press_z), "rotation": half},
                            arm_id=arm_id, orientation="lock")
            q = (plan or {}).get("joint_config")
            if not q or not _reaches(plan, 0.02, False, HELD_RAD):
                room = -math.inf
                break
            room = min(room, min(min(float(v) - lo, hi - float(v)) for v, lo, hi in zip(q, lower, upper)))
        if best is None or room > best[0]:
            best = (room, half)
    if best is not None and best[0] > -math.inf:
        print(f"[transit] wrist half with {math.degrees(best[0]):.0f} deg of joint room over the stripe")
    return best[1] if best is not None else halves[0]


def _enter(
    ctx: NodeContext,
    first: dict[str, float],
    last: dict[str, float],
    rotation: dict[str, float],
    arm_id: int,
    tolerance: float,
    heights: list[float],
    fractions: tuple[float, ...],
    press: "_Press | None" = None,
) -> tuple[dict[str, float], float, bool]:
    """The first pose over the stripe that plans, searching along it and down it.

    Returns the entry point, its height, and whether anything actually planned;
    when nothing does the caller still gets the first candidate to servo at.
    """
    for fraction in fractions:
        point = _lerp(first, last, fraction) if fraction > 0.0 else dict(first)
        for height in heights:
            at = press.at(point, height) if press is not None else {**point, "z": float(height)}
            # One free-wrist probe screens the candidate; the cascade -- four
            # calls a time -- is only spent on a pose known to be standable.
            if not _holds(ctx, at, rotation, arm_id, tolerance):
                continue
            candidate = {"position": at, "rotation": dict(rotation)}
            plan = _plan_hold(ctx, candidate, arm_id, tolerance, waypoints=12)
            if plan is None:
                continue
            ctx.tool("robot.execute_trajectory", trajectory=plan["trajectory"], arm_id=arm_id)
            if fraction > 0.0:
                print(f"[transit] entered the stripe {fraction:.0%} along it; its near end is out of reach")
            return point, float(height), True
    return dict(first), float(heights[min(1, len(heights) - 1)]), False


def _settle_roll(
    ctx: NodeContext, rotation: dict[str, float], arm_id: int, max_drift_deg: float, tolerance: float
) -> float:
    """Turn the wrist back onto the commanded frame where the hand already is.

    The reference is the frame this stage *chose*, not straight down: the two
    half-turns it picks between are both vertical, so only a drift measured
    against the chosen one can tell the hand it is in the wrong half.
    """
    here = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    tilt = _drift_deg(here["rotation"], rotation)
    if tilt <= float(max_drift_deg):
        return tilt
    pose = {"position": _point(here["position"]), "rotation": _quat(rotation)}
    turn = ctx.tool("motion.plan_joint", pose=pose, arm_id=arm_id, orientation="lock")
    if not _reaches(turn, tolerance, False, HELD_RAD):
        turn = ctx.tool(
            "motion.plan_linear",
            end=pose,
            arm_id=arm_id,
            orientation="lock",
            tolerance=float(tolerance),
            num_waypoints=10,
        )
        if not _reaches(turn, tolerance, True, HELD_RAD):
            print(f"[transit] the hand is {tilt:.0f} deg off the wipe frame and will not turn back in place")
            return tilt
    ctx.tool("robot.execute_trajectory", trajectory=turn["trajectory"], arm_id=arm_id)
    after = _drift_deg(ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]["rotation"], rotation)
    print(f"[transit] turned the hand from {tilt:.0f} to {after:.0f} deg off the wipe frame")
    return after


def run(
    ctx: NodeContext,
    wipe_a: dict[str, Any],
    wipe_b: dict[str, Any],
    carry_rotation: dict[str, float],
    arm_id: int = 0,
    clearance_m: float = 0.10,
    reach_tolerance_m: float = 0.02,
    max_drift_deg: float = 12.0,
    bar_top_z: float = 0.0,
    tube_radius_m: float = 0.0125,
    tilts_deg: list[float] | None = None,
    enter_end: str = "",
    jaws: str = "across",
    lean_in_hand: bool = False,
) -> Output:
    rotation = _quat(carry_rotation)
    carried_tilt = _tilt_deg(rotation)
    # `lean_in_hand`: the pick leaned the fingers and the sponge rides at that
    # lean. Its face was flat on the table when the jaws closed, so world-down
    # in the carried hand frame is where the face points.
    face = (0.0, 0.0, 1.0)
    if lean_in_hand and carried_tilt > 3.0:
        inverse = {"w": rotation["w"], "x": -rotation["x"], "y": -rotation["y"], "z": -rotation["z"]}
        face = tuple(_rotate(inverse, (0.0, 0.0, -1.0)))
        print(f"[transit] the sponge rides {carried_tilt:.0f} deg off the fingers; the wipe frame leans to match")
    elif carried_tilt > 30.0:
        held = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
        print(f"[transit] the recorded carry roll is {carried_tilt:.0f} deg off flat; using the held one")
        rotation = _quat(held["rotation"])

    first = _point(wipe_a["position"])
    last = _point(wipe_b["position"])
    press_z = float(first["z"])

    # Enter the stripe at the end the hand is already nearest; the sponge is
    # picked up on one side of the cell and either end of the bar may be the
    # near one depending on where this episode put them.
    here = _point(ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]["position"])
    if enter_end in ("+y", "-y"):
        # Enter at the named end -- the one beside the steadying hand -- so a
        # single stroke runs AWAY from the other arm and the retract after it
        # starts from the end with room. Stroking toward the steadying hand put
        # the two forearms into each other at the stroke's end on the bench.
        if (first["y"] < last["y"]) == (enter_end == "+y"):
            first, last = last, first
    elif _span(here, last) < _span(here, first):
        first, last = last, first

    # How much of the stripe a posture can stand on. The samples are fractions
    # of the stripe, so the answer is in stripe, not in millimetres of some
    # arm's envelope.
    stripe_m = max(_span(first, last), 1.0e-6)
    samples = tuple(step / 10.0 for step in range(11))
    carried = dict(rotation)
    along = {key: (last[key] - first[key]) / stripe_m for key in AXES}
    along["z"] = 0.0

    # **The jaws stand across the rail.** The frame that closes *along* it reads
    # better -- a pad fore and a pad aft of the stroke, pushing the sponge rather
    # than dragging it across two pad faces -- and the last run measured it
    # against the other one: the single episode that cleaned the stripe wiped 97
    # deg off the bar, its sponge tracking the hand to within 3 mm on every
    # traverse, while the episode that held the along-the-bar frame to 3 deg
    # moved its hand 62 mm to the sponge's 22 on the first traverse and had the
    # sponge on the table by the fourth. Along the rail the pads reach only the
    # sponge's end faces and stop at the bar's top; the drag is at the bottom
    # face, under that grip, and it rolls the sponge out. Across it they stand on
    # the large faces, straddle the rail, and hold the sponge's long axis along
    # the stripe.
    #
    # One probe, of the half-turn nearest the carried roll. Probing both halves
    # and keeping the one that reaches further was 22 plans that could not tell
    # them apart: `_holds` asks `plan_joint(orientation="axis")`, which holds the
    # approach direction and leaves the roll free, so two frames that differ only
    # in roll return the identical span by construction. Nearest-to-carried is
    # the half worth having for a different reason -- it is the one the wrist has
    # a chance of actually turning onto, and the last run stroked the whole
    # stripe 119 deg off the frame it had chosen. Across the bar that turn is
    # usually a small one: the pick closes on the sponge's own short axis, which
    # on a sponge lying square to the rail is already the across-the-bar
    # direction (10 deg away in episode 0, 7 in episode 3).
    # **Tilted toward the robot, about the bar's axis.** Straight down onto the
    # crown asks the YAM's wrist to fold over a bar ~35 cm out, which is where it
    # runs out of joint travel; pitched over from the robot's side the wrist
    # stays inboard and the sponge wipes the bar's inner (robot-facing) upper
    # quarter. The pitch is the first of `tilts_deg` the arm can enter the stripe
    # at; 0 is the old straight-down wipe and the last resort. See `_Press` for
    # how heights carry over to a tilted press.
    workspace = ctx.tool("robot.describe_workspace", arm_id=arm_id)
    carry_z = float(workspace.get("transport_z", 0.0) or 0.0)
    heights: list[float] = []
    for height in (
        max(carry_z, press_z + float(clearance_m)),
        press_z + 0.10,
        press_z + 0.07,
        press_z + 0.045,
        press_z + 0.03,
    ):
        if all(abs(height - kept) > 0.005 for kept in heights):
            heights.append(float(height))
    inward = (-float(along["y"]), float(along["x"]))
    middle = _lerp(first, last, 0.5)
    if (middle["x"] - here["x"]) * inward[0] + (middle["y"] - here["y"]) * inward[1] < 0.0:
        inward = (-inward[0], -inward[1])
    chosen = None
    for pitch in list(tilts_deg or (45.0, 30.0, 60.0, 20.0, 0.0)):
        t = math.radians(float(pitch))
        approach = (math.sin(t) * inward[0], math.sin(t) * inward[1], -math.cos(t))
        press = _Press({"x": approach[0], "y": approach[1], "z": approach[2]}, bar_top_z, tube_radius_m, press_z)
        press.face = face
        rotation = _roomiest_half(
            ctx, _half_turns(ctx, along, carried, arm_id, approach, jaws, face), [first, _lerp(first, last, 0.5), last],
            press, arm_id,
        )
        span = _reach_span(ctx, first, last, rotation, arm_id, reach_tolerance_m, samples, press)
        near = 0.0 if span is None else float(span[0])
        starts = tuple(sorted({min(1.0, round(near + step, 3)) for step in (0.0, 0.15, 0.3)}))
        # Straight down the hand can carry in its pick roll and turn in place
        # (one solve for a long transit AND a large turn lands in the wrong
        # basin); tilted, the turn is the whole point, so it enters in frame.
        entry, hover_z, reached = _enter(
            ctx, first, last, rotation if pitch > 0.0 else carried, arm_id, reach_tolerance_m, heights, starts, press
        )
        if reached:
            chosen = (float(pitch), press, rotation, span, entry, hover_z)
            break
        print(f"[transit] no entry over the stripe at {pitch:.0f} deg of tilt")
    if chosen is None:
        # Nothing planned at any pitch. A servo does not refuse: it gets as close
        # as the arm goes, straight down, and the contact-stopped descent in the
        # stroke stage starts from wherever that is.
        pitch = 0.0
        press = _Press({"x": 0.0, "y": 0.0, "z": -1.0}, bar_top_z, tube_radius_m, press_z)
        press.face = face
        rotation = _half_turns(ctx, along, carried, arm_id, jaws=jaws, face=face)[0]
        span = _reach_span(ctx, first, last, rotation, arm_id, reach_tolerance_m, samples, press)
        entry, hover_z = dict(first), float(heights[min(1, len(heights) - 1)])
        print("[transit] no pose over the stripe planned at any tilt; servoing over it straight down instead")
        ctx.tool(
            "robot.go_to_pose",
            pose={"position": {**entry, "z": float(hover_z)}, "rotation": dict(carried)},
            arm_id=arm_id,
        )
    else:
        pitch, press, rotation, span, entry, hover_z = chosen
        print(f"[transit] wiping {pitch:.0f} deg tilted toward the robot, jaws {jaws} the bar")
    first = entry
    turn_deg = _drift_deg(rotation, carried)
    turned = turn_deg > 1.0
    reach_m = 0.0 if span is None else (span[1] - span[0]) * stripe_m
    trimmed = span is not None and (span[1] - span[0]) < 0.999
    if span is None:
        print("[transit] the probe stands nowhere on the stripe; the strokes walk it anyway")
    elif trimmed:
        print(
            f"[transit] the probe stands on {span[0]:.0%}-{span[1]:.0%} of the stripe from here "
            f"({reach_m * 1000.0:.0f} of {stripe_m * 1000.0:.0f} mm); the strokes walk the whole of "
            f"it and stop where the arm runs out"
        )

    tilt = _settle_roll(ctx, rotation, arm_id, max_drift_deg, reach_tolerance_m)
    final = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]

    # **A frame the wrist will not turn onto is not a frame to keep commanding.**
    # The last run arrived 119 deg off the half-turn it had chosen, could not turn
    # back in place, and then handed that same unreachable rotation to the stroke
    # stage, where every locked plan was measured against it -- each refusal
    # dropping the piece to a free-wrist fallback that let the roll wander
    # further. What puts the sponge's face on the rail is the approach axis, and
    # every planner here holds that by default; the roll around it is not worth a
    # refused plan. So when the turn does not take, the frame handed on is the one
    # the hand is actually in, provided it is still face-down.
    flat_deg = press.off_approach_deg(final["rotation"])
    if tilt > float(max_drift_deg) and flat_deg <= 30.0:
        print(
            f"[transit] the wipe frame will not be held ({tilt:.0f} deg off) and the hand is "
            f"{flat_deg:.0f} deg off flat; wiping in the roll it is actually in"
        )
        rotation = _quat(final["rotation"])
        tilt = 0.0
        turned = _drift_deg(rotation, carried) > 1.0

    covered_m = _span(first, last)
    print(
        f"[transit] over the stripe at z={float(final['position']['z']):.3f} "
        f"(asked {hover_z:.3f}), half-turned={turned}, hand {tilt:.0f} deg off that frame, "
        f"stroke {covered_m * 1000.0:.0f} of {stripe_m * 1000.0:.0f} mm of stripe, "
        f"probe stood on {reach_m * 1000.0:.0f} mm"
    )
    return {
        "turned": bool(turned),
        "covered_m": float(covered_m),
        "reach_m": float(reach_m),
        "stripe_m": float(stripe_m),
        "tilt_deg": float(tilt),
        "trimmed": bool(trimmed),
        "wipe_rotation": dict(rotation),
        "wipe_a": {"position": dict(first), "rotation": dict(rotation)},
        "wipe_b": {"position": dict(last), "rotation": dict(rotation)},
        "hover_pose": final,
        "press_dir": {"x": press.a[0], "y": press.a[1], "z": press.a[2]},
        "crown_z": float(press.crown_z),
        "tube_radius_m": float(tube_radius_m),
        "pitch_deg": float(pitch),
        "face_in_hand": {"x": float(face[0]), "y": float(face[1]), "z": float(face[2])},
    }
