"""Press the sponge's face onto the bar and rub the stripe off, end to end.

**A sponge that does not move over the rail sweeps nothing off it.** The last
run put the sponge on the stripe correctly -- the press height and the measured
contact agreed to 0.3 mm -- and still cleaned 0.05 of it, because the sponge
stayed where it was while the hand slid on: 47 mm of hand travel to 7 mm of
sponge on the first piece, 60 to 69 on the third, and by the fourth the sponge
was 118 mm below the jaws on the floor. Coverage is not how far the *wrist*
goes; it is how far the sponge goes while it is loaded.

That slip was read as a fault of the *frame* -- jaws across the rail hold the
stroke by friction on the pad faces -- and the wrist was turned to close along
the bar instead, a pad in front of the sponge and a pad behind it. It was the
wrong half of the diagnosis. That run pressed 11 mm high as well, so nothing on
the rail was loaded the way it is now, and the run since then separated the two
frames outright: the one episode that cleaned the stripe (1.00) wiped *across*
the bar, its sponge inside 3 mm of the hand on all four traverses, while the
episode that held the along-the-bar frame to 3 deg moved 62 mm of hand to 22 mm
of sponge on its first traverse and finished with the sponge on the table. Along
the rail the pads reach only the sponge's end faces and stop at the bar's top,
while the drag that turns it lives at the bottom face. The transit stands them
across the rail now, straddling the bar, on the sponge's two large faces.

Two things follow from that here. **Nothing is re-gripped inside a traverse.**
Closing on a sponge that has already shifted is what threw it out three times
two runs ago -- "moved 84 mm WHILE the jaws were shutting" -- and a grip taken
under the rub is taken on a sponge that has moved. It is re-seated once per
pass instead, at the end of a traverse where nothing is loading it. And the
squeeze is the one the pick was measured to hold with (10 mm): half the
perceived width of interference is not a firmer grip, it is a foam block
launched out of the hand. Squeezing harder was tried last run -- 18 mm asked
for, 30% of the measured width as the cap, so ~12 mm delivered -- and it made
the loss worse rather than better: the batch's mean cleaned fraction fell from
0.28 to 0.09, the closes that threw the sponge out went from 3 to 5, and one
re-seat drove it 139 mm out of the jaws while the pads were still shutting.

**What loses the sponge is the length of the traverse, not the depth of the
grip.** The hand walked 110 mm along the rail on the first pass of episode 0
and the sponge came with it for 15 of them; the one episode on record that
cleaned its stripe outright traversed 45 mm and its sponge tracked the hand to
within 3 mm on every pass. The perceive stage insets the stroke ends by the
sponge's own half-length now, so the walk is the stripe *minus* the sponge
rather than the whole of it -- shorter, inside the arm's envelope, and covering
the same marker.

**The rotation is checked, and then taken as it is.** A sponge tipped over onto
its edge touches the bar with a corner, so the roll is re-checked after the
descent -- the contact-stopped drop is a servo and leaves it free -- and turned
back onto the transit's frame before the first stroke. But a frame the wrist will
not turn onto is not a frame to keep commanding: the last run arrived 119 deg off
it, could not turn back in place, and then measured every locked plan of every
piece of every traverse against it, each refusal falling through to a free wrist
that let the roll wander further. Four of the twelve episodes planned no traverse
at all. Face-down is what presses the sponge's face onto the rail, and every
planner here holds the approach axis by default; the roll around it is not worth
a refused plan. So when the turn does not take, the strokes are commanded in the
roll the hand is actually in -- checked against vertical, not against the frame
it failed to reach.

**The descent is bounded by the perceived press height, not by the contact
sensor.** Aiming it 35 mm *below* that height, to make the rail rather than the
target be what stopped it, is what cost the last run every episode: foam does
not stall a position servo, so the descent ran its whole commanded depth --
0.093 m of travel, 3 mm of it left over -- and drove the sponge 39 mm into the
bar. The sponge came out of the jaws there (the packet's own line: it "moved
63 mm and came to rest" during that descent, and the next three grips closed on
air 100 mm away from it), and the four traverses that followed rubbed an empty
hand over the rail for a cleaned fraction of 0.12.

So the probe descends `probe_below_m` under the perceived press height and no
further, and the stroke height stays inside `max_press_m` of that same height.
A contact found *high* is still ignored -- a servo stalls for reasons that are
not the bar -- but a contact never found can no longer bury the sponge: the
press height already carries the foam's interference, and the perceived one is
`bar_top_z` plus the distance the hand was measured to hold the sponge's bottom
face above the surface.

**Those two bands are narrow because the height they bracket is usually
measured.** While the sponge's underside was being taken from the cell's stated
`surface_z` -- 11 mm below the surface this sponge actually stands on -- the
press height was 11 mm too high and these bands were the only thing that ever
put the sponge on the rail at all: the one episode that cleaned anything did it
sitting on the `max_press_m` clamp, and the other eleven wiped the air over the
stripe. The perceive stage reads the surface beside the sponge now, so the
commanded press usually *is* the press, and a wide band here is no longer slack
the stage needs -- it is just room to drive the fingers into the bar.

**But that reading has a fallback, and the fallback is the old 11 mm error.**
The surface is read from a ring of pixels around the sponge's silhouette, and
when the ring resolves no depth the stage goes back to the stated `surface_z`.
A 4 mm clamp cannot reach down through an 11 mm error, so those episodes hover
the sponge over the stripe and rub air for four traverses: three of the last
twelve scored a reward of exactly 0.00 with every node reporting ok. The
descent is what can tell -- a drop that meets the rail stops short of what it
asked for, a drop that meets nothing arrives -- so when the hand arrives, it
goes down again in short contact-stopped bites until something stops it, and
the press is measured from that stall instead of from the belief. Short bites
rather than one deep descent because foam does not reliably stall a servo: the
93 mm blind drop two runs ago ran nearly its whole commanded depth and buried
the sponge 39 mm in the bar. Nothing changes on an episode whose first drop
already stalls, which is both of the episodes that clean.

The grip is re-issued on arrival, again after the descent, and once before each
traverse -- all three away from the load, never under it. A position servo has
no grip force of its own: what it presses with is the standing error the sponge
holds the jaws open by, and the turn in place, the transit and the press each
erode some of it, which is why one ``set_grip`` at the pick is not a grip that
survives six passes.

A traverse is still run in short pieces, for the refusal that shape was written
for: "no straight line from here holds every intermediate point" is a statement
about the length of the line, and it ended five of the twelve episodes three
runs ago at the first stroke. **And a piece that refuses is now asked for in
halves before it is believed** -- the arm's envelope runs out somewhere inside a
piece rather than at its near end, and stopping at the last waypoint that planned
hands back up to a whole 60 mm piece of a 155 mm stripe. This is where the stroke
finds the reach that the transit's one-shot probe could not: each piece is
replanned from where the hand has already got to, so the far end of the bar is
approached from halfway down it rather than from beside the sponge.

**A piece that lands short is now asked for again, not counted as crossed.** A
plan is accepted at up to `reach_tolerance_m` -- 20 mm -- of position error, and
the far end of the rail is where that slack gets spent: last run's episode 0
ended both of its outbound traverses at the identical point 13 mm short of the
end, and the patch of marker still on the bar at the end of the episode was the
one at that end (0.67 cleaned, one patch remaining; the episode whose hand
arrived cleaned 1.00). The pieces are aimed from the hand's own pose now rather
than off a fixed schedule of the original line, so a short landing simply
becomes the next piece's target -- asked for from 13 mm further down the rail,
which is the posture the reach was always going to come from. The walk ends when
the hand stops moving, which is the arm's envelope stated honestly.

A stage that still cannot move reports zero strokes rather than raising -- the
sponge has to go back either way.
"""

import math
from typing import Any, TypedDict

from gap import NodeContext

AXES = ("x", "y", "z")
# What a plan asked to hold the roll may still lose before it is worth less
# than trying the next planner in the cascade.
HELD_RAD = 0.35


class Output(TypedDict):
    strokes: int
    coverage: float
    stroke_z: float
    contact_z: float
    probed_m: float
    tilt_deg: float


def _quat(rotation: dict[str, float]) -> dict[str, float]:
    return {key: float(rotation.get(key, 0.0)) for key in ("w", "x", "y", "z")}


def _point(position: dict[str, float]) -> dict[str, float]:
    return {key: float(position[key]) for key in AXES}


def _pose(
    position: dict[str, float], rotation: dict[str, float], z: float | None = None
) -> dict[str, Any]:
    point = _point(position)
    if z is not None:
        point["z"] = float(z)
    return {"position": point, "rotation": _quat(rotation)}


def _rotate(q: dict[str, float], v: Any) -> list[float]:
    """``v`` turned by ``q`` (w, x, y, z)."""
    w, x, y, z = q["w"], q["x"], q["y"], q["z"]
    vx, vy, vz = (float(c) for c in v)
    tx, ty, tz = 2.0 * (y * vz - z * vy), 2.0 * (z * vx - x * vz), 2.0 * (x * vy - y * vx)
    return [vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx)]


def _drift_deg(one: dict[str, float], other: dict[str, float]) -> float:
    """The turn between two orientations, either way round the half-turn."""
    a, b = _quat(one), _quat(other)
    dot = abs(sum(a[key] * b[key] for key in ("w", "x", "y", "z")))
    return math.degrees(2.0 * math.acos(max(0.0, min(1.0, dot))))


def _tilt_deg(rotation: dict[str, float]) -> float:
    """How far the hand's approach axis has fallen away from straight down."""
    q = _quat(rotation)
    down = -(1.0 - 2.0 * (q["x"] ** 2 + q["y"] ** 2))
    return math.degrees(math.acos(max(-1.0, min(1.0, down))))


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


def _settle_roll(
    ctx: NodeContext, rotation: dict[str, float], arm_id: int, max_drift_deg: float, tolerance: float
) -> float:
    """Turn the wrist back onto the commanded frame where the hand already is.

    The reference is the frame the transit chose, not straight down: it picks
    between the two half-turns of the flat frame by reach, and both of them read
    as vertical.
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
            print(f"[wipe] the hand is {tilt:.0f} deg off the wipe frame and will not turn back in place")
            return tilt
    ctx.tool("robot.execute_trajectory", trajectory=turn["trajectory"], arm_id=arm_id)
    after = _drift_deg(ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]["rotation"], rotation)
    print(f"[wipe] turned the hand from {tilt:.0f} to {after:.0f} deg off the wipe frame")
    return after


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


def _held_frame(
    ctx: NodeContext,
    rotation: dict[str, float],
    tilt: float,
    arm_id: int,
    max_drift_deg: float,
    max_flat_deg: float = 30.0,
    press: "_Press | None" = None,
) -> tuple[dict[str, float], float]:
    """The frame to command from here: the asked-for one, or the one in hand.

    A rotation the wrist will not turn onto is not a rotation to keep asking for.
    Every locked plan in this stage is measured against it, and each refusal drops
    that piece to a free-wrist fallback which lets the roll wander further out --
    the last run stroked the whole stripe 119 deg off the frame it kept
    commanding, and four of twelve episodes planned no traverse at all. What puts
    the sponge's face on the rail is the approach axis, which every planner here
    holds by default; the roll around it is not worth a refused plan. So a frame
    that will not be held is swapped for the one the hand is in -- but only while
    that one is still face-down, since a sponge tipped onto its edge meets the bar
    with a corner.
    """
    if tilt <= float(max_drift_deg):
        return rotation, tilt
    here = _quat(ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]["rotation"])
    flat = press.off_approach_deg(here) if press is not None else _tilt_deg(here)
    if flat > float(max_flat_deg):
        print(f"[wipe] the hand is {tilt:.0f} deg off the wipe frame and {flat:.0f} deg off flat")
        return rotation, tilt
    print(
        f"[wipe] the wipe frame will not be held ({tilt:.0f} deg off); stroking in the roll the hand "
        f"is in, {flat:.0f} deg off flat"
    )
    return here, 0.0


def _grip(
    ctx: NodeContext,
    grip_width: float,
    squeeze_m: float,
    arm_id: int,
    ramp_steps: int = 20,
    settle_steps: int = 20,
) -> None:
    """Re-seat the jaws on the sponge at the width it was measured at.

    Ramped, never a step input: the part is foam and a step close throws a light
    one out of the pads.

    The interference is capped at half the measured width, whatever was asked
    for. A fixed depth is a fraction of the sponge only at the width this batch
    happened to perceive, and on a narrower one it commands the jaws shut --
    which is not a firmer grip but an open hand with the sponge on the floor.

    The depth itself is the pick's, not a deeper one. Raising it from 10 mm to
    ~12 mm last run cost the batch two thirds of its cleaned fraction and added
    two more closes that threw the sponge out while they were shutting: on foam
    a deeper ramp is a longer shove from whichever pad arrives first.
    """
    squeeze = min(float(squeeze_m), 0.5 * float(grip_width))
    ctx.tool(
        "robot.set_grip",
        object_width_m=float(grip_width),
        squeeze_m=float(squeeze),
        ramp_steps=int(ramp_steps),
        settle_steps=int(settle_steps),
        arm_id=arm_id,
    )


def _rub(
    ctx: NodeContext,
    target: dict[str, Any],
    rotation: dict[str, float],
    arm_id: int,
    tolerance: float,
    segment_m: float,
    spare_pieces: int = 4,
    min_step_m: float = 0.003,
) -> float:
    """One traverse, in pieces short enough that each one plans.

    Nothing is re-gripped inside a traverse. With the jaws along the bar the rub
    drives the sponge into the pad behind it rather than along both pad faces,
    so the standing error is no longer the only thing holding it -- and a close
    on a sponge that has shifted at all is the *cause* of the worst loss in the
    packet: "moved 84 mm WHILE the jaws were shutting … the close itself threw
    it out", three times over the last run. The grip is taken once per pass,
    away from the load, and left alone under it.

    **Each piece is aimed from where the hand actually is, and a piece that
    lands short is not the end of the traverse.** The pieces used to be a fixed
    schedule of fractions of the original line, and a piece counted as crossed
    the moment its plan was accepted -- but `_plan_hold` accepts any plan inside
    `reach_tolerance_m`, which is 20 mm, and the far end of the rail is exactly
    where that slack gets spent. Last run's episode 0 finished both of its
    outbound traverses at the identical point 13 mm short of the end it asked
    for, and the marker it left behind was the one patch at that end: 0.67
    cleaned with one patch remaining, against 1.00 for the episode whose hand
    arrived. A walk measured from the hand's own pose asks for those 13 mm again
    on the next piece instead of declaring the traverse over -- and asks for them
    from 13 mm further along the rail, which is the posture the envelope is
    actually wider from.

    What ends the walk is the hand not moving: no plan at any length, or a piece
    that advanced less than `min_step_m`. That is the honest end of the arm's
    reach, and it is also what bounds the retries -- the piece budget is the
    straight-line one plus `spare_pieces`.
    """
    start = _point(ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]["position"])
    end = _point(target["position"])
    total = _span(start, end)
    if total < 0.005:
        return 0.0
    here = dict(start)
    budget = max(1, int(math.ceil(total / max(float(segment_m), 0.01)))) + int(spare_pieces)
    fractions = (1.0, 0.5, 0.25)
    shortest = 0
    for attempt in range(budget):
        remaining = _span(here, end)
        if remaining <= 0.004:
            break
        point = _lerp(here, end, min(1.0, max(float(segment_m), 0.01) / remaining))
        # **A piece the arm will not cross whole, it will usually cross part
        # of.** The envelope runs out somewhere *inside* a piece, not at its near
        # end, and stopping the traverse at the last waypoint that planned hands
        # back up to a whole piece of rail -- 60 mm of marker on this bar, and
        # the stripe is only 155. So the refusal is answered by asking for less
        # of the same line before it is believed.
        # A length that refused once is not asked for again: near the end of
        # the reach every whole piece fell through all four planners (~5 s with
        # the arm standing still) before the half piece moved, once per piece.
        moved = False
        for index in range(shortest, len(fractions)):
            fraction = fractions[index]
            piece = _plan_hold(
                ctx,
                {"position": _lerp(here, point, fraction), "rotation": _quat(rotation)},
                arm_id,
                tolerance,
                prefer="line",
                waypoints=8 if fraction >= 1.0 else 6,
            )
            if piece is None:
                continue
            ctx.tool("robot.execute_trajectory", trajectory=piece["trajectory"], arm_id=arm_id)
            moved = True
            shortest = index
            break
        now = _point(ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]["position"])
        step_m = _span(here, now)
        here = now
        if not moved or step_m < float(min_step_m):
            print(
                f"[wipe] the traverse stopped {_span(here, end) * 1000.0:.0f} mm short of the end "
                f"it asked for, after {attempt + 1} piece(s) of {budget}"
            )
            break
    return max(0.0, min(1.0, 1.0 - _span(here, end) / total))


def run(
    ctx: NodeContext,
    wipe_a: dict[str, Any],
    wipe_b: dict[str, Any],
    wipe_rotation: dict[str, float],
    grip_width: float,
    arm_id: int = 0,
    passes: int = 6,
    approach_m: float = 0.06,
    squeeze_m: float = 0.010,
    contact_slack_m: float = 0.02,
    extra_press_m: float = 0.004,
    max_press_m: float = 0.004,
    probe_below_m: float = 0.004,
    deep_probe_m: float = 0.012,
    probe_step_m: float = 0.006,
    stall_margin_m: float = 0.002,
    retreat_m: float = 0.15,
    press_dir: dict[str, float] | None = None,
    crown_z: float = 0.0,
    tube_radius_m: float = 0.0125,
    segment_m: float = 0.06,
    reach_tolerance_m: float = 0.02,
    max_drift_deg: float = 12.0,
    face_in_hand: dict[str, float] | None = None,
) -> Output:
    rotation = _quat(wipe_rotation)
    press_z = float(wipe_a["position"]["z"])
    press = _Press(press_dir or {"x": 0.0, "y": 0.0, "z": -1.0}, crown_z, tube_radius_m, press_z)
    if face_in_hand:
        press.face = (float(face_in_hand["x"]), float(face_in_hand["y"]), float(face_in_hand["z"]))
    if press.tilted:
        print(f"[wipe] pressing along ({press.a[0]:+.2f}, {press.a[1]:+.2f}, {press.a[2]:+.2f}): "
              f"{math.degrees(math.acos(max(-1.0, min(1.0, -press.a[2])))):.0f} deg off vertical")
    # The carry has already had a turn in place and a quarter-metre of transit
    # to erode the jaws' standing error; take it back before anything presses.
    _grip(ctx, grip_width, squeeze_m, arm_id, ramp_steps=30, settle_steps=30)
    rotation, _ = _held_frame(
        ctx,
        rotation,
        _settle_roll(ctx, rotation, arm_id, max_drift_deg, reach_tolerance_m),
        arm_id,
        max_drift_deg,
        press=press,
    )

    # The envelope narrows as the hand climbs, so a staging pose that will not
    # plan six centimetres up is tried again lower rather than ending the stage.
    staged = False
    for extra in (float(approach_m), 0.04, 0.025):
        above = {"position": press.at(wipe_a["position"], press_z + extra), "rotation": _quat(rotation)}
        plan = _plan_hold(ctx, above, arm_id, 0.015, waypoints=8)
        if plan is not None:
            ctx.tool("robot.execute_trajectory", trajectory=plan["trajectory"], arm_id=arm_id)
            staged = True
            break
    if not staged:
        print("[wipe] no staging pose above the stripe planned; descending from the carry pose")

    # A few millimetres under the perceived press height, and then as far again
    # as it takes to actually meet the rail -- in `probe_step_m` bites, each one
    # contact-stopped, and never more than `deep_probe_m` of them.
    #
    # **A descent that arrives where it was sent has not touched anything.** The
    # perceived press height is `bar_top_z` plus the distance the hand was
    # measured to hold the sponge's bottom face above the surface it was
    # standing on, and that second term is only as good as the surface read
    # around the sponge's silhouette: when the ring resolves no depth the stage
    # falls back to the cell's stated `surface_z`, which is 10.8 mm below the
    # surface this sponge stands on, and every press after that is commanded
    # ~11 mm high. `max_press_m` is 4 mm, so the clamp cannot reach down through
    # that error: the sponge hovers over the stripe, four traverses rub air, and
    # the episode scores a cleaned fraction of exactly zero -- three of the last
    # twelve ended on a reward of 0.00 with every node reporting ok.
    #
    # The stall is what tells the two apart. A descent that meets the rail stops
    # short of what it asked for (3.4 and 4.9 mm on the two episodes that cleaned
    # anything last run); a descent that meets nothing lands on its commanded
    # depth. So the bite is repeated only while the hand keeps arriving, and the
    # press is then measured from the stall rather than from the belief.
    #
    # Bites rather than one deep descent, because foam does not reliably stall a
    # position servo: a 93 mm blind descent two runs ago ran its whole commanded
    # depth, drove the sponge 39 mm into the bar and popped it out of the jaws.
    # Each bite is short enough that a sponge already on the rail stalls inside
    # it, and the total is bounded at half the foam's thickness.
    probed = 0.0
    commanded_z = press_z - float(probe_below_m)
    while True:
        ctx.tool(
            "robot.move_cartesian_until_contact",
            pose={"position": press.at(wipe_a["position"], commanded_z), "rotation": _quat(rotation)},
            arm_id=arm_id,
            max_steps=400,
        )
        touched = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
        contact_z = press.height(touched["position"], wipe_a["position"])
        if contact_z > commanded_z + float(stall_margin_m):
            break
        if probed >= float(deep_probe_m) - 1.0e-6:
            print(
                f"[wipe] nothing stopped the hand {1000.0 * (probed + float(probe_below_m)):.0f} mm "
                f"under the perceived press height; stroking at the depth it reached"
            )
            break
        bite = min(float(probe_step_m), float(deep_probe_m) - probed)
        probed += bite
        commanded_z -= bite
        print(
            f"[wipe] the descent arrived at z={contact_z:.3f} without meeting the rail; "
            f"{1000.0 * bite:.0f} mm further down"
        )
    # The stroke runs at whichever is *deeper*: the height the sponge's bottom
    # face was perceived to need, or a press below wherever the descent stopped
    # -- and never more than `max_press_m` under the perceived one, plus however
    # far the probe had to go looking for a rail that was not where the
    # perceived height said it would be. A high stall still cannot lift the
    # sponge off the stripe, and with nothing probed the clamp is the one that
    # has been carrying the two episodes that clean.
    stroke_z = min(press_z, contact_z - float(extra_press_m))
    stroke_z = max(stroke_z, press_z - float(max_press_m) - probed)
    if contact_z > press_z + float(contact_slack_m):
        print(
            f"[wipe] the press stalled {1000.0 * (contact_z - press_z):.0f} mm above the perceived "
            "height; stroking at the perceived one, not the stall"
        )
    # The contact-stopped drop is a servo and leaves the roll free, so the frame
    # is re-checked here -- and again taken as it is if it will not come back.
    rotation, tilt = _held_frame(
        ctx,
        rotation,
        _settle_roll(ctx, rotation, arm_id, max_drift_deg, reach_tolerance_m),
        arm_id,
        max_drift_deg,
        press=press,
    )
    # The descent pushed the sponge into the rail and the turn worked the wrist
    # around it; both come out of the same standing error the rub needs.
    _grip(ctx, grip_width, squeeze_m, arm_id, ramp_steps=24, settle_steps=24)
    print(
        f"[wipe] press height {press_z:.3f}, contact {contact_z:.3f} (probed {1000.0 * probed:.0f} mm "
        f"under it), stroking at {stroke_z:.3f}, hand {tilt:.0f} deg off the wipe frame"
    )

    ends = [
        {"position": press.at(wipe_a["position"], stroke_z), "rotation": _quat(rotation)},
        {"position": press.at(wipe_b["position"], stroke_z), "rotation": _quat(rotation)},
    ]
    index = 0
    done = 0
    covered = 0.0
    for _ in range(int(passes)):
        _grip(ctx, grip_width, squeeze_m, arm_id)
        fraction = _rub(ctx, ends[1 - index], rotation, arm_id, reach_tolerance_m, segment_m)
        # A traverse that barely twitched is the arm's envelope, not a plan to
        # retry: the pass after it would ask for the same line from the same
        # posture and spend the same plans on the same refusal.
        if fraction <= 0.02:
            print(f"[wipe] stroke {done + 1} would not plan at all; stopping at {done}")
            break
        covered += fraction
        index = 1 - index
        done += 1

    here = ctx.tool("robot.get_ee_pose", arm_id=arm_id)["pose"]
    # Off the bar along the press direction (straight up for a vertical wipe).
    up = {
        "position": {key: float(here["position"][key]) + float(retreat_m) * press.u[i] for i, key in enumerate(AXES)},
        "rotation": _quat(here["rotation"]),
    }
    lift = _plan_hold(ctx, up, arm_id, 0.02, prefer="line", waypoints=8)
    if lift is not None:
        ctx.tool("robot.execute_trajectory", trajectory=lift["trajectory"], arm_id=arm_id)
    else:
        print("[wipe] no clean lift off the bar; the return climbs instead")
    print(f"[wipe] {done} stroke(s) over the stripe, {covered:.2f} traverses of coverage")
    return {
        "strokes": int(done),
        "coverage": float(covered),
        "stroke_z": float(stroke_z),
        "contact_z": float(contact_z),
        "probed_m": float(probed),
        "tilt_deg": float(tilt),
    }
