# Running a graph on the real YAM rig

A graph that gap-self-learning improved in simulation runs on the bench through
the same tool surface it was trained on. Nothing in the graph changes; what
changes is what stands behind `robot.*`, `motion.*` and the cameras.

## How it works: a kinematic twin

`tools/real_run.py` builds the task's own `Env` -- the Newton model, both arms,
the gripper geometry, the calibrated camera rig -- and never physics-steps it.
Every control period the real encoders are copied into the twin's `joint_q` and
forward kinematics refreshes its body poses, so every tool that reads the env
(IK and the Cartesian servo, `robot.describe_*`, `motion.plan_*`, the
eye-in-hand camera pose) describes the real arm. Two things are swapped, both
behind `robosimstudio_gap/facade.py`'s `GapEnvFacade` seam:

* **stepping** becomes joint targets sent to the arms and one control period of
  wall clock (`robosimstudio_gap/real/facade.py`);
* **pixels** come from the RealSense cameras, stamped with the twin's calibrated
  camera poses (`robosimstudio_gap/real/cameras.py`).

Two processes, because the CAN buses belong in a realtime process of their own:

```
controllers (rr-session, py3.11)                     RoboSimStudio (tools/real_run.py)
  RobotNode yam_right ─┐                              Env(task)            kinematic twin
  RobotNode yam_left  ─┤ ZMQ                          RealSenseRig         overhead + wrist
  AgentNode gap_bridge ┘ ── msgpack/TCP :9000 ──►     YamBridge            targets out, joints in
    YamGapClientAgent: hold until commanded,           RealYamFacade        the env surface
    hold on silence, joint speed ceiling               PolicyGraphReal      gap.execute on a thread
```

The wire is the one `gap.envs.franka_real_env` already speaks
(`gap/envs/msgpack_bridge.py`); the hardware side is
`controllers/robots_realtime/agents/client/yam_gap_client_agent.py` and every
safety rule lives there: the arms hold at their measured pose until the first
valid reply, hold on an empty, stale or lost reply, and never exceed the
configured joint speed, whatever the graph asks for.

## The rig file

Everything specific to one bench lives in one YAML under `configs/real/`
(`yam_bimanual_d405.yaml` is the shipped example): where the controllers
checkout is and which session to run, the environment to export to it, which
task arm is on which wire key and CAN interface, which camera serial plays
which task-rig camera, the tick rate, and homing. `robosimstudio_gap/real/config.py`
documents every field. Nothing in the code names a serial number.

The stock robot configs (`controllers/robot_configs/yam/{right,left}.yaml`) read
a few values from the environment, with their stock values as defaults
(`robots_realtime/utils/config_interpolation.py`): the CAN interface from
`YAM_RIGHT_CAN` / `YAM_LEFT_CAN` (default `can_follow_r` / `can_follow_l`), the
gripper limits from `YAM_GRIPPER_LIMITS` (default `[0.0, -2.4]`) and whether the
driver measures them itself at startup from `YAM_GRIPPER_CALIBRATE` (default
`false`). The rig file's `session_env` is exported to rr-session, so a bench
states these there rather than editing the stock files. Either install the
udev rule that names the adapters the stock way
(`controllers/scripts/install_yam_can_udev.sh --list`, then `--right <serial>
--left <serial>`) or state the kernel names in `session_env`.

A gripper whose open direction is the opposite of the stated limits stalls
against its stop on the first command and trips the motor's over-temperature
flag within a second, on both arms at once. `controllers/scripts/yam_motor_health.py can0 can1`
reads every motor's position, temperature and error flag at zero stiffness
without commanding anything; a gripper resting at a positive angle with
limits stated as `[0.0, -2.4]` is that case, and `YAM_GRIPPER_LIMITS=null` with
`YAM_GRIPPER_CALIBRATE=true` (a short jaw sweep at startup) is the fix.

## Bring-up, in order of consequence

```bash
cd RoboSimStudio
RIG=configs/real/yam_bimanual_d405.yaml
TASKS=../gap-self-learning/tasks
GRAPH=../graphs/20260913_143505-1aaa9257        # or a gsl run dir: its best-evaluated iterate is taken

# 0. CAN up (once per boot), in the controllers checkout
(cd ../controllers && scripts/setup_can_yam_followers.sh can0 can1)

# 1. No hardware: the twin renders its own cameras, the arms are faked.
#    Proves the graph runs through the real code path on this machine.
uv run python tools/real_run.py --rig $RIG --task-root $TASKS --task gsl_surface_prep/wipe_train --graph $GRAPH --no-hardware

# 2. Preflight: CAN links and adapter serials, both arms reporting, cameras
#    streaming, intrinsics against the task rig's, and a real depth frame
#    back-projected through the twin's camera pose onto the work surface.
#    Starts rr-session; the arms hold where they are. No motion.
uv run python tools/real_run.py --rig $RIG --task-root $TASKS --task gsl_surface_prep/wipe_train --graph $GRAPH --check

# 3. Dry run: real cameras, real arm state, every joint target to the twin only.
uv run python tools/real_run.py --rig $RIG --task-root $TASKS --task gsl_surface_prep/wipe_train --graph $GRAPH --dry-run

# 4. The arms move. Typed confirmation; keep the e-stop in hand. The arms are
#    eased to the embodiment's home posture first (every sim episode starts
#    there) and again on exit, over homing.seconds.
uv run python tools/real_run.py --rig $RIG --task-root $TASKS --task gsl_surface_prep/wipe_train --graph $GRAPH
```

A RealSense that a previous process left mid-stream opens cleanly and then
delivers nothing; the rig resets such a device once and retries before giving
up, and says so in the log.

Each run writes `outputs/real/<name>/`: `session.log` (rr-session), `trace/`
(the runtime's DAG trace and node data, as in sim), `check/` (preflight images
and `report.json`), `summary.json`.

## The studio page

The same cell as a browser page, for watching before doing:

```bash
uv run python tools/real_studio.py --rig $RIG --task-root $TASKS --task gsl_surface_prep/wipe_train --graph $GRAPH
# open http://localhost:8081
```

The 3D view is the twin -- the task's robot model posed from the real
encoders every tick -- with the real overhead depth back-projected through
the twin's calibrated camera pose as a point cloud in the same frame, and the
camera frustums where the twin puts them. A calibration that is off shows
immediately: the real arm's points sit beside the model instead of on it.
The camera panels show the live streams.

The run panel:

* **Preview (twin only)** runs the graph with the bridge disarmed. The graph
  perceives the real bench, plans, and moves the *twin*, which plays in the
  page; the arms hold. The command tape -- every tick's joint targets -- is
  recorded.
* **Arms may move** is the e-stop checkbox; nothing below is enabled without it.
* **Execute in real** runs the graph armed, live: the same perception, plans
  made against the real arm's state, the graph's own closed loops (the
  servo, `set_grip`, the wrist-camera verify) intact. The arms home first
  and on exit, per the rig file.
* **Replay last preview in real** re-issues the recorded tape on the arms,
  one frame per tick, after easing them to its first frame. What was
  watched is what is executed, open loop: a tape whose grasp closed on a
  twin that never resists closes the same way on the bench.
* **Show what the graph perceived** draws, as the graph runs, each SAM3
  mask on its camera panel (with the query and score), each mask's
  back-projected points as a coloured cloud in 3D with the oriented box that
  fits them (labelled with its size in millimetres), and a frame at every
  pose the graph commanded (`go_to_pose`, `plan_joint`, `plan_linear`, ...).
  A box that lands beside the real object, or one metres tall, is the
  perception the graph is about to act on. The twin's own sim objects,
  including its foam sponge, are hidden on hardware; the real sponge is in
  the point cloud.
* **Home arms** eases the arms to the rig's home posture (`homing.home_q`),
  which is also what the graph's `robot.go_home` drives to and where every
  run starts and ends.
* **Stop** halts whichever of these is running; the arms hold where they are.

One thread owns the twin and the arms (`robosimstudio_gap/real/runner.py`);
the buttons only queue jobs and set the stop event, so a click never races
a tick. `--no-hardware` opens the page over faked arms and the twin's own
renderer, to try it with nothing attached.

`--speed 0.5` halves the tick rate, so every planned move takes twice as long;
the graph's plans are dense joint trajectories fed one waypoint per tick, and
that is the only speed knob that does not change the path. The hardware-side
ceiling, `max_joint_speed` in the session config, is independent of it.

## What to look at in the preflight

* **CAN**: each interface up at 1 Mbit, and the adapter serial behind it the one
  the rig file names. A serial mismatch means the adapters enumerated in the
  other order; fix `session_env` or install the udev rule.
* **Arms**: joints in degrees, gripper open fraction, distance from the sim home
  posture, and where the twin puts the tool centre for those joints. If the
  twin's tool position disagrees with a tape measure, the joint zero
  convention differs between the driver and the model, and nothing else will
  be right.
* **Cameras**: resolution and intrinsics against the task rig's (a large
  difference means a different stream mode than the calibration was solved at),
  and the fraction of valid depth.
* **Calibration**: the middle of the overhead frame back-projected through the
  twin's pose lands on the work surface within a few centimetres. It uses the
  same pinhole and transform the geometry tools use, so if this is off, every
  grasp would be off by the same amount.

## The loop with gap-self-learning

Improvement stays in simulation: `gsl-run <config.yaml>` in the
gap-self-learning checkout drives `tools/bench_run.py --policy graph` and leaves
`outputs/<name>/<run>/iterations/kNNN/workflow/`. Point `--graph` at the run
directory and the best-evaluated iterate (`state.json`'s
`best_eval_iteration`, else the last) runs on the bench. The task, the tool
surface and the camera rig are the same on both sides by construction, which
is what makes the artifact portable.

## Depth that reads too far

A stereo depth camera used past its designed range reads a few percent too
far, uniformly. This rig's overhead D405 (built for 7-50 cm, looking at a
bench 0.45-0.7 m away) put the table 13 mm below its true height, 11 mm at
the near edge and 19 mm at the far: a range *scale* error, and it lowered
every sponge top and bar crown the graph perceived, so the hand came in low
everywhere. With `depth: {gain: auto}` on a world-fixed camera, the cell
fits the work surface plane in that camera's depth at startup (the twin
knows the surface height and the camera's pose) and applies the one gain
that puts it at the right height, within 0.93..1.07; the preflight prints
the fit. A plane that comes out tilted more than a couple of degrees is a
camera pose error, which a gain cannot fix and the preflight warns about.

Specular objects are a separate matter: on the chrome grab bar the crown's
measured height wandered by 36 mm along a straight tube, and no filter
recovers what the stereo matcher never saw. Matte tape along the bar fixes
that, and the task's black marker stripe needs a matte surface anyway.

## Why a real move ends when it does

The graph's moves end when the arm is "within tolerance": 0.01 rad for a
joint move or a trajectory's settle, 4 mm for the Cartesian servo. Those are
what a sim arm on stiff servos reaches in a few ticks. A real arm under
gravity settles a few millimetres or milliradians short of every goal and
stays there, so a wait that only ends inside the tolerance ends at its
timeout, and a graph that takes 90 s in sim takes minutes on the bench while
nothing moves. Measured before the fix: the grasp approach took 5 s in sim
and 27 to 69 s real.

So on the real facade a move also ends when it has *settled*: the error has
changed by less than an epsilon for a whole window
(`robosimstudio_gap/real/facade.py::settled`, and
`robosimstudio_gap/real/servo.py` for the Cartesian servo, which reports a
settled arm within `arrival_tolerance_m` as reached). The rig file's
`motion` block holds the window, the epsilons and the tolerance.

Settling short is only half of it: the arm then *stays* short. With the rig
file's `motion.correct_steady_state`, a joint move that settles outside the
tolerance pushes its command by the residual and settles again (at most
`max_corrections` times, never more than `bias_max_rad` per joint), so the
arm ends on the goal and the hold keeps it there. The other lever is the
servo gains: the stock robot configs' teleop gains leave the wrist joints
soft enough to sag a few degrees under gravity, a centimetre or two at the
tool; the rig file's `session_env` sets `YAM_ARM_KP` / `YAM_ARM_KD` stiffer.

The other half is speed. The bridge agent's `max_joint_speed` (in the
session config) is the hardware-side ceiling on how fast a target may move.
The surface_prep graph's plans, streamed one waypoint per tick at 60 Hz, ask
for 2 to 3 rad/s in transit and peak above 5; a ceiling of 1 rad/s made the
arm lag every trajectory and every settle wait for the lag. It is 3 rad/s
now; lower it for a first run on an unfamiliar rig, and use `--speed` to
slow everything uniformly instead.

## When an arm stops reporting

Every arm's state carries the stamp its robot node published it with
(`AgentNode` adds `_stamps` to the observation; the bridge agent puts each
arm's stamp on the wire). An arm whose stamp is older than `stale_after_s`
is stale: the bridge agent stops commanding it, the bridge stops answering
with measurements, a running graph is terminated with the reason, and the
page shows which arm and for how long. Measured once: a CAN adapter fell off
USB mid-run, its node died, the bus kept its last message, and without this
the run would have carried on against an arm that had not reported for a
minute. After re-seating the adapter, bring the interface up again
(`scripts/setup_can_yam_followers.sh <iface>`) and restart the session;
rr-session does not restart a dead node.

## Conventions that bite

* Quaternions cross the facade as **wxyz**; the gripper as an **open fraction**
  (1.0 = open) on both the wire and in the observation.
* The twin's world frame is the task's: the work surface at the height the task
  states, the arm bases where the calibration put them
  (`tasks/surface_prep/staging.py`). Camera poses are the calibrated ones the
  sim rig already carries; the real streams must be the modes those were
  solved at (the overhead at 1280x720).
* The real hand may not open as wide as the sim hand's 1.0. `gripper.open_width_m`
  in the rig file states the real gap at fraction 1.0 and `robot.set_grip`
  widths then come out right on both.
* `robot.go_home` moves the named arm to the rig's `homing.home_q` (the
  embodiment's home when null), and so do `homing.at_start`, `homing.on_exit`
  and the page's Home button: one posture, the one the arms rest in and may
  lose torque in. A graph makes its height judgements from the pose it
  starts in, so a home that differs from the sim's changes the run.
