# bench_yam — running learning_ws graphs on the shamakg YAM bench

RoboSimStudio's real-robot path (`tools/real_run.py`) plans every move on a
*kinematic twin* — the task's own `Env` — and its shipped rig file and `surface_prep`
task describe the athena3 bench. This directory makes the twin, the rig file and the
hardware configs describe **this** bench instead, from the calibration in
`~/bosch-crate/yam-bimanual-calib`.

| | athena3 (shipped) | this bench |
|---|---|---|
| arm model | older i2rt YAM | i2rt YAM **v1** (the model this rig's hand-eye and joint offsets were fitted on; FK differs by up to 8 mm) |
| hand | linear_4310, TCP on axis | **crank_4310**, grasp point 44.6 mm off axis, jaw gap non-linear in the driver's fraction |
| base spacing | 620 mm | **614.4 mm, 1.9° relative rotation** (`T_leftbase_rightbase`, whole transform; arms remounted and recalibrated 2026-11-01 — 400.8 mm before) |
| cameras | overhead D405 + right wrist D405 | **right wrist D405 only** (serial 218722271150); the ZED-M is not connected |
| CAN | can0 right / can1 left | right = adapter …3332, left = adapter …3234; can0 / can1 since 2026-12-01 (can1 / can0 on 2026-10-21) |
| right-arm joint offsets | none | `[0, 0.20, -0.17, -0.28, 1.46, 0]` deg, `q_model = q_encoder + delta` |

## What is here

- `tools/compose_bench_mjcf.py` → `assets/yam_crank_bench/` — the twin's bimanual MJCF,
  built from i2rt's own `combine_arm_and_gripper_xml(YAM, CRANK_4310)`. Its FK matches
  i2rt's to 1e-16 m.
- `tasks/bench_surface_prep/task.py` — task `bench_surface_prep/wipe`: `surface_prep/wipe_varied`
  with the `yam_crank_bench` embodiment, the `crank_4310_bench` hand and the calibrated
  wrist camera. Crank TCP = pad centre, 10 mm above the pad bottom, which is where the linear
  hand's TCP sits relative to its blade tips, so the graph's grip depths mean the same thing.
- `controllers/` — rr-session configs. Each arm is built by **i2rt's own `get_yam_robot`**
  (crank_4310, `ee_mass` and recorded gripper limits from yam-bimanual-calib), from the i2rt
  build grasp-anything-agent uses — vendored in `third_party/i2rt_120c3c8` and put first on
  rr-session's `PYTHONPATH` by the rig file. Gains and gravity compensation are i2rt's
  (`yam_v1.yml`); nothing is hand-tuned. The hardware agent's 1.5 rad/s per-joint clamp is a
  safety net only.
- `rig_shamakg.yaml` — the rig file (camera, arms, offsets, crank jaw law, homing).

RoboSimStudio changes this needed (generic, off unless a rig file uses them):
`robosimstudio_gap/real/crank.py` (crank jaw law), per-arm `joint_offsets_deg` applied at the
bridge's wire, `gripper.crank` in the rig file, ZED cameras via `zed_server.py` (with
Fast-FoundationStereo depth), and **timed streaming** (`motion.max_joint_speed` etc.):
`RealYamFacade.stream_timed`, ported from grasp-anything-agent's `stream_joint_path` — each
hop at the slower of 0.1 m/s hand / 0.6 rad/s joint, ≥ 0.8 s per move, one minimum-jerk
profile, from the last commanded setpoint. Without it a move took one waypoint per 60 Hz
tick (wipe pieces at 0.45 m/s, transits at 3.6 rad/s).

The crank TCP is i2rt's own `grasp_site` (pad tips). Grasps set their own depth: the sponge
`grip_depth_m` 0.018, the bar hold `pad_center_m` 0.0075.

## Graphs

- `graphs/20261021-perceive-only` — stow left, stand the right wrist camera over the work
  area, perceive bar/stripe/sponge, home. **The first thing to run live.**
- `graphs/20261021-left-arm-bar-hold` — the full task: the left arm holds the bar, the right
  arm wipes.

Both perceive through `scripts/perceive/look_from_above.py`; its `look_at` (twin world
coordinates, right base at (0.2525, −0.31)) is set in the workflow.

- `graphs/20261201-cutlery-sort` — forks into the black tray's compartment **right** of the
  divider (the ruler laid along it), spoons into the one **left** of it, right/left as the
  robot sees it (right = −y, the right arm's side). The right arm takes the forks (overhead
  survey → right wrist look → grasp planned from the wrist view), then the left arm takes
  the spoons (planned from the overhead; it has no wrist camera), one arm at a time, each
  looping until nothing of its class is left outside the tray (9 tries per arm), then an
  audit. Same twin/task as above; it needs a bigger step budget:

  ```bash
  .venv/bin/python tools/real_run.py $B --graph ../graphs/20261201-cutlery-sort --max-steps 60000
  ```

  The grasp sends the pad tips to the mat (`tip_clearance_m` 3 mm less `reach_bias_m`
  4 mm): mat height from the right wrist D405 round each fork, else the stated
  `surface_z_m` 0.7618 (22.3 mm over the right base, measured 2026-12-01). Both arms pick
  with the fingers leaned 25 deg outward about the jaw line (`approach_tilt_deg`), and the
  place keeps that attitude, only turning the wrist about vertical to lay the piece along
  the divider: straight down, neither arm's IK can hold the hand over its compartment
  (twin reach probe, 2026-12-01). The place lets go 15 mm above the higher of the tray rim
  and the divider top, as the overhead reads them.

## Run, in order

```bash
# once per boot (sudo)
sudo ip link set can0 down; sudo ip link set can0 type can bitrate 1000000; sudo ip link set can0 up
sudo ip link set can1 down; sudo ip link set can1 type can bitrate 1000000; sudo ip link set can1 up
# kernel names can swap between boots; the preflight checks adapter serials (see rig_shamakg.yaml)

cd ~/eric_ws/learning_ws/RoboSimStudio
export HF_HUB_OFFLINE=1 MUJOCO_GL=egl
B="--rig ../bench_yam/rig_shamakg.yaml --task-root ../bench_yam/tasks --task bench_surface_prep/wipe"

# 1. no hardware: rendered wrist camera, fake arms
.venv/bin/python tools/real_run.py $B --graph ../graphs/20261021-left-arm-bar-hold --no-hardware
# 2. preflight: CAN, both arms, camera, no motion
.venv/bin/python tools/real_run.py $B --graph ../graphs/20261021-perceive-only --check
# 3. FIRST MOTION: right arm only, to the look pose and home (e-stop in hand)
.venv/bin/python tools/real_run.py $B --graph ../graphs/20261021-perceive-only
# 4. the task
.venv/bin/python tools/real_run.py $B --graph ../graphs/20261021-left-arm-bar-hold
```

**Keep the arms powered across studio restarts.** A studio that launches rr-session
stops it on exit, and i2rt zeroes torque on close: the arms drop. Run rr-session on its
own and start the studio with `--no-launch-session`; when the studio goes away the
bridge agent holds the last command and reconnects when it is back.

```bash
cd ~/eric_ws/learning_ws/controllers
PYTHONPATH=$HOME/eric_ws/learning_ws/bench_yam/third_party/i2rt_120c3c8 PYTHONUTF8=1 PYTHONUNBUFFERED=1 \
  setsid nohup uv run --frozen rr-session $HOME/eric_ws/learning_ws/bench_yam/controllers/yam_bimanual_gap_client_crank.yaml \
  --no-tui > ../RoboSimStudio/outputs/real/rr_session_persistent.log 2>&1 < /dev/null &
cd ../RoboSimStudio
.venv/bin/python tools/real_studio.py $B --graph ../graphs/20261201-cutlery-sort --max-steps 60000 --no-launch-session
# stopping the arms for real (support them first): pkill -INT -f "rr-session .*yam_bimanual_gap_client_crank"
```

`--dry-run` is not useful on this bench: with only a wrist camera the real camera stays
where the arm is while the twin moves, so perception would read the wrong view.

## Still to verify on hardware

- ~~After the 2026-11-01 remount: mat height, and which adapter drives which arm.~~ Both
  re-checked 2026-12-01 (preflight `outputs/real/check_20261201` PASS): through the right
  arm's FK on can0 (…3332) and the hand-eye extrinsic, the wrist D405 puts the mat 0.8 deg
  off horizontal (16.7 deg through the left arm's joints, so the buses are not swapped) and
  22.3 mm above the right base, vs the twin's 20.5 mm -- no `base_offset` change. (The
  overhead ZED's estimate, 27-34 mm, is within its calibration's ~7 mm sigma.)

- The real full-open jaw gap (calipers) → `gripper.open_width_m`. 0.071 is i2rt's stated stroke.
- That the work surface is the bases' plane (the twin assumes so; the preflight's table
  check and the perceive run's `[plan] the sponge stands on z=...` line both report it).
- That `look_at` frames the bar and the sponge on the real bench.
