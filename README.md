# gap-rss-yam-dev

Graph-as-Policy (GaP) graphs running on a real bimanual **YAM** bench through
**RoboSimStudio** (RSS): the rig setup, the real-robot layer, and the graphs.

The headline graph is `graphs/20261201-cutlery-sort`: the right arm puts the forks into the
black tray's compartment right of the divider (a wooden ruler laid along the tray), the left
arm puts the spoons into the compartment left of it ("right" = the robot's right, −y). First
full sort on the bench 2026-12-01 (1 fork + 1 spoon, 142 s, audit clean).

## What is here

| path | what |
|---|---|
| `bench_yam/` | this bench: rig file (`rig_shamakg.yaml`: cameras, arms, joint offsets, crank jaw law, homing), rr-session configs for the crank-gripper YAMs, the twin task, the bench MJCF. Its `README.md` has the calibration notes and the run order. |
| `graphs/` | `20261201-cutlery-sort` (forks/spoons), `20261021-perceive-only` (preflight), `20261021-left-arm-bar-hold` (sponge pick, whose grasp scripts the cutlery graph reuses). |
| `RoboSimStudio/overlay/` | the real-rig layer for RoboSimStudio (`robosimstudio_gap/real/`: bridge, cameras, studio page, runner...; `tools/real_run.py`, `tools/real_studio.py`). Copy over a RoboSimStudio checkout. |
| `controllers/overlay/` | the rr-session agent that talks to the studio (`yam_gap_client_agent.py`), CAN setup scripts. Copy over a controllers checkout. |
| `patches/` | changes to files those repos already track, against the commits below. |

## Setup

One workspace directory holding all checkouts side by side (the configs use relative paths
between them):

```bash
mkdir learning_ws && cd learning_ws
git clone https://github.com/KeplerC/gap-rss-yam-dev.git
git clone https://github.com/graph-robots/graph-as-policy.git   && git -C graph-as-policy   checkout c8b5515df80d3029ca5dc7f7f1ec1c327b70bbea
git clone https://github.com/KeplerC/RoboSimStudio.git          && git -C RoboSimStudio     checkout 77a183e6664a4ed06ba85ea24f905ff46f8442fa
git clone https://github.com/graph-robots/controllers.git       && git -C controllers       checkout b91fa9db001f68483025ba2f78d7d8853348d07f
git clone https://github.com/graph-robots/open-robot-skills.git && git -C open-robot-skills checkout 752dfbd96968d4d08379f8111765efbf6457800b

# overlays + patches
cp -r gap-rss-yam-dev/RoboSimStudio/overlay/. RoboSimStudio/ && git -C RoboSimStudio apply ../gap-rss-yam-dev/patches/RoboSimStudio.patch
cp -r gap-rss-yam-dev/controllers/overlay/.   controllers/   && git -C controllers   apply ../gap-rss-yam-dev/patches/controllers.patch
git -C open-robot-skills apply ../gap-rss-yam-dev/patches/open-robot-skills.patch
git -C controllers submodule update --init && git -C controllers/dependencies/i2rt checkout 4c43932cdb8e74dcb576419a81a76b47b90f2705
cp -r gap-rss-yam-dev/bench_yam gap-rss-yam-dev/graphs .

# the configs name this bench's absolute paths; point them at yours
grep -rl -e /home/shamakg/eric_ws/learning_ws -e '~/eric_ws/learning_ws' bench_yam | \
  xargs sed -i -e "s|/home/shamakg/eric_ws/learning_ws|$PWD|g" -e "s|~/eric_ws/learning_ws|$PWD|g"
```

Third-party pieces (not in this repo):

- **i2rt for rr-session** (`bench_yam/third_party/i2rt_120c3c8`, put first on rr-session's
  `PYTHONPATH` by the rig file): `pip install --no-deps --target bench_yam/third_party/i2rt_120c3c8 "git+https://github.com/i2rt-robotics/i2rt@120c3c81400171174604e503943f8d1ebc891058" crcmod-plus==2.3.6` (i2rt 1.1.2, the build grasp-anything-agent installs)
- **Fast-FoundationStereo** (overhead depth): `git clone https://github.com/NVlabs/Fast-FoundationStereo bench_yam/third_party/Fast-FoundationStereo`
  at `476f4249561f7c79ca707326954f9255643412a6`, with the research checkpoint `23-36-37`
  (see its README for the download) under `weights/weights/23-36-37/`.
- **Camera venv** `bench_yam/.venv_ffs` (Python 3.10): `bench_yam/requirements-ffs.txt`, plus
  `pyzed` 4.2 from the ZED SDK 4.2 installer.
- Python envs: `uv sync` in RoboSimStudio, controllers, and each open-robot-skills tool bundle
  the graphs use (`tools/sam3`, `tools/geometry`).

The YAM meshes under `bench_yam/assets` come from i2rt (MIT, © I2RT Robotics).

## Run

Once per boot: CAN up (`sudo ip link set canN type can bitrate 1000000; sudo ip link set canN up`
for both adapters; kernel names can swap, the rig file checks adapter serials).

Keep the arm controller running on its own, so restarting the studio never drops the arms
(i2rt zeroes torque when rr-session exits):

```bash
cd controllers
PYTHONPATH=$PWD/../bench_yam/third_party/i2rt_120c3c8 PYTHONUTF8=1 PYTHONUNBUFFERED=1 \
  setsid nohup uv run --frozen rr-session ../bench_yam/controllers/yam_bimanual_gap_client_crank.yaml \
  --no-tui > ../rr_session.log 2>&1 < /dev/null &

cd ../RoboSimStudio
B="--rig ../bench_yam/rig_shamakg.yaml --task-root ../bench_yam/tasks --task bench_surface_prep/wipe"
.venv/bin/python tools/real_studio.py $B --graph ../graphs/20261201-cutlery-sort --max-steps 60000 --no-launch-session
# open http://localhost:8081: Execute in real (e-stop in hand); "Save video of each run" saves each camera to the run dir
# power the arms down (support them first): pkill -INT -f "rr-session .*yam_bimanual_gap_client_crank"
```

`bench_yam/README.md` has the full run order (no-hardware twin, preflight, first motion).

## Bench notes (2026-12-01)

- The real arm settles 7-8 mm short of a far grasp; `approach_grasp` re-aims by the measured
  shortfall (capped 12 mm past the target).
- The wrist D405 reads the mat 9-11 mm high from the cutlery look pose; the grasp stands on
  the measured 0.7618 instead.
- The crank jaws read ~0 on a held fork (force limiter + pad give), so the cutlery graph lets
  the vision check, not the jaw reading, decide whether a piece is held.
- Both cameras dropped off USB once in a session (same xHCI controller). The wrist stream now
  reopens itself; a frozen overhead needs a studio restart (and, if the ZED then reports
  CAMERA NOT DETECTED, a USB reset of the ZED).
