#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Open the real-rig studio: the twin in 3D, the real cameras, and a run panel.

    uv run python tools/real_studio.py --rig configs/real/<rig>.yaml \\
        --task-root <tasks> --task <suite/variant> --graph <workflow dir | gsl run dir>

Then open the URL it prints. **Preview** runs the graph on the real cameras
with every joint target going to the twin, which plays in the page while the
arms hold; **Execute in real** runs it armed; **Replay last preview in real**
re-issues the recorded preview on the arms. The two real actions need the
e-stop checkbox. See ``docs/real_yam.md``.

``--no-hardware`` fakes the arms and renders the cameras from the twin, for
trying the page with nothing attached.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rig", required=True, help="the rig file, see configs/real/")
    parser.add_argument("--task", required=True, help="<suite>/<variant>, the task whose rig the graph was trained on")
    parser.add_argument("--task-root", action="append", default=[], metavar="DIR", help="extra task roots; repeatable")
    parser.add_argument("--graph", required=True, help="workflow dir, gsl iteration dir, or gsl run dir")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--episode", type=int, default=0, help="which episode draw the twin's scene takes")
    parser.add_argument("--perception", default="vision")
    parser.add_argument("--ik", default="auto")
    parser.add_argument("--motion", default="osc")
    parser.add_argument("--settle-steps", type=int, default=60)
    parser.add_argument("--bus-timeout", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--speed", type=float, default=1.0, help="tick-rate scale: 0.5 moves at half speed")
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default="outputs/real")
    parser.add_argument("--name", default="", help="run directory name; default is a timestamp")
    parser.add_argument("--no-hardware", action="store_true", help="fake arms and rendered cameras")
    parser.add_argument("--no-launch-session", action="store_true", help="rr-session is already running")
    parser.add_argument("--show-scene", action="store_true", help="draw the twin's own objects too")
    return parser


def main() -> int:
    args = create_parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    from robosimstudio_gap.real import RealCell, load_rig_config, make_twin, resolve_graph  # noqa: PLC0415
    from robosimstudio_gap.real.studio import RealStudio  # noqa: PLC0415

    rig = load_rig_config(args.rig)
    graph = resolve_graph(args.graph)
    out = Path(args.out) / (args.name or f"studio-{time.strftime('%Y%m%d_%H%M%S')}")
    env = make_twin(
        args.task,
        task_roots=tuple(args.task_root),
        render=args.no_hardware,
        device=args.device,
        max_steps=args.max_steps,
        episode=args.episode,
    )
    cell = RealCell(
        rig,
        env,
        hardware=not args.no_hardware,
        launch_session=not args.no_launch_session,
        out=out,
        speed=args.speed,
        max_steps=args.max_steps,
        tolerate_cameras=True,
    )
    studio = None
    def _terminate(*_: object) -> None:
        # SIGTERM (a supervisor, pkill) takes the same orderly path as Ctrl-C.
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _terminate)
    try:
        cell.start()
        studio = RealStudio(
            cell,
            graph,
            out=out,
            port=args.port,
            policy_options={
                "perception": args.perception,
                "ik_backend": args.ik,
                "motion": args.motion,
                "settle_steps": args.settle_steps,
                "bus_timeout": args.bus_timeout,
            },
            hide_scene=None if not args.show_scene else False,
        )
        studio.serve()
    finally:
        # No second interrupt gets to cut this short: uv forwards the Ctrl-C it
        # receives to us on top of our own, and a teardown that stops halfway
        # leaves rr-session running with nobody to stop it.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # The session first: it holds the arms and must be stopped by us, not
        # orphaned if the viewer's teardown misbehaves (it has aborted the
        # process from a C++ destructor before).
        cell.close()
        if studio is not None:
            studio.close()
        try:
            env.close()
        except Exception:  # noqa: BLE001 -- nothing left to protect
            pass
        print(f"[studio] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
