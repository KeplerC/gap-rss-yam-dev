# SPDX-License-Identifier: Apache-2.0
"""Running a graph on the real YAM rig, through the same tool surface it was trained on.

**The idea: a kinematic twin.** The task's own :class:`~robosimstudio_bench.envs.env.Env`
is built as usual -- the Newton model, the arms, the calibrated camera rig, the
gripper geometry -- and then never physics-stepped. Every control period its
``joint_q`` is overwritten from the real encoders and ``newton.eval_fk``
refreshes ``body_q``, so everything the graph's tools read off the env
(forward kinematics, DLS IK and the Cartesian servo, ``robot.describe_*``,
``motion.plan_*``, the eye-in-hand camera pose) describes the *real* arm.
Only two things are swapped: stepping, which becomes joint targets sent over a
bridge to the arms, and pixels, which come from the RealSense cameras instead
of a renderer.

Why this rather than a fresh real-robot env: the graphs gap-self-learning
produces call ``robot.set_grip``, ``robot.describe_workspace``,
``motion.plan_linear`` and friends -- RoboSimStudio's own layer over the pinned
gap runtime, and one that reads a live ``Env``. A connector that presented a
different surface would need a different graph.

Two processes:

* ``rr-session`` (the ``controllers`` checkout, its own venv) owns the CAN
  buses through ``robots_realtime``' ``SafeMotorChainRobot`` and connects
  *out* to this process with ``YamGapClientAgent``, which also enforces every
  hardware-side safety rule (hold until commanded, hold on a lost link, joint
  speed clamps).
* this process hosts :class:`~robosimstudio_gap.real.bridge.YamBridge` (the
  msgpack server gap's Franka path uses), the cameras, the twin and the graph.

Entry point: ``tools/real_run.py``.
"""

from .bridge import FakeBridge, YamBridge
from .cameras import RealSenseRig, StreamSpec, TwinRenderRig
from .config import RigConfig, load_rig_config
from .facade import RealYamFacade
from .policy import PolicyGraphReal
from .runner import RealCell, RunSummary, SessionProcess, make_twin, resolve_graph, run_graph

__all__ = [
    "FakeBridge",
    "PolicyGraphReal",
    "RealCell",
    "RealSenseRig",
    "RealYamFacade",
    "RigConfig",
    "RunSummary",
    "SessionProcess",
    "StreamSpec",
    "TwinRenderRig",
    "YamBridge",
    "load_rig_config",
    "make_twin",
    "resolve_graph",
    "run_graph",
]
