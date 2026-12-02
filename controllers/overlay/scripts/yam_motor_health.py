#!/usr/bin/env python
"""Read a YAM arm's motors without commanding them: positions, currents, temperatures, error flags.

    uv run python scripts/yam_motor_health.py can0
    uv run python scripts/yam_motor_health.py can0 can1 --seconds 3

Enables the chain the way the driver always does -- zero stiffness, a
gravity-comp-sized feed-forward of a few millinewton-metres -- and prints what
every motor reports. Nothing is commanded, so this is the thing to run before
a session when an arm behaves oddly: a motor that already carries an error
flag, a gripper whose raw position lies outside the limits a robot config
states, or a motor that is genuinely hot all show up here without moving
anything.
"""

from __future__ import annotations

import argparse
import logging
import time

import numpy as np

YAM_MOTORS = [(1, "DM4340"), (2, "DM4340"), (3, "DM4340"), (4, "DM4310"), (5, "DM4310"), (6, "DM4310"), (7, "DM4310")]


def read(channel: str, seconds: float, motors: list[tuple[int, str]]) -> None:
    from i2rt.motor_drivers.dm_driver import DMChainCanInterface, ReceiveMode
    from i2rt.motor_drivers.utils import MotorErrorCode

    chain = DMChainCanInterface(
        motors,
        np.zeros(len(motors)),
        np.ones(len(motors)),
        channel=channel,
        motor_chain_name=f"health_{channel}",
        receive_mode=ReceiveMode.p16,
        start_thread=False,
    )
    try:
        chain.start_thread()
        chain.set_commands(np.zeros(len(motors)))
        deadline = time.time() + seconds
        states = []
        while time.time() < deadline:
            chain.set_commands(np.zeros(len(motors)))
            states = chain.read_states()
            time.sleep(0.1)
        names = MotorErrorCode.motor_error_code_dict
        print(f"\n{channel}: {len(states)} motors")
        print(f"  {'id':>2} {'type':<7} {'pos rad':>9} {'pos deg':>8} {'vel':>7} {'eff':>7} {'T_mos':>6} {'T_rot':>6}  error")
        for (motor_id, motor_type), state in zip(motors, states, strict=False):
            code = int(state.error_code, 16) if isinstance(state.error_code, str) else int(state.error_code)
            flag = names.get(code, hex(code))
            mark = "" if code == MotorErrorCode.normal else "   <--"
            print(
                f"  {motor_id:>2} {motor_type:<7} {state.pos:>9.3f} {np.degrees(state.pos):>8.1f} {state.vel:>7.3f} "
                f"{state.eff:>7.3f} {state.temp_mos:>6.1f} {state.temp_rotor:>6.1f}  {flag}{mark}"
            )
    finally:
        chain.running = False  # let the reader thread finish its cycle before the bus goes away
        time.sleep(0.3)
        chain.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("channels", nargs="+", help="CAN interfaces, e.g. can0 can1")
    parser.add_argument("--seconds", type=float, default=2.0, help="how long to poll each chain")
    parser.add_argument("--no-gripper", action="store_true", help="six-motor chain without a gripper motor")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    motors = YAM_MOTORS[:-1] if args.no_gripper else YAM_MOTORS
    for channel in args.channels:
        read(channel, args.seconds, motors)


if __name__ == "__main__":
    main()
