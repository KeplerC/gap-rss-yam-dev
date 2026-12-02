"""``${VAR}`` and ``${VAR:-default}`` in config values, filled from the environment.

A robot config names the CAN interface an arm is on; which interface that is
depends on the machine, not the robot. Rather than a config file per bench,
a value may defer to the environment::

    channel: "${YAM_RIGHT_CAN:-can_follow_r}"

which reads ``YAM_RIGHT_CAN`` if it is set and ``can_follow_r`` otherwise, so
the stock file keeps working unchanged where the udev rule names the
interfaces, and a launcher can point it elsewhere without editing it.
A value that is *entirely* one reference is parsed as YAML after
substitution, so a list, a number, a boolean or ``null`` can come from the
environment too::

    gripper_limits: "${YAM_GRIPPER_LIMITS:-[0.0, -2.4]}"     # -> [0.0, -2.4], or null, or ...
    enable_gripper_calibration: "${YAM_GRIPPER_CALIBRATE:-false}"

A reference embedded in a longer string stays a string. Numbers and lists in
the file itself are left alone. An unset variable with no default is an
error naming the variable, not a silent empty string.
"""

from __future__ import annotations

import os
import re
from typing import Any, Mapping

_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_WHOLE = re.compile(r"^\s*" + _PATTERN.pattern + r"\s*$")


def interpolate_env(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Return *value* with every ``${VAR}`` / ``${VAR:-default}`` expanded, recursively."""
    env = os.environ if env is None else env
    if isinstance(value, str):
        expanded = _expand(value, env)
        if _WHOLE.match(value):
            import yaml

            return yaml.safe_load(expanded) if expanded.strip() else expanded
        return expanded
    if isinstance(value, dict):
        return {key: interpolate_env(item, env) for key, item in value.items()}
    if isinstance(value, list):
        return [interpolate_env(item, env) for item in value]
    return value


def _expand(text: str, env: Mapping[str, str]) -> str:
    def replace(match: re.Match) -> str:
        name, default = match.group(1), match.group(2)
        if name in env:
            return env[name]
        if default is not None:
            return default
        raise KeyError(f"config refers to ${{{name}}} but it is not set in the environment")

    return _PATTERN.sub(replace, text)
