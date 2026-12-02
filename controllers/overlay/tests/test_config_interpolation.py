import pytest

from robots_realtime.utils.config_interpolation import interpolate_env


def test_plain_values_pass_through():
    cfg = {"kp": [80, 10], "channel": "can0", "nested": {"x": 1.5}}
    assert interpolate_env(cfg, env={}) == cfg


def test_variables_and_defaults():
    cfg = {"motor_chain": {"channel": "${YAM_RIGHT_CAN:-can_follow_r}"}, "name": "yam_${SIDE}"}
    assert interpolate_env(cfg, env={"SIDE": "right"}) == {
        "motor_chain": {"channel": "can_follow_r"},
        "name": "yam_right",
    }
    assert interpolate_env(cfg, env={"SIDE": "left", "YAM_RIGHT_CAN": "can0"})["motor_chain"]["channel"] == "can0"


def test_unset_variable_without_default_is_an_error():
    with pytest.raises(KeyError, match="YAM_RIGHT_CAN"):
        interpolate_env("${YAM_RIGHT_CAN}", env={})


def test_a_whole_reference_is_parsed_as_yaml():
    cfg = {
        "gripper_limits": "${YAM_GRIPPER_LIMITS:-[0.0, -2.4]}",
        "enable_gripper_calibration": "${YAM_GRIPPER_CALIBRATE:-false}",
        "name": "arm-${SIDE:-right}",
    }
    assert interpolate_env(cfg, env={}) == {
        "gripper_limits": [0.0, -2.4],
        "enable_gripper_calibration": False,
        "name": "arm-right",
    }
    out = interpolate_env(cfg, env={"YAM_GRIPPER_LIMITS": "null", "YAM_GRIPPER_CALIBRATE": "true"})
    assert out["gripper_limits"] is None and out["enable_gripper_calibration"] is True
