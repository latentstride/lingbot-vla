from __future__ import annotations

import math
import struct

import pytest

from lingbot_benchmark.observations import libero_action, make_state8, rotate_rgb_180
from lingbot_benchmark.protocol import Array


def test_both_camera_rotations_preserve_rgb():
    for shift in (0, 20):
        camera = Array("u8", (2, 2, 3), bytes(range(shift, shift + 12)))
        data = list(rotate_rgb_180(camera).data)
        assert data == [shift + value for value in (9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2)]


def test_state_coordinates_and_gripper_sign():
    state = make_state8((0.1, 0.2, 0.3), (0, 0, math.sqrt(0.5), math.sqrt(0.5)), (0.04, -0.04))
    assert struct.unpack("<8f", state.data) == pytest.approx(
        (0.1, 0.2, 0.3, 0, 0, math.pi / 2, 0.04, -0.04)
    )
    for sign in (-1, 0, 1):
        assert libero_action((2, -2, 0, 0, 0, 0, sign * 0.2), binarize_gripper=True) == (
            1,
            -1,
            0,
            0,
            0,
            0,
            sign,
        )
    with pytest.raises(ValueError, match="Zero quaternion"):
        make_state8((0, 0, 0), (0, 0, 0, 0), (0, 0))
