from __future__ import annotations

import math

from .protocol import Array, numeric, require


def rotate_rgb_180(image):
    require(
        image.dtype == "u8" and len(image.shape) == 3 and image.shape[2] == 3, "Expected RGB array"
    )
    reversed_bytes = image.data[::-1]
    rgb = bytearray(len(reversed_bytes))
    for channel in range(3):
        rgb[channel::3] = reversed_bytes[2 - channel :: 3]
    return Array(image.dtype, image.shape, bytes(rgb))


def quat_to_rotvec(quaternion):
    require(
        len(quaternion) == 4 and all(numeric(value) for value in quaternion),
        "Expected finite xyzw quaternion",
    )
    norm = math.sqrt(sum(value * value for value in quaternion))
    require(norm > 0, "Zero quaternion")
    x, y, z, w = (value / norm for value in quaternion)
    sin_half = math.sqrt(x * x + y * y + z * z)
    if sin_half < 1e-12:
        return (0.0, 0.0, 0.0)
    scale = 2 * math.atan2(sin_half, w) / sin_half
    return (x * scale, y * scale, z * scale)


def make_state8(position, quaternion, gripper):
    require(len(position) == 3 and len(gripper) == 2, "Invalid proprioception dimensions")
    values = (*position, *quat_to_rotvec(quaternion), *gripper)
    return Array.floats((8,), values)


def libero_action(action, *, binarize_gripper=False):
    require(len(action) == 7 and all(numeric(value) for value in action), "Invalid OSC action")
    clipped = tuple(max(-1.0, min(1.0, value)) for value in action)
    if binarize_gripper:
        grip = float((action[6] > 0) - (action[6] < 0))
        return (*clipped[:6], grip)
    return clipped
