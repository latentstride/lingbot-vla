from __future__ import annotations

import math

from ..protocol import numeric, require


def jerk_rms(positions, control_hz):
    """Return TCP translation jerk RMS in m/s³ and the stencil count."""
    require(numeric(control_hz) and control_hz > 0, "Invalid control rate")
    require(
        all(len(point) == 3 and all(numeric(x) for x in point) for point in positions),
        "Invalid TCP positions",
    )
    count = max(0, len(positions) - 3)
    if not count:
        return None, 0
    squared = (
        ((d - 3 * c + 3 * b - a) * control_hz**3) ** 2
        for index in range(count)
        for a, b, c, d in zip(*positions[index : index + 4])
    )
    return math.sqrt(math.fsum(squared) / count), count


def control_delta_rms(actions):
    """RMS L2 difference of consecutive six-axis OSC increments, including holds."""
    require(
        all(len(row) == 7 and all(numeric(value) for value in row) for row in actions),
        "Invalid OSC trajectory",
    )
    count = max(0, len(actions) - 1)
    if not count:
        return None
    squared = (
        (new - old) ** 2
        for previous, current in zip(actions, actions[1:])
        for old, new in zip(previous[:6], current[:6])
    )
    return math.sqrt(math.fsum(squared) / count)
