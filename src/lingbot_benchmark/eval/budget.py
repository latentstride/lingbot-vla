from __future__ import annotations

from ..protocol import numeric, require

PHASE_CAP_CU = (0, 3, 15, 35, 20, 0)
TOTAL_CU = 100


def estimate_cu(device_sessions, *, margin=0.25):
    """Each session pairs estimated seconds with its confirmed CU/hour."""
    require(numeric(margin) and margin >= 0, "Invalid budget margin")
    total = 0.0
    unknown_rate = False
    for seconds, rate in device_sessions:
        require(numeric(seconds) and seconds >= 0, "Invalid session duration")
        if rate is None:
            unknown_rate = unknown_rate or seconds > 0
        else:
            require(numeric(rate) and rate >= 0, "Invalid CU rate")
            total += seconds * rate / 3600
    return None if unknown_rate else total * (1 + margin)


def select_initial_states(config, *, phase, phase_used, total_used, per_episode_cu, fixed_cu=0):
    require(type(phase) is int and 0 <= phase < len(PHASE_CAP_CU), "Unknown phase")
    if per_episode_cu is None:
        raise ValueError("A confirmed CU estimate is required")
    require(
        all(numeric(x) and x >= 0 for x in (phase_used, total_used, per_episode_cu, fixed_cu)),
        "Invalid CU input",
    )
    remaining = min(PHASE_CAP_CU[phase] - phase_used, TOTAL_CU - total_used)
    per_state = len(config.task_ids) * len(config.modes) * len(config.delays_ms) * per_episode_cu
    allowed_counts = (len(config.init_states), config.minimum_states)
    for count in allowed_counts:
        if fixed_cu + per_state * count <= remaining:
            return config.init_states[:count]
    raise ValueError("Budget cannot cover the minimum matched set")
