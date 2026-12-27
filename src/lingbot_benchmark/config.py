from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import yaml

from .protocol import DELAYS, MODES, numeric, require, uint


@dataclass(frozen=True)
class EvalConfig:
    suite: str = "libero_spatial"
    task_order_index: int = 0
    task_ids: Tuple[int, ...] = (0,)
    init_states: Tuple[int, ...] = (0, 1)
    minimum_states: int = 2
    seed: int = 7
    control_hz: float = 20
    warmup_steps: int = 10
    max_steps: int = 10
    replan_steps: int = 5
    modes: Tuple[str, ...] = ("sync_chunk",)
    delays_ms: Tuple[int, ...] = (0,)
    smoke: bool = True

    def __post_init__(self):
        require(self.suite == "libero_spatial", "Unsupported suite")
        require(
            all(
                uint(x)
                for x in (
                    self.task_order_index,
                    self.seed,
                    self.warmup_steps,
                    self.max_steps,
                    self.replan_steps,
                    self.minimum_states,
                )
            ),
            "Invalid evaluation indices",
        )
        require(
            0 < self.replan_steps <= self.max_steps
            and numeric(self.control_hz)
            and self.control_hz > 0,
            "Invalid evaluation timing",
        )
        require(0 < self.minimum_states <= len(self.init_states), "Invalid minimum initial states")
        require(
            bool(self.task_ids) and all(uint(x) and x < 10 for x in self.task_ids),
            "Invalid task IDs",
        )
        require(all(uint(x) and x < 50 for x in self.init_states), "Invalid initial state indices")
        require(bool(self.modes) and all(x in MODES for x in self.modes), "Invalid modes")
        require(
            bool(self.delays_ms) and all(uint(x) and x in DELAYS for x in self.delays_ms),
            "Invalid delays",
        )
        require(
            all(
                len(set(xs)) == len(xs)
                for xs in (self.task_ids, self.init_states, self.modes, self.delays_ms)
            ),
            "Duplicate evaluation entries",
        )
        require(type(self.smoke) is bool, "Invalid smoke flag")

    @classmethod
    def load(cls, path):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        require(
            isinstance(data, dict) and set(data) == set(cls.__dataclass_fields__),
            "Invalid benchmark config fields",
        )
        for name in ("task_ids", "init_states", "modes", "delays_ms"):
            require(isinstance(data[name], list), "Expected YAML list")
            data[name] = tuple(data[name])
        return cls(**data)
