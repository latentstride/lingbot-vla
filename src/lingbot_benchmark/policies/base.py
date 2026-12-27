from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from ..protocol import Request, Response, require, uint


@dataclass(frozen=True)
class Capabilities:
    model_id: str
    ckpt_rev: str
    dtype: str
    chunk_len: int
    rtc_dim: Optional[int] = None
    rtc_space_id: Optional[str] = None

    def __post_init__(self):
        require(
            all(isinstance(x, str) and x for x in (self.model_id, self.ckpt_rev, self.dtype)),
            "Invalid model identity",
        )
        require(uint(self.chunk_len) and self.chunk_len > 0, "Invalid action horizon")
        require(
            (self.rtc_dim is None and self.rtc_space_id is None)
            or (
                uint(self.rtc_dim)
                and self.rtc_dim > 0
                and isinstance(self.rtc_space_id, str)
                and self.rtc_space_id
            ),
            "Invalid RTC capability",
        )

    def validate_request(self, request: Request):
        if request.mode == "rtc_guided":
            require(self.rtc_dim is not None, "Policy lacks RTC capability")
        if request.rtc:
            length, dim = request.rtc.prev_chunk.shape
            require(
                dim == self.rtc_dim
                and length <= self.chunk_len
                and request.rtc.action_space_id == self.rtc_space_id,
                "RTC prefix conflicts with model capabilities",
            )

    def validate_response(self, response: Response):
        require(
            (response.model_id, response.ckpt_rev, response.dtype, response.chunk_len)
            == (self.model_id, self.ckpt_rev, self.dtype, self.chunk_len),
            "Response conflicts with model capabilities",
        )
        if response.rtc_chunk:
            require(
                response.rtc_chunk.actions.shape[1] == self.rtc_dim
                and response.rtc_chunk.action_space_id == self.rtc_space_id,
                "RTC response conflicts with model capabilities",
            )


@dataclass(frozen=True)
class EpisodeContext:
    episode_id: str
    seed: int

    def __post_init__(self):
        require(
            isinstance(self.episode_id, str) and bool(self.episode_id) and uint(self.seed),
            "Invalid episode context",
        )


class PolicyAdapter(ABC):
    @abstractmethod
    def describe(self) -> Capabilities: ...

    @abstractmethod
    def reset(self, context: EpisodeContext) -> None: ...

    @abstractmethod
    def predict(self, request: Request) -> Response: ...

    def close(self) -> None:
        """Release resources owned by the adapter."""
