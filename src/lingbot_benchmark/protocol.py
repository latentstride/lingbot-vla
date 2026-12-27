from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Optional, Tuple

import msgpack

VERSION = 1
ACTION_SPACE = "libero_osc_delta7_v1"
DELAYS = (0, 100, 200, 300)
MODES = ("sync_chunk", "async_te", "rtc_guided")
MAX_MESSAGE = 2 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def uint(value):
    return type(value) is int and 0 <= value <= 2**63 - 1


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class Array:
    dtype: str
    shape: Tuple[int, ...]
    data: bytes

    def __post_init__(self):
        require(self.dtype in ("u8", "f32-le"), "Unsupported array dtype")
        require(0 < len(self.shape) <= 3, "Invalid array rank")
        require(all(uint(dim) and dim > 0 for dim in self.shape), "Invalid array shape")
        width = 4 if self.dtype == "f32-le" else 1
        require(type(self.data) is bytes, "Array data must be binary")
        require(len(self.data) == math.prod(self.shape) * width, "Invalid array byte length")
        if self.dtype == "f32-le":
            require(
                all(math.isfinite(x[0]) for x in struct.iter_unpack("<f", self.data)),
                "Non-finite float array",
            )

    @classmethod
    def floats(cls, shape, values):
        data = b"".join(struct.pack("<f", value) for value in values)
        return cls("f32-le", tuple(shape), data)

    def rows(self):
        require(len(self.shape) == 2 and self.dtype == "f32-le", "Expected float32 matrix")
        return tuple(struct.iter_unpack("<" + "f" * self.shape[1], self.data))

    @classmethod
    def matrix(cls, rows):
        rows = tuple(tuple(row) for row in rows)
        require(
            bool(rows) and all(len(row) == len(rows[0]) for row in rows),
            "Expected a nonempty rectangular matrix",
        )
        return cls.floats((len(rows), len(rows[0])), (value for row in rows for value in row))


@dataclass(frozen=True)
class RTCPrefix:
    prev_request_id: str
    prev_chunk_start_step: int
    prev_chunk: Array
    action_space_id: str
    prefix_horizon: int
    guidance_horizon: int

    def __post_init__(self):
        require(bool(self.prev_request_id and self.action_space_id), "Missing RTC identity")
        require(
            self.prev_chunk.dtype == "f32-le" and len(self.prev_chunk.shape) == 2,
            "Expected RTC float32 matrix",
        )
        require(
            all(
                uint(item)
                for item in (self.prev_chunk_start_step, self.prefix_horizon, self.guidance_horizon)
            ),
            "Invalid RTC index",
        )
        require(
            self.prefix_horizon <= self.guidance_horizon <= self.prev_chunk.shape[0],
            "RTC horizon exceeds available prefix",
        )


@dataclass(frozen=True)
class Request:
    episode_id: str
    request_id: str
    request_seq: int
    obs_step: int
    seed: int
    task_id: int
    instruction: str
    control_hz: float
    front: Array
    wrist: Array
    state8: Array
    mode: str
    injected_delay_ms: int
    rtc: Optional[RTCPrefix] = None

    def __post_init__(self):
        require(
            all(
                isinstance(x, str) and x
                for x in (self.episode_id, self.request_id, self.instruction)
            ),
            "Missing request text",
        )
        require(
            all(uint(x) for x in (self.request_seq, self.obs_step, self.seed, self.task_id)),
            "Invalid request index",
        )
        require(numeric(self.control_hz) and self.control_hz > 0, "Invalid control rate")
        require(
            all(
                image.dtype == "u8" and image.shape == (256, 256, 3)
                for image in (self.front, self.wrist)
            ),
            "Expected raw 256x256 RGB cameras",
        )
        require(self.state8.dtype == "f32-le" and self.state8.shape == (8,), "Expected state8")
        require(
            self.mode in MODES
            and uint(self.injected_delay_ms)
            and self.injected_delay_ms in DELAYS,
            "Invalid policy mode or delay",
        )
        if self.rtc is not None:
            require(
                self.mode == "rtc_guided" and self.rtc.prev_chunk_start_step == self.obs_step,
                "RTC prefix must start at observation step",
            )
            require(
                self.rtc.prev_request_id != self.request_id and self.request_seq > 0,
                "RTC prefix must come from an earlier request",
            )


@dataclass(frozen=True)
class RTCChunk:
    actions: Array
    action_space_id: str

    def __post_init__(self):
        require(
            self.actions.dtype == "f32-le" and len(self.actions.shape) == 2,
            "Expected RTC action matrix",
        )
        require(
            isinstance(self.action_space_id, str) and bool(self.action_space_id),
            "Missing RTC action space identity",
        )


@dataclass(frozen=True)
class Response:
    episode_id: str
    request_id: str
    model_id: str
    ckpt_rev: str
    dtype: str
    request_seq: int
    obs_step: int
    chunk_start_step: int
    chunk_len: int
    action_chunk: Array
    inference_time_ms: float
    preprocessing_ms: float = 0.0
    postprocessing_ms: float = 0.0
    server_queue_ms: float = 0.0
    action_space: str = ACTION_SPACE
    rtc_chunk: Optional[RTCChunk] = None
    device_vram_mb: Optional[float] = None

    def __post_init__(self):
        require(
            all(
                isinstance(x, str) and x
                for x in (
                    self.episode_id,
                    self.request_id,
                    self.model_id,
                    self.ckpt_rev,
                    self.dtype,
                )
            ),
            "Missing response identity",
        )
        require(
            all(
                uint(x)
                for x in (self.request_seq, self.obs_step, self.chunk_start_step, self.chunk_len)
            ),
            "Invalid response index",
        )
        require(
            self.chunk_start_step == self.obs_step and self.action_space == ACTION_SPACE,
            "Invalid response alignment or action space",
        )
        require(
            self.action_chunk.dtype == "f32-le" and self.action_chunk.shape == (self.chunk_len, 7),
            "Invalid action chunk",
        )
        require(
            all(
                numeric(x) and x >= 0
                for x in (
                    self.inference_time_ms,
                    self.preprocessing_ms,
                    self.postprocessing_ms,
                    self.server_queue_ms,
                )
            ),
            "Invalid latency",
        )
        if self.rtc_chunk is not None:
            require(self.rtc_chunk.actions.shape[0] == self.chunk_len, "RTC chunk length mismatch")
        require(
            self.device_vram_mb is None
            or numeric(self.device_vram_mb)
            and self.device_vram_mb >= 0,
            "Invalid GPU memory sample",
        )

    def validate_request(self, request):
        require(
            (self.episode_id, self.request_id, self.request_seq, self.obs_step)
            == (request.episode_id, request.request_id, request.request_seq, request.obs_step),
            "Response belongs to another request",
        )


def array_object(array):
    return {"dtype": array.dtype, "shape": list(array.shape), "data": array.data}


def parse_array(data):
    require(type(data) is dict and set(data) == {"dtype", "shape", "data"}, "Invalid array")
    require(type(data["shape"]) is list, "Expected array shape list")
    return Array(data["dtype"], tuple(data["shape"]), data["data"])


def pack(message):
    data = dict(vars(message), schema_version=VERSION)
    if isinstance(message, Request):
        data["images"] = {}
        for name in ("front", "wrist"):
            data["images"][name] = dict(
                array_object(data.pop(name)), color="RGB", orientation="raw_sim"
            )
        data["state8"] = array_object(message.state8)
        if message.rtc is not None:
            data["rtc"] = dict(vars(message.rtc), prev_chunk=array_object(message.rtc.prev_chunk))
    else:
        require(isinstance(message, Response), "Unknown protocol message")
        if message.device_vram_mb is None:
            data.pop("device_vram_mb")
        data["action_chunk"] = array_object(message.action_chunk)
        if message.rtc_chunk is not None:
            data["rtc_chunk"] = dict(
                vars(message.rtc_chunk), actions=array_object(message.rtc_chunk.actions)
            )
    result = msgpack.packb(data, use_bin_type=True)
    require(len(result) <= MAX_MESSAGE, "Message exceeds size limit")
    return result


def _unique_mapping(items):
    result = dict(items)
    require(len(items) == len(result), "Duplicate map key")
    return result


def unpack(payload, message_type):
    require(0 < len(payload) <= MAX_MESSAGE, "Invalid message size")
    try:
        data = msgpack.unpackb(payload, raw=False, object_pairs_hook=_unique_mapping)
        require(
            type(data) is dict
            and type(data.get("schema_version")) is int
            and data.pop("schema_version") == VERSION,
            "Unsupported schema version",
        )
        if message_type is Request:
            images = data.pop("images")
            require(set(images) == {"front", "wrist"}, "Expected two cameras")
            for name, img in images.items():
                require(
                    img.pop("color") == "RGB" and img.pop("orientation") == "raw_sim",
                    "Invalid image convention",
                )
                data[name] = parse_array(img)
            data["state8"] = parse_array(data["state8"])
            if data["rtc"] is not None:
                rtc = data["rtc"]
                rtc["prev_chunk"] = parse_array(rtc["prev_chunk"])
                data["rtc"] = RTCPrefix(**rtc)
        elif message_type is Response:
            data.setdefault("device_vram_mb", None)
            data["action_chunk"] = parse_array(data["action_chunk"])
            if data["rtc_chunk"] is not None:
                rtc = data["rtc_chunk"]
                rtc["actions"] = parse_array(rtc["actions"])
                data["rtc_chunk"] = RTCChunk(**rtc)
        else:
            raise ValueError("Unknown protocol message type")
        require(set(data) == set(message_type.__dataclass_fields__), "Invalid message fields")
        return message_type(**data)
    except (KeyError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError("Invalid protocol message") from error
