from __future__ import annotations

import base64
import struct
from dataclasses import replace

import msgpack
import pytest

from lingbot_benchmark.policies.base import EpisodeContext
from lingbot_benchmark.policies.mock import MockPolicy
from lingbot_benchmark.protocol import Array, Request, Response, pack, unpack


def project(data):
    if isinstance(data, bytes):
        return base64.b64encode(data).decode()
    if isinstance(data, list):
        return [project(value) for value in data]
    if isinstance(data, dict):
        return {key: project(value) for key, value in data.items()}
    return data


def test_binary_roundtrip(request_message, schema_validator):
    request = replace(request_message, mode="rtc_guided")
    mock = MockPolicy(12, 32)
    mock.reset(EpisodeContext(request.episode_id, request.seed))
    response = mock.predict(request)
    for key, message in (("infer_request", request), ("infer_response", response)):
        wire = pack(message)
        assert unpack(wire, type(message)) == message
        schema_validator(key).validate(project(msgpack.unpackb(wire, raw=False)))
    assert response.action_chunk.shape == (12, 7)
    assert response.rtc_chunk.actions.shape == (12, 32)


@pytest.mark.parametrize(
    "malformation", ["version", "camera", "byte_length", "non_finite", "extra", "type", "missing"]
)
def test_malformed_request(request_message, malformation):
    data = msgpack.unpackb(pack(request_message), raw=False)
    if malformation == "version":
        data["schema_version"] = True
    elif malformation == "camera":
        data["images"]["front"]["color"] = "BGR"
    elif malformation == "byte_length":
        data["state8"]["data"] = b""
    elif malformation == "non_finite":
        data["state8"]["data"] = struct.pack("<8f", float("inf"), *([0] * 7))
    elif malformation == "extra":
        data["unrecognized"] = "field"
    elif malformation == "type":
        data["obs_step"] = True
    else:
        del data["rtc"]
    with pytest.raises(ValueError):
        unpack(msgpack.packb(data, use_bin_type=True), Request)


def test_response_identity_and_nonfinite(request_message):
    mock = MockPolicy()
    mock.reset(EpisodeContext(request_message.episode_id, request_message.seed))
    response = mock.predict(request_message)
    assert unpack(pack(response), Response) == response
    with pytest.raises(ValueError, match="another request"):
        response.validate_request(replace(request_message, episode_id="different"))
    with pytest.raises(ValueError, match="Non-finite"):
        Array.floats((1,), [float("nan")])
    with pytest.raises(ValueError, match="Invalid action chunk"):
        replace(response, chunk_len=1)
