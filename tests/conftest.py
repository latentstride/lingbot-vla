from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from lingbot_benchmark.eval.episode import CAMERA
from lingbot_benchmark.protocol import Array, Request


@pytest.fixture
def request_message():
    return Request(
        "episode",
        "request",
        0,
        0,
        7,
        0,
        "put bowl on plate",
        20,
        CAMERA,
        CAMERA,
        Array.floats((8,), [0.0] * 8),
        "sync_chunk",
        0,
    )


@pytest.fixture
def schema_validator():
    def lookup(name):
        schema = json.loads(
            (Path(__file__).resolve().parents[1] / "schemas" / f"{name}.v1.json").read_text()
        )
        Draft202012Validator.check_schema(schema)
        return Draft202012Validator(schema)

    return lookup
