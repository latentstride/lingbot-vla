from __future__ import annotations

from dataclasses import replace
from time import monotonic, sleep

import pytest

from lingbot_benchmark.policies.base import EpisodeContext
from lingbot_benchmark.policies.mock import MockPolicy
from lingbot_benchmark.transport import AsyncInference, PolicyClient, serve


@pytest.mark.parametrize("keep_alive", [True, False])
def test_http_replay_context_and_async(request_message, keep_alive):
    with serve(MockPolicy()) as port, PolicyClient(port, keep_alive=keep_alive) as client:
        assert client.describe().chunk_len == 10
        with pytest.raises(ValueError, match="400"):
            client.predict(request_message)
        client.reset(EpisodeContext(request_message.episode_id, request_message.seed))
        assert (client.connection.sock is not None) == keep_alive
        first = client.predict(request_message)
        assert client.predict(request_message) == first
        with pytest.raises(ValueError, match="400"):
            client.predict(replace(request_message, instruction="different payload"))
        with AsyncInference(client, monotonic) as async_client:
            async_client.submit(replace(request_message, request_id="next", request_seq=1))
            with pytest.raises(ValueError, match="already pending"):
                async_client.submit(request_message)
            deadline = monotonic() + 3
            while (result := async_client.poll()) is None and monotonic() < deadline:
                sleep(0.005)
            assert result is not None and result[0].request_id == "next"
        with pytest.raises(ValueError, match="400"):
            client.predict(request_message)
