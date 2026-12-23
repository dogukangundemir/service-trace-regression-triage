"""Shared data, a real server process and scripted language models."""

import re

import pytest

from triage.data import generate
from triage.server import McpClient, server_command
from triage.store import build_database


class ScriptedModel:
    """Returns prepared replies and keeps the conversation it was shown."""

    def __init__(self, *replies: str) -> None:
        self.replies, self.messages = list(replies), []

    def generate(self, messages: list[dict], prefix: str, max_new_tokens: int) -> str:
        self.messages = messages
        return self.replies.pop(0)


class CitingModel:
    """Reads the logs, then calls every case a slow build and cites the first line it saw."""

    def generate(self, messages: list[dict], prefix: str, max_new_tokens: int) -> str:
        if prefix.startswith('{"tool"'):
            return '{"tool": "query_logs"}' if len(messages) == 2 else '{"tool": "finish"}'
        log_id = re.search(r"L\d{5}|$", str(messages)).group()
        return ('{"verdict": "regression", "cause": "slow_build", "confidence": 0.5, '
                f'"cited_log_ids": ["{log_id}"], "next_check": "Bisect the build."}}')


@pytest.fixture(scope="session")
def dataset():
    return generate("development")


@pytest.fixture(scope="session")
def database(dataset, tmp_path_factory):
    path = tmp_path_factory.mktemp("store") / "development.sqlite"
    build_database(path, dataset)
    return path


@pytest.fixture(scope="session")
def client(database):
    with McpClient(server_command(database, "hashing")) as running:
        yield running
