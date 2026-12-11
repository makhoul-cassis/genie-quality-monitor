"""Credential-free tests for the Genie agent provider (Conversation API) used by the bench."""

from __future__ import annotations

from typing import Any

import pytest
from genie_client import PollError, ProviderStatus, poll_genie
from genie_space_client import GenieSpaceClient

SPACE = "01f0000000000000000000000000a1b2"


class _FakeApi:
    def __init__(self, statuses: list[str], *, fail_first_poll: bool = False) -> None:
        self.statuses = list(statuses)
        self.fail_first_poll = fail_first_poll
        self.calls: list[tuple[str, str]] = []

    def do(
        self, method: str, path: str, body: Any = None, query: Any = None
    ) -> dict[str, Any]:
        self.calls.append((method, path))
        if path.endswith("/start-conversation"):
            assert body == {"content": "What was our fill rate in Q3 2026?"}
            return {"conversation_id": "c1", "message_id": "m1"}
        if path.endswith("/query-result"):
            return {
                "statement_response": {
                    "manifest": {"schema": {"columns": [{"name": "fill_rate"}]}},
                    "result": {"data_array": [["0.9156"]]},
                }
            }
        if self.fail_first_poll:
            self.fail_first_poll = False
            raise RuntimeError("503")
        status = self.statuses.pop(0)
        message: dict[str, Any] = {"status": status}
        if status == "COMPLETED":
            message["attachments"] = [
                {"text": {"content": "The fill rate in Q3 2026 was 91.6%."}},
                {
                    "attachment_id": "a1",
                    "query": {
                        "query": "SELECT MEASURE(`Fill Rate`) FROM fill_metrics",
                        "description": "Fill rate",
                    },
                },
            ]
        if status == "FAILED":
            message["error"] = {
                "error": "[INSUFFICIENT_PERMISSIONS] no SELECT",
                "type": "SQL_EXECUTION_EXCEPTION",
            }
        return message


class _FakeConfig:
    host = "https://example.cloud.databricks.com"


class _FakeWorkspace:
    def __init__(self, api: _FakeApi) -> None:
        self.api_client = api
        self.config = _FakeConfig()

    def get_workspace_id(self) -> int:
        return 123


def _poll(client: GenieSpaceClient) -> Any:
    first = client.ask("What was our fill rate in Q3 2026?")
    assert first.status is ProviderStatus.IN_PROGRESS
    return poll_genie(client, first, monotonic=lambda: 0.0, sleep=lambda _: None)


def test_completed_answer_renders_text_rows_and_sql() -> None:
    api = _FakeApi(["SUBMITTED", "EXECUTING_QUERY", "COMPLETED"])
    response = _poll(GenieSpaceClient(_FakeWorkspace(api), SPACE))
    assert response.status is ProviderStatus.COMPLETED
    assert "91.6%" in response.final_answer
    assert "| 0.9156 |" in response.final_answer
    assert "```sql" in response.final_answer
    assert (
        response.query_items == ()
    )  # an agent's own tables are not "internal sources"
    assert response.deep_link.endswith("/genie/rooms/" + SPACE + "/chats/c1?o=123")


def test_failed_message_is_terminal_with_the_error() -> None:
    api = _FakeApi(["ASKING_AI", "FAILED"])
    response = _poll(GenieSpaceClient(_FakeWorkspace(api), SPACE))
    assert response.status is ProviderStatus.FAILED
    assert "INSUFFICIENT_PERMISSIONS" in response.final_answer


def test_transient_poll_error_is_retried() -> None:
    api = _FakeApi(["COMPLETED"], fail_first_poll=True)
    client = GenieSpaceClient(_FakeWorkspace(api), SPACE)
    with pytest.raises(PollError):
        client.poll("c1", "m1")  # the raw poll surfaces a retryable PollError ...
    api.statuses = ["COMPLETED"]
    assert (
        _poll(client).status is ProviderStatus.COMPLETED
    )  # ... which poll_genie retries


def test_space_id_is_required() -> None:
    with pytest.raises(ValueError):
        GenieSpaceClient(_FakeWorkspace(_FakeApi([])), "")


# --- numeric_match (code-based grader for grade_on: numeric) -------------------------------
from grading import extract_figures, numeric_match_verdict  # noqa: E402


def test_extract_figures_skips_years_and_quarters_and_scales_suffixes() -> None:
    assert extract_figures(
        "In Q3 2026 Cardiovascular saved about $1.57M; 8,635 pickup"
    ) == [1570000.0, 8635.0]


def test_numeric_match_accepts_rounding_and_fractions() -> None:
    gold = "The fill rate in Q3 2026 was 91.6%."
    assert numeric_match_verdict(gold, "Your fill rate in Q3 2026 was 91.56%.")[0]
    assert numeric_match_verdict(gold, "| fill_rate |\n| 0.9155663009112889 |")[0]


def test_numeric_match_rejects_wrong_or_missing_figures() -> None:
    gold = "Cardiovascular saved customers the most in January to September 2026, about $1.57M."
    ok, why = numeric_match_verdict(gold, "Cardiovascular saved $1,710,868.23")
    assert not ok and "1.57e+06" in why
    assert not numeric_match_verdict("76.4%", "How do you define on-time delivery?")[0]
