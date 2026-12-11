from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import pytest
from bank import BenchQuestion, load_bank
from drift import compare_runs
from genie_client import ProviderResponse, ProviderStatus
from grading import designation_for, review_for
from report import render_bench_html
from run import run_bench

RUN_ID = "abcdef0123456789abcdef0123456789"
WORKSPACE_ID = "123456789"
HOST = "https://example.cloud.databricks.com"

_GOOD_BANK = """
questions:
  - id: q1
    category: PRODUCT_QUESTION
    question: "What was total revenue in 2023?"
    gold_answer: "About $4.2M."
    grade_on: numeric
  - id: q2
    category: BEST_PRACTICES
    question: "Define an active customer."
    gold_answer: "An order in the trailing 90 days."
    grade_on: semantic
  - id: q3
    category: PRODUCT_QUESTION
    question: "Show me the breakdown."
    gold_answer: ""
    grade_on: should_clarify
"""


# --- bank -----------------------------------------------------------------------------
def _write(tmp_path: Any, text: str) -> str:
    path = tmp_path / "bank.yaml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_load_bank_happy_path(tmp_path: Any) -> None:
    questions = load_bank(_write(tmp_path, _GOOD_BANK))
    assert [q.id for q in questions] == ["q1", "q2", "q3"]
    assert questions[2].gold_answer == "" and questions[2].grade_on == "should_clarify"


@pytest.mark.parametrize(
    "bank",
    [
        "questions: []",
        'questions:\n  - category: PRODUCT_QUESTION\n    question: "x"\n    gold_answer: "y"\n    grade_on: exact',
        'questions:\n  - id: a\n    category: NOPE\n    question: "x"\n    gold_answer: "y"\n    grade_on: exact',
        'questions:\n  - id: a\n    category: PRODUCT_QUESTION\n    question: "x"\n    gold_answer: "y"\n    grade_on: vibes',
        'questions:\n  - id: a\n    category: PRODUCT_QUESTION\n    question: "x"\n    gold_answer: ""\n    grade_on: exact',
        'questions:\n  - id: a\n    category: PRODUCT_QUESTION\n    question: ""\n    gold_answer: "y"\n    grade_on: exact',
    ],
)
def test_load_bank_rejects_invalid(tmp_path: Any, bank: str) -> None:
    with pytest.raises(ValueError):
        load_bank(_write(tmp_path, bank))


def test_load_bank_rejects_duplicate_ids(tmp_path: Any) -> None:
    bank = (
        "questions:\n"
        '  - id: dup\n    category: PRODUCT_QUESTION\n    question: "a"\n    gold_answer: "x"\n    grade_on: exact\n'
        '  - id: dup\n    category: PRODUCT_QUESTION\n    question: "b"\n    gold_answer: "y"\n    grade_on: exact\n'
    )
    with pytest.raises(ValueError, match="Duplicate question id"):
        load_bank(_write(tmp_path, bank))


# --- grading --------------------------------------------------------------------------
def test_designation_thresholds() -> None:
    assert designation_for(0.9) == "good"
    assert designation_for(0.75) == "good"
    assert designation_for(0.5) == "needs_input"
    assert designation_for(0.4) == "needs_input"
    assert designation_for(0.2) == "bad"


def test_designation_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        designation_for(1.5)


def test_review_should_clarify_both_ways() -> None:
    assert (
        review_for(
            grade_on="should_clarify",
            score=None,
            rationale="r",
            asked_for_clarification=True,
        ).designation
        == "good"
    )
    assert (
        review_for(
            grade_on="should_clarify",
            score=None,
            rationale="r",
            asked_for_clarification=False,
        ).designation
        == "bad"
    )


def test_review_numeric_requires_score() -> None:
    with pytest.raises(ValueError):
        review_for(grade_on="numeric", score=None, rationale="r")


# --- drift ----------------------------------------------------------------------------
def test_compare_runs_flags_regression_and_delta() -> None:
    prev = {
        "run_id": "p",
        "avg_score": 0.8,
        "questions_with_internal_sources": 1,
        "designations": {"good": 2, "needs_input": 0, "bad": 0},
        "per_question": [
            {"id": "q1", "designation": "good", "score": 0.9},
            {"id": "q2", "designation": "good", "score": 0.8},
        ],
    }
    curr = {
        "run_id": "c",
        "avg_score": 0.55,
        "questions_with_internal_sources": 2,
        "designations": {"good": 1, "needs_input": 0, "bad": 1},
        "per_question": [
            {"id": "q1", "designation": "good", "score": 0.9},
            {"id": "q2", "designation": "bad", "score": 0.2},
        ],
    }
    result = compare_runs(prev, curr)
    assert [r["id"] for r in result["regressions"]] == ["q2"]
    assert result["improvements"] == []
    assert result["designation_pct"]["delta"]["good"] == -50.0
    assert result["avg_score"]["delta"] == -0.25
    assert result["internal_sources"]["delta"] == 1


# --- report ---------------------------------------------------------------------------
def _payload() -> dict[str, Any]:
    return {
        "run_id": RUN_ID,
        "experiment_id": "42",
        "params": {"execution_workspace_id": WORKSPACE_ID},
        "traces": [
            {
                "trace_id": "tr-1",
                "question_id": "q1",
                "question": "What was total revenue in 2023?",
                "gold_answer": "About $4.2M.",
                "genie_answer": "Total revenue in 2023 was about $4.2M.",
                "question_category": "PRODUCT_QUESTION",
                "grade_on": "numeric",
                "score": 0.92,
                "internal_sources_observed": True,
            },
            {
                "trace_id": "tr-2",
                "question_id": "q3",
                "question": "Show me the breakdown.",
                "gold_answer": "",
                "genie_answer": "Which metric would you like broken down?",
                "question_category": "PRODUCT_QUESTION",
                "grade_on": "should_clarify",
                "score": None,
                "internal_sources_observed": False,
            },
        ],
    }


def test_render_bench_html_is_complete() -> None:
    from _report_style import Review

    reviews = {
        "tr-1": Review(designation="good", rationale="Correctness score 0.92."),
        "tr-2": Review(designation="good", rationale="Asked for clarification."),
    }
    html = render_bench_html(_payload(), reviews, workspace_host=HOST)
    assert "Genie One quality &amp; drift bench" in html
    assert 'class="metrics"' in html
    assert "<h3>Question</h3>" in html and "<h3>Reference answer</h3>" in html
    assert "<h3>Genie response</h3>" in html
    assert "Open MLflow trace" in html
    # no thread dialog elements or behavior
    assert "data-thread-dialog" not in html
    assert "<dialog" not in html


def test_render_bench_html_with_drift_panel() -> None:
    from _report_style import Review

    reviews = {
        "tr-1": Review(designation="good", rationale="ok"),
        "tr-2": Review("good", "ok"),
    }
    drift = {
        "designation_pct": {"current": {"good": 50.0}, "delta": {"good": -50.0}},
        "avg_score": {"current": 0.55, "delta": -0.25},
        "regressions": [{"id": "q2", "from": "good", "to": "bad"}],
    }
    html = render_bench_html(_payload(), reviews, workspace_host=HOST, drift=drift)
    assert "Drift vs previous run" in html
    assert "q2" in html


def test_render_bench_html_rejects_unknown_review() -> None:
    from _report_style import Review

    with pytest.raises(ValueError, match="outside this run"):
        render_bench_html(
            _payload(), {"tr-x": Review("good", "ok")}, workspace_host=HOST
        )


# --- run_bench with fakes (zero network) ----------------------------------------------
class _FakeSpan:
    def __init__(self, trace_id: str) -> None:
        self.trace_id = trace_id
        self.inputs: Any = None
        self.outputs: Any = None
        self.attributes: dict[str, Any] = {}

    def set_inputs(self, inputs: Any) -> None:
        self.inputs = inputs

    def set_outputs(self, outputs: Any) -> None:
        self.outputs = outputs

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        self.attributes.update(attributes)


@dataclass
class _FakeAssessment:
    name: str
    value: Any


@dataclass
class _FakeTraceInfo:
    trace_id: str
    assessments: list[_FakeAssessment]


@dataclass
class _FakeTrace:
    info: _FakeTraceInfo


@dataclass
class _FakeExperiment:
    experiment_id: str = "42"
    lifecycle_stage: str = "active"


class _FakeClient:
    def __init__(self, *, existing: bool = True) -> None:
        self.existing = existing
        self.created: list[str] = []

    def get_experiment_by_name(self, name: str) -> _FakeExperiment | None:
        return _FakeExperiment() if self.existing else None

    def create_experiment(self, name: str) -> str:
        self.created.append(name)
        return "99"


@dataclass
class _FakeRunInfo:
    run_id: str = RUN_ID


@dataclass
class _FakeRun:
    info: _FakeRunInfo = field(default_factory=_FakeRunInfo)


class _FakeGenai:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def evaluate(self, *, data: Any, scorers: Any) -> None:
        self.calls.append({"data": data, "scorers": scorers})


class _FakeMlflow:
    def __init__(self, *, existing_experiment: bool = True) -> None:
        self.client = _FakeClient(existing=existing_experiment)
        self.genai = _FakeGenai()
        self.spans: list[_FakeSpan] = []
        self.trace_tags: list[tuple[str, str, str]] = []
        self.expectations: list[dict[str, Any]] = []
        self.metrics: dict[str, Any] = {}
        self.params: dict[str, Any] = {}

    def active_run(self) -> None:
        return None

    def set_tracking_uri(self, uri: str) -> None:
        pass

    def MlflowClient(self) -> _FakeClient:
        return self.client

    def set_experiment(self, *, experiment_id: str) -> None:
        pass

    def log_params(self, params: dict[str, Any]) -> None:
        self.params.update(params)

    def log_metrics(self, metrics: dict[str, Any]) -> None:
        self.metrics.update(metrics)

    def log_expectation(self, **kwargs: Any) -> None:
        self.expectations.append(kwargs)

    def set_trace_tag(self, trace_id: str, key: str, value: str) -> None:
        self.trace_tags.append((trace_id, key, value))

    def flush_trace_async_logging(self) -> None:
        pass

    @contextmanager
    def start_span(self, *, name: str, span_type: str) -> Any:
        span = _FakeSpan(f"tr-{len(self.spans) + 1}")
        self.spans.append(span)
        yield span

    @contextmanager
    def start_run(self, **kwargs: Any) -> Any:
        yield _FakeRun()


class _FakeGenie:
    def ask(self, question: str) -> ProviderResponse:
        return ProviderResponse(
            conversation_id="c1",
            response_id="r1",
            status=ProviderStatus.COMPLETED,
            final_answer=f"Answer to: {question}",
            query_items=(),
            deep_link=None,
        )

    def poll(
        self, conversation_id: str, response_id: str
    ) -> ProviderResponse:  # pragma: no cover
        raise AssertionError("poll should not be called when ask already completed")


class _FakeWorkspace:
    class _Config:
        host = HOST

    config = _Config()

    def get_workspace_id(self) -> str:
        return WORKSPACE_ID


def test_run_bench_drives_trace_grade_report_without_network() -> None:
    questions = (
        BenchQuestion(
            "q1",
            "What was total revenue in 2023?",
            "About $4.2M.",
            "PRODUCT_QUESTION",
            "numeric",
        ),
        BenchQuestion(
            "q2", "Show me the breakdown.", "", "PRODUCT_QUESTION", "should_clarify"
        ),
    )
    fake_mlflow = _FakeMlflow()

    def fetcher(mlflow_module: Any, trace_ids: Any) -> list[_FakeTrace]:
        plans = {
            "tr-1": [_FakeAssessment("correctness", 0.9)],
            "tr-2": [_FakeAssessment("clarification_when_ambiguous", True)],
        }
        return [_FakeTrace(_FakeTraceInfo(tid, plans[tid])) for tid in trace_ids]

    summary = run_bench(
        questions,
        experiment_name="/Shared/genie-bench",
        workspace_factory=_FakeWorkspace,
        genie_factory=lambda workspace: _FakeGenie(),
        mlflow_module=fake_mlflow,
        scorers_factory=list,
        trace_fetcher=fetcher,
    )

    # traces + grading happened with no network
    assert [span.trace_id for span in fake_mlflow.spans] == ["tr-1", "tr-2"]
    assert all(span.outputs is not None for span in fake_mlflow.spans)
    assert len(fake_mlflow.genai.calls) == 1
    assert len(fake_mlflow.expectations) == 1  # only q1 has a gold answer
    assert fake_mlflow.expectations[0]["name"] == "reference_answer"

    # designations: q1 scored 0.9 -> good, q2 clarified -> good
    assert summary["designations"]["good"] == 2
    assert {row["id"] for row in summary["per_question"]} == {"q1", "q2"}
    assert summary["avg_score"] == 0.9

    # the returned payload renders through the shared report card
    html = render_bench_html(
        summary["payload"], summary["reviews"], workspace_host=summary["workspace_host"]
    )
    assert "Genie One quality" in html


def test_run_bench_creates_experiment_when_missing() -> None:
    questions = (
        BenchQuestion(
            "q1", "A question?", "An answer.", "PRODUCT_QUESTION", "semantic"
        ),
    )
    fake_mlflow = _FakeMlflow(existing_experiment=False)

    def fetcher(mlflow_module: Any, trace_ids: Any) -> list[_FakeTrace]:
        return [
            _FakeTrace(_FakeTraceInfo(tid, [_FakeAssessment("correctness", 1.0)]))
            for tid in trace_ids
        ]

    summary = run_bench(
        questions,
        experiment_name="/Shared/genie-bench",
        workspace_factory=_FakeWorkspace,
        genie_factory=lambda workspace: _FakeGenie(),
        mlflow_module=fake_mlflow,
        scorers_factory=list,
        trace_fetcher=fetcher,
    )

    # a missing experiment is created rather than raising
    assert fake_mlflow.client.created == ["/Shared/genie-bench"]
    assert summary["experiment_id"] == "99"


def test_render_bench_html_brand_eyebrow_is_optional() -> None:
    payload = {
        "run_id": RUN_ID,
        "experiment_id": "42",
        "params": {"execution_workspace_id": WORKSPACE_ID},
        "traces": [],
    }
    without = render_bench_html(payload, {}, workspace_host=HOST)
    assert 'class="eyebrow"' not in without
    with_brand = render_bench_html(payload, {}, workspace_host=HOST, brand="Acme Data")
    assert "Acme Data" in with_brand
