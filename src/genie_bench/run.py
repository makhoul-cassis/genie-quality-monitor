"""Ask a fixed question bank against Genie One, trace each answer, and grade with MLflow.

The Genie client and the MLflow module are injectable, so the whole flow is driveable
by fakes in a credential-free test. The live grading uses ``mlflow.genai`` scorers.
"""

from __future__ import annotations

import contextlib
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

import mlflow
from _report_style import Review
from bank import BenchQuestion
from databricks.sdk import WorkspaceClient
from genie_client import ProviderStatus, extract_provenance, poll_genie
from grading import build_scorers, review_for
from mlflow.entities import AssessmentSource, AssessmentSourceType

REFERENCE_EXPECTATION = "reference_answer"
_SOURCE_ID = "genie_bench.run"


def _default_genie_factory(workspace: Any) -> Any:
    from genie_client import GenieMcpClient

    caller = workspace.current_user.me()
    return GenieMcpClient.from_workspace_client(
        workspace,
        expected_principal_id=caller.id,
        expected_workspace_id=str(workspace.get_workspace_id()),
    )


def _default_trace_fetcher(mlflow_module: Any, trace_ids: Sequence[str]) -> list[Any]:
    """Fetch each captured trace by id (fluent spans auto-link to the active run)."""
    traces = []
    for trace_id in trace_ids:
        trace = mlflow_module.get_trace(trace_id)
        if trace is not None:
            traces.append(trace)
    return traces


def run_bench(
    questions: Sequence[BenchQuestion],
    *,
    experiment_name: str,
    workspace_factory: Callable[[], Any] = WorkspaceClient,
    genie_factory: Callable[[Any], Any] = _default_genie_factory,
    mlflow_module: Any = mlflow,
    scorers_factory: Callable[[], list[Any]] = build_scorers,
    trace_fetcher: Callable[[Any, Sequence[str]], list[Any]] = _default_trace_fetcher,
    question_limit: int | None = None,
    brand: str = "",
) -> dict[str, Any]:
    """Run the bank once and return a summary plus a report-ready payload and reviews."""
    if not questions:
        raise ValueError("The question bank is empty")
    selected = list(questions[:question_limit]) if question_limit else list(questions)

    workspace = workspace_factory()
    host = workspace.config.host
    workspace_id = str(workspace.get_workspace_id())

    if mlflow_module.active_run() is not None:
        raise RuntimeError("Finish the active MLflow run before starting a bench run")
    mlflow_module.set_tracking_uri("databricks")
    client = mlflow_module.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        # Create it so the folder is drop-in: no manual experiment setup in a new workspace.
        experiment_id = str(client.create_experiment(experiment_name))
    elif getattr(experiment, "lifecycle_stage", "active") != "active":
        raise RuntimeError(
            f"The MLflow experiment {experiment_name!r} exists but is deleted"
        )
    else:
        experiment_id = str(experiment.experiment_id)
    mlflow_module.set_experiment(experiment_id=experiment_id)

    genie = genie_factory(workspace)
    run_name = f"genie-bench · {len(selected)} questions"
    with mlflow_module.start_run(
        experiment_id=experiment_id,
        run_name=run_name,
        description=(
            "Fixed question bank asked against Genie One, graded by mlflow.genai "
            "scorers against each question's curated reference answer. Synthetic data; "
            "re-run the same bank to measure drift."
        ),
    ) as run:
        run_id = run.info.run_id
        run_url = f"{host.rstrip('/')}/?o={workspace_id}#mlflow/experiments/{experiment_id}/runs/{run_id}"
        mlflow_module.log_params(
            {
                "selected_questions": len(selected),
                "question_limit": (
                    question_limit if question_limit is not None else "ALL"
                ),
                "execution_workspace_id": workspace_id,
            }
        )

        captured: list[dict[str, Any]] = []
        for question in selected:
            captured.append(_capture(question, genie, mlflow_module, host))

        # Grade with mlflow.genai scorers. If scoring is unavailable in the runtime, still
        # produce the report (answers + reference), just ungraded, rather than failing the run.
        scores_by_trace: dict[str, tuple[float | None, bool]] = {}
        grading_error = ""
        graded_debug: list[dict[str, Any]] = []
        trace_ids = [row["trace_id"] for row in captured]
        gold_by_trace = {row["trace_id"]: row["gold_answer"] for row in captured}
        try:
            mlflow_module.flush_trace_async_logging()
            traces = trace_fetcher(mlflow_module, trace_ids)
            # Correctness reads the gold answer from each row's expectations (expected_response),
            # so pass it explicitly rather than relying on a trace expectation name.
            mlflow_module.genai.evaluate(
                data=[
                    {
                        "trace": trace,
                        "expectations": {
                            "expected_response": gold_by_trace.get(_trace_id(trace), "")
                        },
                    }
                    for trace in traces
                ],
                scorers=scorers_factory(),
            )
            # evaluate attaches assessments to the traces; re-fetch to read fresh copies.
            mlflow_module.flush_trace_async_logging()
            graded = trace_fetcher(mlflow_module, trace_ids)
            grade_by_trace = {row["trace_id"]: row["grade_on"] for row in captured}
            scores_by_trace = {
                _trace_id(trace): _grade_score(
                    trace, grade_by_trace.get(_trace_id(trace), "")
                )
                for trace in graded
            }
            graded_debug = [_assessment_debug(trace) for trace in graded]
        except Exception as error:
            grading_error = f"{type(error).__name__}: {error}"
            print(f"grading step skipped ({grading_error}); report renders ungraded")

        reviews: dict[str, Any] = {}
        report_traces: list[dict[str, Any]] = []
        per_question: list[dict[str, Any]] = []
        designations: Counter[str] = Counter()
        total_score = 0.0
        scored = 0
        internal_count = 0
        for row in captured:
            score, asked_for_clarification = scores_by_trace.get(
                row["trace_id"], (None, False)
            )
            if score is None and row["grade_on"] != "should_clarify":
                # No score (grading unavailable): render the card ungraded rather than fail.
                review = Review(
                    designation="unreviewed",
                    rationale=_rationale(row, score, asked_for_clarification),
                )
            else:
                review = review_for(
                    grade_on=row["grade_on"],
                    score=score,
                    rationale=_rationale(row, score, asked_for_clarification),
                    asked_for_clarification=asked_for_clarification,
                )
            reviews[row["trace_id"]] = review
            designations[review.designation] += 1
            if score is not None:
                total_score += score
                scored += 1
            internal_count += int(row["internal_sources_observed"])
            report_traces.append(
                {
                    "trace_id": row["trace_id"],
                    "question_id": row["question_id"],
                    "question": row["question"],
                    "gold_answer": row["gold_answer"],
                    "genie_answer": row["genie_answer"] or "",
                    "question_category": row["question_category"],
                    "grade_on": row["grade_on"],
                    "score": score,
                    "internal_sources_observed": row["internal_sources_observed"],
                }
            )
            per_question.append(
                {
                    "id": row["question_id"],
                    "designation": review.designation,
                    "score": score,
                }
            )

        avg_score = round(total_score / scored, 4) if scored else 0.0
        mlflow_module.log_metrics(
            {
                "processed_questions": len(captured),
                "good": designations["good"],
                "needs_input": designations["needs_input"],
                "bad": designations["bad"],
                "avg_score": avg_score,
                "questions_with_internal_sources": internal_count,
            }
        )

        payload = {
            "run_id": run_id,
            "experiment_id": experiment_id,
            "run_name": run_name,
            "params": {"execution_workspace_id": workspace_id},
            "traces": report_traces,
        }
        # Self-publish the report card as a rendered HTML artifact on the run (stable link).
        with contextlib.suppress(Exception):
            from report import render_bench_html

            report_html = render_bench_html(
                payload, reviews, workspace_host=host, brand=brand
            )
            mlflow_module.log_text(report_html, "genie_bench_report.html")

    return {
        "run_id": run_id,
        "run_url": run_url,
        "experiment_id": experiment_id,
        "run_name": run_name,
        "question_count": len(selected),
        "designations": dict(designations),
        "avg_score": avg_score,
        "questions_with_internal_sources": internal_count,
        "per_question": per_question,
        "payload": payload,
        "reviews": reviews,
        "workspace_host": host,
        "grading_error": grading_error,
        "graded_debug": graded_debug,
    }


def _capture(
    question: BenchQuestion,
    genie: Any,
    mlflow_module: Any,
    host: str,
) -> dict[str, Any]:
    outputs: dict[str, Any] = {
        "genie_answer": None,
        "genie_status": None,
        "observed_sources": [],
        "internal_sources_observed": False,
    }
    outcome = "FAILED"
    # Fluent span inside the active run: the trace auto-links to the run and is readable
    # back via mlflow.get_trace(trace_id). (The runtime's MlflowClient.start_trace has no
    # run_id argument, so the fluent API is used here.)
    with mlflow_module.start_span(
        name=_trace_name(question.question), span_type="CHAIN"
    ) as span:
        span.set_inputs({"question": question.question})
        try:
            response = genie.ask(question.question)
            response = poll_genie(genie, response)
            outputs["genie_answer"] = response.final_answer
            outputs["genie_status"] = response.status.value
            if response.status is ProviderStatus.COMPLETED and response.final_answer:
                outcome = "RESPONSE_CAPTURED"
            elif response.status is ProviderStatus.FAILED:
                outcome = "FAILED"
            else:
                outcome = "INCOMPLETE"
            provenance = extract_provenance(response, host)
            outputs["internal_sources_observed"] = provenance.internal_sources_observed
            outputs["observed_sources"] = [
                s.reference for s in provenance.observed_sources
            ]
        except Exception as error:
            outputs["genie_status"] = "ERROR"
            outputs["genie_error_code"] = type(error).__name__
        # Output is the answer STRING so the Correctness judge compares answer vs. expected
        # (a dict output would be judged as a mismatch). Metadata lives in attributes.
        span.set_outputs(outputs["genie_answer"] or "")
        span.set_attributes(
            {
                "capture_outcome": outcome,
                "genie_status": outputs["genie_status"],
                "internal_sources_observed": outputs["internal_sources_observed"],
                "observed_sources": outputs["observed_sources"],
                "question_id": question.id,
                "question_category": question.category,
                "grade_on": question.grade_on,
            }
        )
        # Trace id attribute differs across MLflow versions (trace_id vs request_id).
        trace_id = (
            getattr(span, "trace_id", None) or getattr(span, "request_id", None) or ""
        )

    for key, value in (
        ("question_id", question.id),
        ("question_category", question.category),
        ("grade_on", question.grade_on),
    ):
        with contextlib.suppress(Exception):
            mlflow_module.set_trace_tag(trace_id, key, value)
    # Best-effort: the gold answer also travels in the report payload, so a differing
    # log_expectation signature must not fail the run.
    if question.gold_answer:
        with contextlib.suppress(Exception):
            mlflow_module.log_expectation(
                trace_id=trace_id,
                name=REFERENCE_EXPECTATION,
                value=question.gold_answer,
                source=AssessmentSource(
                    source_type=AssessmentSourceType.CODE,
                    source_id=_SOURCE_ID,
                ),
                metadata={"grade_on": question.grade_on, "question_id": question.id},
            )
    return {
        "trace_id": trace_id,
        "question_id": question.id,
        "question": question.question,
        "gold_answer": question.gold_answer,
        "question_category": question.category,
        "grade_on": question.grade_on,
        "genie_answer": outputs["genie_answer"],
        "internal_sources_observed": outputs["internal_sources_observed"],
    }


def _trace_name(question: str, limit: int = 96) -> str:
    collapsed = " ".join(question.split())
    return collapsed[:limit] if collapsed else "bench question"


def _trace_id(trace: Any) -> str:
    return trace.info.trace_id


def _assessments(trace: Any) -> tuple[Any, ...]:
    info = getattr(trace, "info", None)
    return tuple(
        getattr(info, "assessments", None) or getattr(trace, "assessments", None) or ()
    )


def _assessment_value(assessment: Any) -> Any:
    """Pull the verdict out of an assessment across MLflow Feedback shapes."""
    value = getattr(assessment, "value", None)
    if value is None:
        feedback = getattr(assessment, "feedback", None)
        value = getattr(feedback, "value", None) if feedback is not None else None
    return value


def _score_from_trace(trace: Any) -> tuple[float | None, bool]:
    """Read the correctness score and clarification signal from a trace's assessments.

    Tolerant of shape: a numeric value is used directly; a yes/true verdict is 1.0 and
    no/false is 0.0. The clarification guideline passing marks that Genie asked for input.
    """
    score: float | None = None
    asked_for_clarification = False
    for assessment in _assessments(trace):
        name = (getattr(assessment, "name", "") or "").lower()
        value = _assessment_value(assessment)
        if "clarification" in name:
            asked_for_clarification = _as_bool(value)
            continue
        if "correct" in name:
            score = _as_score(value)
    return score, asked_for_clarification


def _grade_score(trace: Any, grade_on: str) -> tuple[float | None, bool]:
    """Correctness for most questions; the code-based numeric_match for grade_on: numeric."""
    score, asked_for_clarification = _score_from_trace(trace)
    if grade_on == "numeric":
        for assessment in _assessments(trace):
            if (getattr(assessment, "name", "") or "").lower() == "numeric_match":
                numeric = _as_score(_assessment_value(assessment))
                if numeric is not None:
                    score = numeric
    return score, asked_for_clarification


def _assessment_debug(trace: Any) -> dict[str, Any]:
    return {
        "trace_id": _trace_id(trace),
        "assessments": [
            {"name": getattr(a, "name", ""), "value": str(_assessment_value(a))}
            for a in _assessments(trace)
        ],
    }


def _as_score(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return max(0.0, min(1.0, float(value)))
    token = str(value).strip().lower()
    if token in {"", "none", "null"}:
        return None
    if token in {"yes", "true", "pass", "correct"} or token.startswith(
        ("yes", "correct", "pass")
    ):
        return 1.0
    if token in {"no", "false", "fail", "incorrect"} or token.startswith(
        ("no", "incorrect", "fail")
    ):
        return 0.0
    return None


def _as_bool(value: Any) -> bool:
    token = str(value).strip().lower()
    return token in {"yes", "true", "pass"} or token.startswith(("yes", "true", "pass"))


def _rationale(
    row: dict[str, Any], score: float | None, asked_for_clarification: bool
) -> str:
    if row["grade_on"] == "should_clarify":
        return (
            "Genie asked a clarifying question for an intentionally ambiguous prompt."
            if asked_for_clarification
            else "Genie answered an intentionally ambiguous prompt instead of asking for input."
        )
    if score is None:
        return "No correctness score was produced for this question."
    if row["grade_on"] == "numeric":
        return (
            f"Numeric match {score:.2f}: every figure in the curated reference answer must appear "
            "in Genie's answer within 0.5%."
        )
    return f"Correctness score {score:.2f} against the curated reference answer."
