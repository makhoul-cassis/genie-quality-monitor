"""Find the previous bench run for drift, and append each run to Delta for the dashboard and alert.

Every run
logs a compact ``bench_summary.json`` artifact, and the next run of the same target and bank
loads the latest one automatically. The Delta tables give an AI/BI dashboard and a SQL alert one
row per run and one row per question.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

RUNS_TABLE = "genie_bench_runs"
RESULTS_TABLE = "genie_bench_results"


def previous_summary(
    client: Any,
    experiment_id: str,
    target: str,
    bank_sha: str,
    current_run_id: str,
    explicit_run_id: str = "",
) -> dict[str, Any] | None:
    """Return the compact summary of the latest earlier run of this target and bank, if any."""
    import mlflow

    if explicit_run_id:
        candidates = [explicit_run_id]
    else:
        runs = client.search_runs(
            experiment_ids=[experiment_id],
            filter_string=(
                f"tags.bench_target = '{target}' and tags.bank_sha = '{bank_sha}' "
                "and attributes.status = 'FINISHED'"
            ),
            order_by=["attributes.start_time DESC"],
            max_results=10,
        )
        candidates = [r.info.run_id for r in runs if r.info.run_id != current_run_id]
    for run_id in candidates:
        try:
            return mlflow.artifacts.load_dict(f"runs:/{run_id}/bench_summary.json")
        except (
            Exception
        ) as error:  # an interrupted run has no summary; try the next one
            print(f"skipping run {run_id}: {type(error).__name__}")
    return None


_RUNS_DDL = """
CREATE TABLE IF NOT EXISTS {t} (
  run_id STRING COMMENT 'MLflow run ID of the bench run',
  run_ts TIMESTAMP COMMENT 'When the bench run finished (UTC)',
  provider STRING COMMENT 'genie_agent (Conversation API) or genie_one (Genie One MCP)',
  target STRING COMMENT 'What was graded: genie_agent:<space_id> or genie_one',
  space_id STRING COMMENT 'Genie space ID for genie_agent runs',
  space_variant STRING COMMENT 'Space config variant applied before the run (baseline or degraded)',
  bank_sha STRING COMMENT 'Hash of questions.yaml and grading.py; drift compares runs of the same bank and grader only',
  questions INT COMMENT 'Questions asked',
  good INT COMMENT 'Answers rated Good (score >= 0.75, or a clarifying question when one was due)',
  acceptable INT COMMENT 'Answers rated Acceptable (score >= 0.40)',
  needs_improvement INT COMMENT 'Answers rated Needs Improvement (score < 0.40)',
  ungraded INT COMMENT 'Answers the judges did not score',
  good_pct DOUBLE COMMENT 'Good answers / questions, percent',
  avg_score DOUBLE COMMENT 'Mean Correctness score, 0 to 1',
  prev_run_id STRING COMMENT 'Run this one was compared with (null for a baseline)',
  regressions INT COMMENT 'Questions whose rating got worse than in the previous run',
  improvements INT COMMENT 'Questions whose rating got better than in the previous run',
  good_pct_delta DOUBLE COMMENT 'Change in good_pct vs the previous run, points',
  run_url STRING COMMENT 'Link to the MLflow run (report card under Artifacts)'
) COMMENT 'Genie quality bench: one row per run. Feeds the Genie quality monitor dashboard and the regression alert.'
"""

_RESULTS_DDL = """
CREATE TABLE IF NOT EXISTS {t} (
  run_id STRING COMMENT 'MLflow run ID of the bench run',
  run_ts TIMESTAMP COMMENT 'When the bench run finished (UTC)',
  provider STRING COMMENT 'genie_agent or genie_one',
  target STRING COMMENT 'genie_agent:<space_id> or genie_one',
  space_variant STRING COMMENT 'Space config variant applied before the run',
  question_id STRING COMMENT 'Stable question ID from questions.yaml',
  category STRING COMMENT 'Question category (KPI, BREAKDOWN, RANKING, DEFINITION, AMBIGUOUS)',
  grade_on STRING COMMENT 'numeric, exact, semantic or should_clarify',
  designation STRING COMMENT 'good, needs_input (Acceptable), bad (Needs Improvement) or unreviewed',
  score DOUBLE COMMENT 'Correctness score, 0 to 1 (null when not scored)',
  prev_designation STRING COMMENT 'Rating of the same question in the previous run',
  regressed BOOLEAN COMMENT 'True when the rating got worse than in the previous run',
  question STRING COMMENT 'Question text',
  gold_answer STRING COMMENT 'Curated reference answer',
  genie_answer STRING COMMENT 'What Genie answered (truncated to 4,000 characters)',
  trace_id STRING COMMENT 'MLflow trace ID for this answer'
) COMMENT 'Genie quality bench: one row per question per run.'
"""


def append_results(
    spark: Any,
    schema: str,
    summary: dict[str, Any],
    compact: dict[str, Any],
    drift: dict[str, Any] | None,
    *,
    provider: str,
    target: str,
    space_id: str,
    space_variant: str,
) -> None:
    runs_t, results_t = f"{schema}.{RUNS_TABLE}", f"{schema}.{RESULTS_TABLE}"
    spark.sql(_RUNS_DDL.format(t=runs_t))
    spark.sql(_RESULTS_DDL.format(t=results_t))
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    d = summary["designations"]
    total = summary["question_count"] or 0
    regressions = {r["id"]: r for r in (drift or {}).get("regressions", [])}
    prev = {}
    if drift:
        for row in (drift.get("regressions") or []) + (drift.get("improvements") or []):
            prev[row["id"]] = row["from"]
    run_row = [
        (
            summary["run_id"],
            now,
            provider,
            target,
            space_id or None,
            space_variant,
            compact["bank_sha"],
            int(total),
            int(d.get("good", 0)),
            int(d.get("needs_input", 0)),
            int(d.get("bad", 0)),
            int(d.get("unreviewed", 0)),
            round(100.0 * d.get("good", 0) / total, 1) if total else None,
            float(summary["avg_score"]),
            (drift or {}).get("prev_run_id"),
            len(regressions) if drift else None,
            len((drift or {}).get("improvements", [])) if drift else None,
            float(drift["designation_pct"]["delta"]["good"]) if drift else None,
            summary["run_url"],
        )
    ]
    spark.createDataFrame(run_row, schema=spark.table(runs_t).schema).write.mode(
        "append"
    ).saveAsTable(runs_t)

    by_trace = {t["trace_id"]: t for t in summary["payload"]["traces"]}
    rows = []
    for trace_id, review in summary["reviews"].items():
        t = by_trace[trace_id]
        designation = (
            review.designation
            if hasattr(review, "designation")
            else review["designation"]
        )
        prev_designation = prev.get(t["question_id"])
        if drift and prev_designation is None:
            prev_designation = designation  # unchanged vs the previous run
        rows.append(
            (
                summary["run_id"],
                now,
                provider,
                target,
                space_variant,
                t["question_id"],
                t["question_category"],
                t["grade_on"],
                designation,
                float(t["score"]) if isinstance(t.get("score"), (int, float)) else None,
                prev_designation,
                (t["question_id"] in regressions) if drift else None,
                t["question"],
                t.get("gold_answer") or "",
                (t.get("genie_answer") or "")[:4000],
                trace_id,
            )
        )
    if rows:
        spark.createDataFrame(rows, schema=spark.table(results_t).schema).write.mode(
            "append"
        ).saveAsTable(results_t)
