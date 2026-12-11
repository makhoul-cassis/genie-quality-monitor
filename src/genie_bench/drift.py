"""Compare two bench runs of the same fixed bank: the drift signal.

Pure functions over the summary dicts run_bench returns, so
drift is fully unit-testable without MLflow.
"""

from __future__ import annotations

from typing import Any

# Ordered best -> worst; a move toward the end of this list is a regression.
_DESIGNATION_RANK = {"good": 0, "needs_input": 1, "bad": 2}


def _percentages(designations: dict[str, int], total: int) -> dict[str, float]:
    if total <= 0:
        return {"good": 0.0, "needs_input": 0.0, "bad": 0.0}
    return {
        key: round(100 * designations.get(key, 0) / total, 1)
        for key in ("good", "needs_input", "bad")
    }


def compare_runs(
    prev_summary: dict[str, Any], curr_summary: dict[str, Any]
) -> dict[str, Any]:
    """Return aggregate deltas and the per-question regressions between two bench runs."""
    prev_counts = prev_summary.get("designations", {})
    curr_counts = curr_summary.get("designations", {})
    prev_total = sum(prev_counts.values())
    curr_total = sum(curr_counts.values())
    prev_pct = _percentages(prev_counts, prev_total)
    curr_pct = _percentages(curr_counts, curr_total)

    prev_by_id = {row["id"]: row for row in prev_summary.get("per_question", [])}
    curr_by_id = {row["id"]: row for row in curr_summary.get("per_question", [])}

    regressions: list[dict[str, Any]] = []
    improvements: list[dict[str, Any]] = []
    for question_id, curr_row in curr_by_id.items():
        prev_row = prev_by_id.get(question_id)
        if prev_row is None:
            continue
        prev_rank = _DESIGNATION_RANK.get(prev_row["designation"])
        curr_rank = _DESIGNATION_RANK.get(curr_row["designation"])
        if prev_rank is None or curr_rank is None:
            continue
        change = {
            "id": question_id,
            "from": prev_row["designation"],
            "to": curr_row["designation"],
            "prev_score": prev_row.get("score"),
            "curr_score": curr_row.get("score"),
        }
        if curr_rank > prev_rank:
            regressions.append(change)
        elif curr_rank < prev_rank:
            improvements.append(change)

    return {
        "prev_run_id": prev_summary.get("run_id"),
        "curr_run_id": curr_summary.get("run_id"),
        "designation_pct": {
            "previous": prev_pct,
            "current": curr_pct,
            "delta": {key: round(curr_pct[key] - prev_pct[key], 1) for key in curr_pct},
        },
        "avg_score": {
            "previous": prev_summary.get("avg_score"),
            "current": curr_summary.get("avg_score"),
            "delta": round(
                (curr_summary.get("avg_score") or 0.0)
                - (prev_summary.get("avg_score") or 0.0),
                4,
            ),
        },
        "internal_sources": {
            "previous": prev_summary.get("questions_with_internal_sources"),
            "current": curr_summary.get("questions_with_internal_sources"),
            "delta": (curr_summary.get("questions_with_internal_sources") or 0)
            - (prev_summary.get("questions_with_internal_sources") or 0),
        },
        "regressions": regressions,
        "improvements": improvements,
    }
