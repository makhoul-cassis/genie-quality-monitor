"""Turn a numeric score into a report-card designation, and wire the live MLflow scorers.

The score->designation mapping is pure and unit-tested. The ``mlflow.genai`` scorers run
live during a bench run; their import is isolated inside :func:`build_scorers` so the
credential-free test suite never needs ``mlflow.genai`` installed or configured.
"""

from __future__ import annotations

import re
from typing import Any

from _report_style import Review

# Score thresholds (0..1) mapped to the three report-card buckets.
GOOD_THRESHOLD = 0.75
NEEDS_INPUT_THRESHOLD = 0.4

GOOD = "good"
NEEDS_INPUT = "needs_input"
BAD = "bad"


def designation_for(score: float) -> str:
    """Map a 0..1 correctness score to a designation."""
    if not 0.0 <= score <= 1.0:
        raise ValueError(f"Score must be within [0, 1]; got {score}")
    if score >= GOOD_THRESHOLD:
        return GOOD
    if score >= NEEDS_INPUT_THRESHOLD:
        return NEEDS_INPUT
    return BAD


def should_clarify_designation(*, asked_for_clarification: bool) -> str:
    """A 'should_clarify' question is good only when Genie asks instead of answering."""
    return GOOD if asked_for_clarification else BAD


def review_for(
    *,
    grade_on: str,
    score: float | None,
    rationale: str,
    asked_for_clarification: bool = False,
) -> Review:
    """Build the report-card :class:`Review` for one graded question.

    For ``should_clarify`` the designation is driven by whether Genie asked a clarifying
    question; otherwise it comes from the numeric score.
    """
    if grade_on == "should_clarify":
        designation = should_clarify_designation(
            asked_for_clarification=asked_for_clarification
        )
    else:
        if score is None:
            raise ValueError(
                "A numeric score is required unless grade_on is 'should_clarify'"
            )
        designation = designation_for(score)
    return Review(designation=designation, rationale=rationale)


def build_scorers() -> list[Any]:
    """Return the live ``mlflow.genai`` scorers that compare Genie's answer to the gold answer.

    Runs only during an actual bench run. ``Correctness`` grades the answer against the
    ``reference_answer`` expectation logged on each trace; the custom guideline scorer
    rewards a clarifying question for deliberately ambiguous ``should_clarify`` prompts.
    Imported lazily so unit tests stay credential- and dependency-free.
    """
    from mlflow.genai.scorers import Correctness, Guidelines

    clarification = Guidelines(
        name="clarification_when_ambiguous",
        guidelines=(
            "If the user's question is too ambiguous to answer precisely, the response should "
            "ask a clarifying question rather than guess. If the question is answerable, the "
            "response should answer it directly."
        ),
    )
    return [Correctness(), clarification, build_numeric_scorer()]


# --- numeric grading -----------------------------------------------------------------------
# Correctness is a strict LLM judge: it failed "91.56%" against a gold answer of "91.6%". For
# grade_on: numeric the bench instead checks, in code, that every figure in the gold answer
# appears in Genie's answer within a relative tolerance. Correctness still runs and stays on
# the trace for review.

NUMERIC_REL_TOLERANCE = 0.005
_NUMBER = re.compile(
    r"(?<![A-Za-z0-9.])(\$?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*([KkMmBb](?![a-z])|%)?"
)
_SCALE = {"k": 1e3, "m": 1e6, "b": 1e9}


def extract_figures(text: str) -> list[float]:
    """Numbers in text, with $1.57M style suffixes applied. Bare years and quarter numbers are skipped."""
    figures: list[float] = []
    for match in _NUMBER.finditer(text or ""):
        dollar, whole, frac, suffix = match.groups()
        start = match.start(2)
        if start > 0 and text[start - 1] in "Qq":
            continue  # "Q3"
        if (
            not frac
            and not suffix
            and "," not in whole
            and len(whole) == 4
            and 1900 <= int(whole) <= 2100
        ):
            continue  # a year
        value = float(whole.replace(",", "") + (frac or ""))
        if suffix and suffix.lower() in _SCALE:
            value *= _SCALE[suffix.lower()]
        figures.append(value)
    return figures


def _close(expected: float, observed: float, rel_tol: float) -> bool:
    for candidate in (observed, observed * 100.0, observed / 100.0):  # 0.9156 vs 91.6%
        if expected == 0:
            if abs(candidate) < 1e-9:
                return True
        elif abs(candidate - expected) / abs(expected) <= rel_tol:
            return True
    return False


def numeric_match_verdict(
    expected: str, response: str, rel_tol: float = NUMERIC_REL_TOLERANCE
) -> tuple[bool, str]:
    """True when every figure in the gold answer appears in the response within rel_tol."""
    wanted = extract_figures(expected)
    if not wanted:
        return True, "The reference answer has no figures to check."
    seen = extract_figures(response)
    missing = [w for w in wanted if not any(_close(w, o, rel_tol) for o in seen)]
    if missing:
        shown = ", ".join(f"{m:g}" for m in missing)
        return (
            False,
            f"Figures from the reference answer missing from the response (±{rel_tol:.1%}): {shown}.",
        )
    return (
        True,
        f"All {len(wanted)} figures in the reference answer appear in the response (±{rel_tol:.1%}).",
    )


def build_numeric_scorer() -> Any:
    from mlflow.entities import Feedback
    from mlflow.genai.scorers import scorer

    @scorer(name="numeric_match")
    def numeric_match(outputs: Any, expectations: dict[str, Any]) -> Feedback:
        expected = str((expectations or {}).get("expected_response") or "")
        passed, rationale = numeric_match_verdict(expected, str(outputs or ""))
        return Feedback(value="yes" if passed else "no", rationale=rationale)

    return numeric_match
