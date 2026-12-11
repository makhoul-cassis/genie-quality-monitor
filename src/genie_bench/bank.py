"""The question bank: a fixed, versioned set of questions with gold answers.

The bank is the benchmark. Because it never moves, re-scoring it over time is a clean
drift signal (see the drift module). Nothing here touches Spark.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# General question categories, plus data-agent categories for a bank aimed at a curated
# Genie agent over a metric view.
BENCH_CATEGORIES = (
    "PRODUCT_QUESTION",
    "BEST_PRACTICES",
    "TECH_TROUBLESHOOTING",
    "KPI",
    "BREAKDOWN",
    "RANKING",
    "DEFINITION",
    "AMBIGUOUS",
)

# How each question's answer is graded. "should_clarify" expects Genie to ask a
# clarifying question rather than answer, so it is the only mode allowed an empty gold.
GRADE_MODES = ("numeric", "semantic", "exact", "should_clarify")


@dataclass(frozen=True)
class BenchQuestion:
    id: str
    question: str
    gold_answer: str
    category: str
    grade_on: str


def load_bank(path: str | Path) -> tuple[BenchQuestion, ...]:
    """Load and validate the YAML question bank.

    Raises ``ValueError`` with a specific message on any contract violation so a bad
    bank fails fast at the start of a run rather than mid-way through calling Genie.
    """
    document = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("The question bank must be a mapping with a 'questions' list")
    raw_questions = document.get("questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise ValueError("The question bank must contain a non-empty 'questions' list")

    questions: list[BenchQuestion] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_questions):
        question = _parse_question(raw, index)
        if question.id in seen_ids:
            raise ValueError(f"Duplicate question id: {question.id!r}")
        seen_ids.add(question.id)
        questions.append(question)
    return tuple(questions)


def _parse_question(raw: Any, index: int) -> BenchQuestion:
    if not isinstance(raw, dict):
        raise ValueError(f"Question #{index + 1} must be a mapping")
    question_id = str(raw.get("id", "")).strip()
    if not question_id:
        raise ValueError(f"Question #{index + 1} is missing a non-empty 'id'")
    text = str(raw.get("question", "")).strip()
    if not text:
        raise ValueError(f"Question {question_id!r} is missing a non-empty 'question'")
    category = str(raw.get("category", "")).strip()
    if category not in BENCH_CATEGORIES:
        raise ValueError(
            f"Question {question_id!r} has category {category!r}; expected one of {BENCH_CATEGORIES}"
        )
    grade_on = str(raw.get("grade_on", "")).strip()
    if grade_on not in GRADE_MODES:
        raise ValueError(
            f"Question {question_id!r} has grade_on {grade_on!r}; expected one of {GRADE_MODES}"
        )
    gold_answer = str(raw.get("gold_answer", "")).strip()
    if not gold_answer and grade_on != "should_clarify":
        raise ValueError(
            f"Question {question_id!r} needs a non-empty 'gold_answer' unless grade_on is "
            "'should_clarify'"
        )
    return BenchQuestion(
        id=question_id,
        question=text,
        gold_answer=gold_answer,
        category=category,
        grade_on=grade_on,
    )
