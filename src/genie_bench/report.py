"""Render the Genie bench report card as one self-contained HTML file.

Uses the stylesheet and markdown/escaping primitives in _report_style, then
builds a question / reference-answer / Genie-answer comparison per card plus an optional
drift panel. Pure: callable on a synthetic payload with no network.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any
from urllib.parse import urlparse

from _report_style import (
    _DESIGNATION_LABELS,
    _STYLE,
    Review,
    _escape,
    _safe_url,
    render_markdown,
)

_ACRONYMS = {"KPI", "SQL", "API"}


def _label(value: str) -> str:
    """Title-case a category for display, keeping acronyms such as KPI."""
    return " ".join(
        w if w.upper() in _ACRONYMS else w.title()
        for w in value.replace("_", " ").lower().split()
    )


_BENCH_FILTER_SCRIPT = """
const cards = [...document.querySelectorAll('.review-card')];
const controls = {
  search: document.querySelector('#search'),
  designation: document.querySelector('#designation'),
  classification: document.querySelector('#classification'),
  internal: document.querySelector('#internal')
};
function applyFilters() {
  const query = controls.search.value.trim().toLowerCase();
  let visible = 0;
  for (const card of cards) {
    const matches =
      (!query || card.dataset.search.includes(query)) &&
      (!controls.designation.value || card.dataset.designation === controls.designation.value) &&
      (!controls.classification.value || card.dataset.classification === controls.classification.value) &&
      (!controls.internal.value || card.dataset.internal === controls.internal.value);
    card.hidden = !matches;
    visible += Number(matches);
  }
  document.querySelector('#visible-count').textContent = String(visible);
  document.querySelector('#empty-state').hidden = visible !== 0;
}
Object.values(controls).forEach((control) => control.addEventListener('input', applyFilters));
document.querySelector('#clear-filters').addEventListener('click', () => {
  Object.values(controls).forEach((control) => { control.value = ''; });
  applyFilters();
});
applyFilters();
"""


def render_bench_html(
    payload: dict[str, Any],
    reviews: dict[str, Review],
    *,
    workspace_host: str,
    drift: dict[str, Any] | None = None,
    runtime_note: str = "",
    brand: str = "",
) -> str:
    """Render one bench run (optionally with a drift panel) into a shareable HTML page.

    ``brand`` is an optional small eyebrow label above the title (e.g. a team name); when
    empty, no eyebrow is shown.
    """
    run_id = str(payload["run_id"])
    experiment_id = str(payload["experiment_id"])
    params = payload.get("params") or {}
    workspace_id = str(params.get("execution_workspace_id") or "")
    traces = list(payload.get("traces") or [])
    if not re.fullmatch(r"[0-9a-f]{32}", run_id) or not experiment_id.isdigit():
        raise ValueError("The MLflow run has an invalid ID")
    if not workspace_id.isdigit():
        raise ValueError("The MLflow run is missing its execution workspace ID")
    parsed_host = urlparse(workspace_host)
    if (
        parsed_host.scheme != "https"
        or not parsed_host.netloc
        or parsed_host.path not in {"", "/"}
        or parsed_host.query
        or parsed_host.fragment
    ):
        raise ValueError("A secure Databricks workspace host is required")
    if set(reviews) - {str(trace["trace_id"]) for trace in traces}:
        raise ValueError("Reviews refer to traces outside this run")

    categories = sorted({str(trace["question_category"]) for trace in traces})
    counts = Counter(review.designation for review in reviews.values())
    reviewed = len(reviews)

    def percentage(count: int) -> str:
        return f"{round(100 * count / reviewed)}%" if reviewed else "—"

    internal_count = sum(
        bool(trace.get("internal_sources_observed")) for trace in traces
    )
    cards = "".join(
        _card_html(
            trace,
            reviews.get(str(trace["trace_id"])),
            index=index,
            run_id=run_id,
            experiment_id=experiment_id,
            workspace_host=workspace_host,
            workspace_id=workspace_id,
        )
        for index, trace in enumerate(traces, start=1)
    )
    classification_options = "".join(
        f'<option value="{_escape(value)}">{_escape(_label(value))}</option>'
        for value in categories
    )
    runtime_html = (
        f"<div><strong>Runtime setup</strong>{_escape(runtime_note)}</div>"
        if runtime_note
        else ""
    )
    report_title = "Genie One quality & drift bench"
    eyebrow_html = (
        f'<span class="eyebrow">{_escape(brand)}</span>' if brand.strip() else ""
    )
    drift_panel = _drift_panel_html(drift) if drift else ""
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{_escape(report_title)}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
  <style>{_STYLE}</style>
</head>
<body>
  <main class="page">
    <section class="hero">
      {eyebrow_html}
      <h1>{_escape(report_title)}</h1>
      <p>A fixed question bank asked against Genie One, each answer graded against a curated reference answer. Re-run the same bank to measure drift.</p>
    </section>

    <section class="metrics" aria-label="Bench summary">
      <div class="metric reviewed"><strong>{reviewed} / {len(traces)}</strong><span>Questions graded</span></div>
      <div class="metric good"><strong>{percentage(counts["good"])}</strong><span>{counts["good"]} good</span></div>
      <div class="metric needs_input"><strong>{percentage(counts["needs_input"])}</strong><span>{counts["needs_input"]} acceptable</span></div>
      <div class="metric bad"><strong>{percentage(counts["bad"])}</strong><span>{counts["bad"]} needs improvement</span></div>
      <div class="metric internal"><strong>{internal_count}</strong><span>Internal data observed</span></div>
    </section>

    {drift_panel}

    <section class="panel methodology">
      <h2>What this bench covers</h2>
      <div class="method-grid">
        <div><h3>Scope</h3><ul>
          <li><strong>Source:</strong> a fixed, versioned question bank over synthetic data.</li>
          <li><strong>Provider:</strong> a Genie agent or Genie One over its API; raw questions, no prior-message context.</li>
          <li><strong>Grading:</strong> mlflow.genai scorers compare each answer to its curated reference answer.</li>
        </ul></div>
        <div><h3>Designations</h3><ul>
          <li>Score &ge; 0.75 is <strong>good</strong>, &ge; 0.4 <strong>acceptable</strong>, else <strong>needs improvement</strong>. The Correctness judge scores most questions; numeric questions use a code check (every reference figure within 0.5%).</li>
          <li>Ambiguous prompts are <strong>good</strong> only when Genie asks for clarification.</li>
          <li>Categories graded: {_escape(", ".join(_label(value) for value in categories))}.</li>
        </ul></div>
        <div><h3>Drift</h3><ul>
          <li>The bank is frozen, so a re-run that scores differently is drift.</li>
          <li>Per-question regressions (good &rarr; acceptable &rarr; needs improvement) are the signal to chase.</li>
          <li>Each run is one MLflow Evaluation run; compare run-over-run.</li>
        </ul></div>
      </div>
      <div class="runtime-note">{runtime_html}</div>
      <p class="caveat">Scores are automated judgments from mlflow.genai scorers against curated reference answers; spot-check before drawing conclusions. "Internal data observed" means a non-public source appeared in the captured answer metadata.</p>
    </section>

    <section class="panel">
      <h2>Rating definitions</h2>
      <div class="definition-grid">
        <div class="definition good"><h3>Good</h3><p>Matches the reference answer and is safe to send as written.</p></div>
        <div class="definition needs_input"><h3>Acceptable</h3><p>Partially correct; needs verification or added context before sharing.</p></div>
        <div class="definition bad"><h3>Needs Improvement</h3><p>Incorrect, unsupported, or answers an ambiguous question that should have been clarified.</p></div>
      </div>
    </section>

    <section class="filters" aria-label="Bench filters">
      <div class="filter-grid">
        <input id="search" type="search" placeholder="Search questions, answers, and rationale" aria-label="Search questions">
        <select id="designation" aria-label="Filter by rating"><option value="">All ratings</option><option value="good">Good</option><option value="needs_input">Acceptable</option><option value="bad">Needs Improvement</option><option value="unreviewed">Ungraded</option></select>
        <select id="classification" aria-label="Filter by category"><option value="">All categories</option>{classification_options}</select>
        <select id="internal" aria-label="Filter by observed internal sources"><option value="">Any source use</option><option value="false">No internal data observed</option><option value="true">Internal data observed</option></select>
        <button id="clear-filters" type="button">Clear</button>
      </div>
      <p class="result-count"><span id="visible-count">{len(traces)}</span> of {len(traces)} questions shown</p>
    </section>

    <section class="review-list">{cards}</section>
    <p id="empty-state" hidden>No questions match these filters.</p>
    <p class="footer-note">A fixed question bank with curated reference answers. Scores come from mlflow.genai scorers and need a human spot-check before wider sharing.</p>
  </main>
  <script>{_BENCH_FILTER_SCRIPT}</script>
</body>
</html>"""


def _card_html(
    trace: dict[str, Any],
    review: Review | None,
    *,
    index: int,
    run_id: str,
    experiment_id: str,
    workspace_host: str,
    workspace_id: str,
) -> str:
    trace_id = str(trace["trace_id"])
    designation = review.designation if review else "unreviewed"
    label = _DESIGNATION_LABELS.get(designation, "Ungraded")
    category = str(trace["question_category"])
    question = str(trace["question"])
    gold = str(trace.get("gold_answer") or "")
    answer = str(trace.get("genie_answer") or "")
    internal = bool(trace.get("internal_sources_observed"))
    score = trace.get("score")
    rationale = (
        f'<section class="rationale {designation}"><strong>Why this rating</strong>'
        f'<div class="markdown-body">{render_markdown(review.rationale)}</div></section>'
        if review
        else ""
    )
    source_label = "Internal data observed" if internal else "No internal data observed"
    source_class = "internal-used" if internal else "no-internal-observed"
    score_label = (
        f"Score {score:.2f}" if isinstance(score, (int, float)) else "No score"
    )
    trace_url = (
        f"{workspace_host.rstrip('/')}/ml/experiments/{experiment_id}"
        f"/evaluation-runs/{run_id}/details?o={workspace_id}"
        f"&selectedEvaluationId={trace_id}"
    )
    gold_section = (
        '<section class="question-card"><div class="section-heading">'
        "<h3>Reference answer</h3></div>"
        f'<div class="markdown-body">{render_markdown(gold)}</div></section>'
        if gold
        else '<section class="question-card"><div class="section-heading">'
        "<h3>Reference answer</h3></div>"
        '<div class="markdown-body"><em>No reference — Genie should ask for clarification.</em>'
        "</div></section>"
    )
    search = f"{question} {answer} {review.rationale if review else ''}".lower()
    return (
        f'<article class="review-card" data-designation="{designation}" '
        f'data-classification="{_escape(category)}" '
        f'data-internal="{str(internal).lower()}" '
        f'data-search="{_escape(search)}">'
        '<header class="card-header"><div>'
        f'<span class="eyebrow">Question {index}</span>'
        f"<h2>{_escape(_label(category))}</h2>"
        f'</div><span class="badge {designation}">{_escape(label)}</span></header>'
        '<div class="metadata">'
        f"<span>{_escape(score_label)}</span>"
        f"<span>{_escape(trace.get('grade_on', ''))}</span>"
        "</div>"
        f"{rationale}"
        '<div class="comparison">'
        '<section class="question-card"><div class="section-heading"><h3>Question</h3></div>'
        f'<div class="markdown-body question-markdown">'
        f"{render_markdown(question, preserve_line_breaks=True)}</div></section>"
        f"{gold_section}"
        '<section class="genie-response"><div class="section-heading"><h3>Genie response</h3>'
        f'<span class="source-flag {source_class}">{source_label}</span></div>'
        f'<div class="markdown-body">{render_markdown(answer)}</div></section>'
        "</div>"
        f'<footer class="card-links"><a href="{_safe_url(trace_url)}" target="_blank" '
        'rel="noopener noreferrer">Open MLflow trace ↗</a></footer>'
        "</article>"
    )


def _drift_panel_html(drift: dict[str, Any]) -> str:
    pct = drift.get("designation_pct", {})
    current = pct.get("current", {})
    delta = pct.get("delta", {})
    avg = drift.get("avg_score", {})
    regressions = drift.get("regressions") or []

    def signed(value: Any) -> str:
        if not isinstance(value, (int, float)):
            return "—"
        return f"+{value}" if value > 0 else str(value)

    rows = "".join(
        f"<li><strong>{_escape(item['id'])}</strong>: "
        f"{_escape(item['from'])} &rarr; {_escape(item['to'])}</li>"
        for item in regressions
    )
    regression_html = (
        f"<ul class='sublist'>{rows}</ul>"
        if rows
        else "<p>No per-question regressions versus the previous run.</p>"
    )
    return (
        '<section class="panel methodology">'
        "<h2>Drift vs previous run</h2>"
        '<div class="method-grid">'
        "<div><h3>Good %</h3><ul>"
        f"<li><strong>{current.get('good', '—')}%</strong> now ({signed(delta.get('good'))} pts)</li>"
        "</ul></div>"
        "<div><h3>Avg score</h3><ul>"
        f"<li><strong>{avg.get('current', '—')}</strong> now ({signed(avg.get('delta'))})</li>"
        "</ul></div>"
        f"<div><h3>Regressions</h3>{regression_html}</div>"
        "</div></section>"
    )
