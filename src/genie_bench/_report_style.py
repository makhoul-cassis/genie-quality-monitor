"""Report-card styling and markdown primitives for the bench report card.

``sanitize_text`` normalizes newlines and masks storage paths; the bank holds only
synthetic data, so there is no PII redaction.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import mistune

_DESIGNATION_LABELS = {
    "good": "Good",
    "needs_input": "Acceptable",
    "bad": "Needs Improvement",
}


_STORAGE_PATH = re.compile(
    r"(?i)\b(?P<scheme>s3a?|gs|abfss?|wasbs?|adl)://[^\s<>\"'`)\]}]+"
    r"|\b(?P<dbfs_scheme>i?dbfs):/+[^\s<>\"'`)\]}]+"
)


_STANDALONE_NUMBER = re.compile(r"^[ \t]*(?P<number>[1-9][0-9]*)\.[ \t]*$")


_BULLET_LINE = re.compile(r"^[ \t]*[◦•][ \t]+(?P<text>\S.*)$")


@dataclass(frozen=True)
class Review:
    designation: str
    rationale: str
    evidence_type: str = ""
    evidence_summary: str = ""
    evidence_quote: str = ""
    evidence_url: str = ""


class _SafeRenderer(mistune.HTMLRenderer):
    def link(self, text: str, url: str, title: str | None = None) -> str:
        parsed = urlparse(url)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            return text
        title_attr = f' title="{html.escape(title, quote=True)}"' if title else ""
        return (
            f'<a href="{html.escape(url, quote=True)}"{title_attr} '
            f'target="_blank" rel="noopener noreferrer">{text}</a>'
        )

    def image(self, text: str, url: str, title: str | None = None) -> str:
        return f'<span class="image-placeholder">[Image: {html.escape(text or "attachment")}]</span>'


_MARKDOWN = mistune.create_markdown(
    renderer=_SafeRenderer(escape=True), plugins=["table", "strikethrough"]
)


_LINEBREAK_MARKDOWN = mistune.create_markdown(
    renderer=_SafeRenderer(escape=True),
    plugins=["table", "strikethrough"],
    hard_wrap=True,
)


def sanitize_text(value: Any) -> str:
    """Normalize newlines and mask storage paths."""
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n")

    def replace_storage(match: re.Match[str]) -> str:
        matched = match.group()
        suffix = matched[len(matched.rstrip(".,;:!?")) :]
        scheme = (match.group("scheme") or match.group("dbfs_scheme")).lower()
        prefix = f"{scheme}://" if scheme != "dbfs" else "dbfs:/"
        return prefix + "[REDACTED]" + suffix

    return _STORAGE_PATH.sub(replace_storage, text)


def _normalize_numbered_bullets(value: str) -> str:
    lines = value.split("\n")
    formatted: list[str] = []
    index = 0
    in_code_fence = False
    while index < len(lines):
        line = lines[index]
        if line.lstrip().startswith("```"):
            in_code_fence = not in_code_fence
        number = _STANDALONE_NUMBER.fullmatch(line) if not in_code_fence else None
        next_bullet = (
            _BULLET_LINE.fullmatch(lines[index + 1])
            if number and index + 1 < len(lines)
            else None
        )
        if not next_bullet:
            formatted.append(line)
            index += 1
            continue
        if formatted and formatted[-1].strip():
            formatted.append("")
        while number and next_bullet:
            formatted.append(f"{number.group('number')}.")
            index += 1
            while index < len(lines) and (
                bullet := _BULLET_LINE.fullmatch(lines[index])
            ):
                formatted.append(f"    - {bullet.group('text')}")
                index += 1
            number = (
                _STANDALONE_NUMBER.fullmatch(lines[index])
                if index < len(lines)
                else None
            )
            next_bullet = (
                _BULLET_LINE.fullmatch(lines[index + 1])
                if number and index + 1 < len(lines)
                else None
            )
        if index < len(lines) and lines[index].strip():
            formatted.append("")
    return "\n".join(formatted)


def render_markdown(value: Any, *, preserve_line_breaks: bool = False) -> str:
    normalized = sanitize_text(value)
    if preserve_line_breaks:
        normalized = _normalize_numbered_bullets(normalized)
    normalized = re.sub(r"([^\n])```", r"\1\n```", normalized)
    normalized = re.sub(r"```([^\n])", r"```\n\1", normalized)
    renderer = _LINEBREAK_MARKDOWN if preserve_line_breaks else _MARKDOWN
    return renderer(normalized)


def _escape(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _safe_url(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        raise ValueError("An external link has an invalid URL")
    return _escape(value)


_STYLE = """
:root {
  color-scheme: light;
  --ink: #1f1f1f; --muted: #5f5f5f; --line: #d7d7d7;
  --surface: #fff; --canvas: #f7f7f7; --brand: #ff3621; --action: #2272b4;
  --green: #277a3e; --green-bg: #eaf5ed;
  --amber: #7a5600; --amber-bg: #fff4cf;
  --red: #a12622; --red-bg: #fcebea;
  --purple: #6f42a5; --purple-bg: #f2ebf8;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--canvas); color: var(--ink); font: 15px/1.55 "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; }
a { color: var(--action); text-underline-offset: 2px; }
button, input, select { font: inherit; }
.page { max-width: 1380px; margin: 0 auto; padding: 30px 28px 72px; }
.hero, .panel, .review-card { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; }
.hero { position: relative; overflow: hidden; padding: 30px 32px; }
.hero::before { position: absolute; inset: 0 0 auto; height: 4px; background: var(--brand); content: ""; }
.eyebrow { display: block; color: var(--muted); font-size: 12px; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; }
.hero .eyebrow { color: var(--brand); }
h1 { margin: 6px 0 8px; font-size: clamp(30px, 5vw, 42px); line-height: 1.12; letter-spacing: -.025em; }
.hero p { max-width: 820px; margin: 0; color: var(--muted); font-size: 16px; }
.hero-links { display: flex; gap: 12px; margin-top: 20px; }
.hero-links:empty { display: none; }
.hero-links a { padding: 8px 14px; border-radius: 6px; background: var(--action); color: #fff; font-weight: 700; text-decoration: none; }
.metrics { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; margin: 18px 0; }
.metric { position: relative; overflow: hidden; min-width: 0; padding: 18px 20px; border: 1px solid var(--line); border-radius: 9px; background: var(--surface); }
.metric::before { position: absolute; inset: 0 0 auto; height: 4px; content: ""; }
.metric.reviewed::before { background: var(--action); }
.metric.good::before { background: var(--green); }
.metric.needs_input::before { background: #d89b00; }
.metric.bad::before { background: var(--red); }
.metric.internal::before { background: var(--purple); }
.metric strong { display: block; font-size: 27px; line-height: 1.1; }
.metric span { display: block; margin-top: 5px; color: var(--muted); }
.panel { margin: 18px 0; padding: 22px 24px; }
.panel h2 { margin: 0 0 14px; font-size: 22px; }
.method-grid, .definition-grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px; }
.method-grid h3, .definition h3 { margin: 0 0 8px; font-size: 16px; }
.method-grid ul { margin: 0; padding-left: 1.15rem; }
.method-grid li + li { margin-top: 6px; }
.sublist { margin-top: 5px !important; }
.runtime-note:empty { display: none; }
.runtime-note { margin-top: 18px; padding: 12px 14px; border-radius: 6px; background: #f0f3f6; }
.runtime-note strong { display: block; }
.caveat { margin: 18px 0 0; color: var(--muted); font-size: 13px; }
.definition { padding: 16px; border: 1px solid; border-radius: 8px; }
.definition p { margin: 0; }
.definition.good { border-color: #acd3b6; background: var(--green-bg); }
.definition.needs_input { border-color: #ead7a3; background: #fff9e8; }
.definition.bad { border-color: #e5aaa7; background: var(--red-bg); }
.filters { padding: 18px 20px 12px; border: 1px solid var(--line); border-radius: 9px; background: var(--surface); }
.filter-grid { display: grid; grid-template-columns: minmax(190px, 2fr) repeat(4, minmax(125px, 1fr)) auto; gap: 10px; }
.filter-grid input, .filter-grid select, .filter-grid button { min-width: 0; height: 39px; padding: 7px 10px; border: 1px solid #bfc9d1; border-radius: 5px; background: #fff; color: var(--ink); }
.filter-grid button { cursor: pointer; font-weight: 700; }
.result-count { margin: 11px 0 0; color: var(--muted); font-size: 13px; }
.review-card { overflow: hidden; margin-top: 18px; }
.card-header { display: flex; align-items: center; justify-content: space-between; gap: 18px; padding: 20px 24px 12px; }
.card-header h2 { margin: 3px 0 0; font-size: 19px; line-height: 1.3; }
.badge { flex: 0 0 auto; padding: 6px 10px; border-radius: 999px; font-size: 12px; font-weight: 800; }
.badge.good { color: var(--green); background: var(--green-bg); }
.badge.needs_input { color: var(--amber); background: var(--amber-bg); }
.badge.bad { color: var(--red); background: var(--red-bg); }
.badge.unreviewed { color: #4c4c4c; background: #f0f0f0; }
.metadata { display: flex; flex-wrap: wrap; gap: 8px; padding: 0 24px 17px; }
.metadata span { padding: 5px 9px; border-radius: 999px; background: #f0f0f0; color: #4c4c4c; font-size: 12px; font-weight: 700; }
.rationale, .follow-up-evidence { margin: 0 24px 18px; padding: 14px 16px; border: 1px solid; border-left-width: 4px; border-radius: 6px; }
.rationale.good { border-color: #acd3b6; border-left-color: var(--green); background: var(--green-bg); }
.rationale.needs_input { border-color: #ead7a3; border-left-color: #d89b00; background: #fff9e8; }
.rationale.bad { border-color: #e5aaa7; border-left-color: var(--red); background: var(--red-bg); }
.follow-up-evidence { border-color: #d5c3e6; border-left-color: var(--purple); background: var(--purple-bg); }
.follow-up-evidence.contradicted { border-color: #e5aaa7; border-left-color: var(--red); background: var(--red-bg); }
.follow-up-evidence > strong { display: block; }
.follow-up-evidence blockquote { margin: 10px 0; padding: 9px 12px; border-left: 3px solid rgba(31,31,31,.24); background: rgba(255,255,255,.55); font-style: italic; }
.follow-up-evidence a { font-size: 13px; font-weight: 700; }
.comparison { border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); }
.comparison section { min-width: 0; padding: 22px 24px; }
.comparison section + section { border-top: 1px solid var(--line); }
.question-card { background: #fafafa; }
.section-heading { display: flex; align-items: center; justify-content: space-between; gap: 14px; margin-bottom: 12px; }
.section-heading h3 { margin: 0; font-size: 16px; }
.question-actions { display: flex; align-items: center; flex-wrap: wrap; gap: 10px 16px; }
.question-actions a { font-size: 13px; font-weight: 700; white-space: nowrap; }
.source-flag { flex: 0 0 auto; padding: 5px 9px; border: 1px solid; border-radius: 999px; font-size: 12px; font-weight: 800; }
.source-flag.internal-used { border-color: #e5aaa7; color: var(--red); background: var(--red-bg); }
.source-flag.no-internal-observed { border-color: #dedede; color: #4c4c4c; background: #f0f0f0; }
.card-links { padding: 0 24px 22px; }
.card-links a { font-weight: 800; }
.markdown-body { color: #243442; font-size: 14px; line-height: 1.55; overflow-wrap: anywhere; }
.question-markdown { font-size: 15px; line-height: 1.62; }
.markdown-body > :first-child { margin-top: 0; }
.markdown-body > :last-child { margin-bottom: 0; }
.markdown-body h1, .markdown-body h2, .markdown-body h3, .markdown-body h4 { margin: 1.25em 0 .5em; color: var(--ink); line-height: 1.25; }
.markdown-body h1 { font-size: 22px; } .markdown-body h2 { font-size: 19px; } .markdown-body h3 { font-size: 17px; } .markdown-body h4 { font-size: 15px; }
.markdown-body p { margin: .75em 0; }
.markdown-body ul, .markdown-body ol { margin: .65em 0; padding-left: 1.5rem; }
.markdown-body li + li { margin-top: .3em; }
.markdown-body blockquote { margin: .8em 0; padding: .1em 1em; border-left: 4px solid #b9c7d4; color: #40505f; }
.markdown-body code { padding: .12em .3em; border-radius: 4px; background: #f0f0f0; font: 13px/1.45 ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
.markdown-body pre { margin: .9em 0; padding: 12px 14px; overflow: auto; border: 1px solid #d7d7d7; border-radius: 6px; background: #f7f7f7; white-space: pre; }
.markdown-body pre code { display: block; padding: 0; border: 0; background: transparent; }
.markdown-body table { display: block; max-width: 100%; margin: .9em 0; overflow-x: auto; border-collapse: collapse; }
.markdown-body th, .markdown-body td { padding: 7px 10px; border: 1px solid #cbd6df; text-align: left; vertical-align: top; }
.markdown-body th { background: #f0f0f0; }
.image-placeholder { color: var(--muted); }
#empty-state { padding: 48px; color: var(--muted); text-align: center; }
.footer-note { margin-top: 24px; color: var(--muted); font-size: 13px; }
[hidden] { display: none !important; }
:focus-visible { outline: 3px solid #79b9e8; outline-offset: 2px; }
@media (max-width: 1100px) { .metrics { grid-template-columns: repeat(3, minmax(0, 1fr)); } .filter-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 760px) { .method-grid, .definition-grid { grid-template-columns: 1fr; } .filter-grid { grid-template-columns: 1fr 1fr; } }
@media (max-width: 580px) { .page { padding: 20px 12px 48px; } .hero { padding: 24px; } .metrics, .filter-grid { grid-template-columns: 1fr; } .card-header, .section-heading { align-items: flex-start; flex-direction: column; } }
@media print { body { background: #fff; } .page { max-width: none; padding: 0; } .filters, .hero-links { display: none; } .review-card { break-inside: avoid; } }
"""
