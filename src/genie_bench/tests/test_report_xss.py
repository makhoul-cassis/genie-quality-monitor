"""Regression tests: Genie answers render inert in the report card, whatever HTML or markdown they hold."""

from __future__ import annotations

import pytest
from _report_style import render_markdown

PAYLOADS = [
    "<script>alert(1)</script>",
    "<iframe src='https://evil.example'></iframe>",
    "<img src=x onerror=alert(1)>",
    "[click](javascript:alert(1))",
    "[ref][x]\n\n[x]: javascript:alert(1)",
    "<javascript:alert(1)>",
    "![x](https://evil.example/x.png)",
    "| a |\n|---|\n| <script>alert(1)</script> |",
    '[t](https://ok.example "x\\" onmouseover=\\"alert(1)")',
]


@pytest.mark.parametrize("preserve_line_breaks", [False, True])
@pytest.mark.parametrize("payload", PAYLOADS)
def test_untrusted_markdown_renders_inert(payload: str, preserve_line_breaks: bool) -> None:
    html = render_markdown(payload, preserve_line_breaks=preserve_line_breaks).lower()
    for tag in ("<script", "<iframe", "<img"):
        assert tag not in html
    assert 'href="javascript' not in html
    assert 'src="https://evil' not in html
    assert 'onmouseover="' not in html
    assert 'onerror="' not in html
