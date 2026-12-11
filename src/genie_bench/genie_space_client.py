"""Genie agent (Genie space) client for the bench, with the same ask/poll contract as GenieMcpClient.

Lets the bench grade one curated Genie agent through the Genie Conversation API, so the agent's
owner benchmarks the agent they own, while run.py, grading, drift and the report card stay
unchanged. Each completed answer is rendered as markdown (Genie's text, the result rows and the
SQL it ran) so the Correctness judge sees the numbers, and the Genie calls are recorded as child
spans of the question's MLflow trace for debugging.
"""

from __future__ import annotations

from typing import Any

from genie_client import ContractError, PollError, ProviderResponse, ProviderStatus

# Non-terminal Conversation API message states.
_RUNNING = {
    "SUBMITTED",
    "FILTERING_CONTEXT",
    "FETCHING_METADATA",
    "ASKING_AI",
    "PENDING_WAREHOUSE",
    "EXECUTING_QUERY",
    "IN_PROGRESS",
}
_FAILED = {"FAILED", "CANCELLED", "QUERY_RESULT_EXPIRED"}
MAX_RESULT_ROWS = 25


class GenieSpaceClient:
    """One-shot asks against one Genie agent; every question starts a fresh conversation."""

    def __init__(
        self, workspace: Any, space_id: str, *, mlflow_module: Any | None = None
    ) -> None:
        if not space_id:
            raise ValueError(
                "A Genie space_id is required for the genie_agent provider"
            )
        self._api = workspace.api_client
        self._host = workspace.config.host.rstrip("/")
        self._workspace_id = str(workspace.get_workspace_id())
        self.space_id = space_id
        self._mlflow = mlflow_module

    def _span(self, name: str):
        if self._mlflow is None:
            import contextlib

            return contextlib.nullcontext(None)
        return self._mlflow.start_span(name=name, span_type="TOOL")

    def ask(self, question: str) -> ProviderResponse:
        if not question:
            raise ContractError("Genie question must not be empty")
        with self._span("genie_agent.start_conversation") as span:
            body = self._api.do(
                "POST",
                f"/api/2.0/genie/spaces/{self.space_id}/start-conversation",
                body={"content": question},
            )
            conversation_id = body.get("conversation_id") or (
                body.get("conversation") or {}
            ).get("id")
            message_id = body.get("message_id") or (body.get("message") or {}).get("id")
            if span is not None:
                span.set_inputs({"space_id": self.space_id, "question": question})
                span.set_outputs(
                    {"conversation_id": conversation_id, "message_id": message_id}
                )
        if not conversation_id or not message_id:
            raise ContractError(
                "Genie start-conversation returned no conversation or message ID"
            )
        return ProviderResponse(
            conversation_id, message_id, ProviderStatus.IN_PROGRESS, None, (), None
        )

    def poll(self, conversation_id: str, response_id: str) -> ProviderResponse:
        base = f"/api/2.0/genie/spaces/{self.space_id}/conversations/{conversation_id}/messages/{response_id}"
        try:
            message = self._api.do("GET", base)
        except Exception as error:  # transport / 429 / 5xx: polling is idempotent
            raise PollError("POLL_HTTP", retryable=True) from error
        status = str(message.get("status") or "").upper()
        if status in _RUNNING or not status:
            return ProviderResponse(
                conversation_id, response_id, ProviderStatus.IN_PROGRESS, None, (), None
            )
        deep_link = f"{self._host}/genie/rooms/{self.space_id}/chats/{conversation_id}?o={self._workspace_id}"
        if status in _FAILED:
            error = message.get("error") or {}
            detail = error.get("error") or error.get("type") or status
            return ProviderResponse(
                conversation_id,
                response_id,
                ProviderStatus.FAILED,
                f"Genie failed: {detail}",
                (),
                deep_link,
            )
        with self._span("genie_agent.answer") as span:
            answer, sql_list, rows = self._render(base, message)
            if span is not None:
                span.set_inputs(
                    {"conversation_id": conversation_id, "message_id": response_id}
                )
                span.set_outputs({"answer": answer})
                span.set_attributes(
                    {"status": status, "sql": sql_list, "result_rows": rows}
                )
        # query_items stay empty on purpose: the bench's "internal data observed" flag is about
        # private sources in Genie One answers, and an agent's own tables are expected.
        return ProviderResponse(
            conversation_id,
            response_id,
            ProviderStatus.COMPLETED,
            answer,
            (),
            deep_link,
        )

    def _render(self, base: str, message: dict[str, Any]) -> tuple[str, list[str], int]:
        parts: list[str] = []
        sql_list: list[str] = []
        total_rows = 0
        for attachment in message.get("attachments") or []:
            text = (attachment.get("text") or {}).get("content")
            if text:
                parts.append(text.strip())
            query = attachment.get("query") or {}
            if query.get("query"):
                sql_list.append(query["query"])
                if query.get("description"):
                    parts.append(f"_{query['description'].strip()}_")
                table, n_rows = self._result_table(
                    base, attachment.get("attachment_id")
                )
                total_rows += n_rows
                if table:
                    parts.append(table)
                parts.append(f"```sql\n{query['query'].strip()}\n```")
        if not parts:
            parts.append(message.get("content") or "")
        return "\n\n".join(p for p in parts if p), sql_list, total_rows

    def _result_table(self, base: str, attachment_id: str | None) -> tuple[str, int]:
        if not attachment_id:
            return "", 0
        try:
            result = self._api.do(
                "GET", f"{base}/attachments/{attachment_id}/query-result"
            )
        except Exception:
            return "", 0
        statement = result.get("statement_response") or {}
        columns = [
            c.get("name", "")
            for c in (
                ((statement.get("manifest") or {}).get("schema") or {}).get("columns")
                or []
            )
        ]
        data = ((statement.get("result") or {}).get("data_array")) or []
        if not columns:
            return "", 0
        shown = data[:MAX_RESULT_ROWS]
        lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        for row in shown:
            lines.append(
                "| " + " | ".join("" if v is None else str(v) for v in row) + " |"
            )
        if len(data) > len(shown):
            lines.append(f"\n_{len(data) - len(shown)} more rows not shown_")
        return "**Result**\n\n" + "\n".join(lines), len(data)
