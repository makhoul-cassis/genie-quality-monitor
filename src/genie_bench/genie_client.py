"""Genie One MCP client for the quality & drift bench.

Asks and polls Genie One over its MCP service (system.ai.genie_one_mcp) and classifies
the sources observed in a response.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from urllib.parse import urlparse

import requests

POLL_INTERVAL_SECONDS = 5
POLL_TIMEOUT_SECONDS = 600


MCP_SERVICE = "system.ai.genie_one_mcp"

MCP_ASK_TOOL = "genie_ask"

MCP_POLL_TOOL = "genie_poll_response"

MAX_REQUEST_CHARACTERS = 32_000

_MARKDOWN_LINK = re.compile(r"\[([^\]]+)]\((https?://[^\s)]+)\)")

_UC_RELATION = re.compile(
    r"(?i)\b(?:from|join)\s+"
    r"((?:\x60[^\x60]+\x60|[A-Za-z_][\w$]*)(?:\.(?:\x60[^\x60]+\x60|[A-Za-z_][\w$]*)){2})"
)

_PUBLIC_HOSTS = {
    "databricks.com",
    "docs.databricks.com",
    "learn.microsoft.com",
    "spark.apache.org",
    "www.databricks.com",
}

# Hosts of your organization's private systems (wiki, chat, ticketing). A Genie answer that
# links to one counts as "internal data observed". Empty by default; add your own.
_PRIVATE_HOSTS: frozenset[str] = frozenset()


class ContractError(ValueError):
    """The MCP response did not match the fields this capture path understands."""


class PreSubmissionError(RuntimeError):
    """The ask failed before it could be sent."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class SubmissionUnknownError(RuntimeError):
    """The ask may have reached Genie; do not retry it within the same run."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class PollError(RuntimeError):
    """A sanitized polling failure."""

    def __init__(self, code: str, *, retryable: bool) -> None:
        super().__init__(code)
        self.code = code
        self.retryable = retryable


class ProviderStatus(StrEnum):
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    INCOMPLETE = "incomplete"
    FAILED = "failed"
    UNKNOWN = "unknown"

    @property
    def is_terminal(self) -> bool:
        return self in {self.COMPLETED, self.INCOMPLETE, self.FAILED}


class SourceKind(StrEnum):
    WEB_URL = "WEB_URL"
    UC_RELATION = "UC_RELATION"
    GENIE_CONVERSATION = "GENIE_CONVERSATION"
    QUERY = "QUERY"


class AvailabilityClass(StrEnum):
    PUBLIC = "PUBLIC"
    PRIVATE = "PRIVATE"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class QueryItem:
    item_id: str
    sql: str | None


@dataclass(frozen=True)
class ProviderResponse:
    conversation_id: str
    response_id: str
    status: ProviderStatus
    final_answer: str | None
    query_items: tuple[QueryItem, ...]
    deep_link: str | None


@dataclass(frozen=True)
class ObservedSource:
    ordinal: int
    reference: str
    title: str | None
    source_kind: SourceKind
    availability_class: AvailabilityClass
    extraction_method: str
    reason_code: str


@dataclass(frozen=True)
class ProvenanceResult:
    observed_sources: tuple[ObservedSource, ...]
    internal_sources_observed: bool


def parse_provider_response(envelope: Mapping[str, Any]) -> ProviderResponse:
    if envelope.get("jsonrpc") != "2.0":
        raise ContractError("Genie MCP response has an invalid JSON-RPC version")
    if envelope.get("error") is not None:
        raise ContractError("Genie MCP returned a JSON-RPC error")
    result = envelope.get("result")
    if not isinstance(result, Mapping) or result.get("isError") is True:
        raise ContractError("Genie MCP returned an error or missing result")
    structured = result.get("structuredContent")
    if not isinstance(structured, Mapping):
        raise ContractError("Genie MCP response is missing structuredContent")
    try:
        status = ProviderStatus(_required_string(structured, "status"))
    except ValueError as error:
        raise ContractError("Genie MCP returned an unknown status") from error
    return ProviderResponse(
        conversation_id=_required_string(structured, "conversation_id"),
        response_id=_required_string(structured, "response_id"),
        status=status,
        final_answer=_optional_string(structured, "final_answer"),
        query_items=_parse_query_items(structured.get("query_items")),
        deep_link=_optional_string(structured, "deep_link"),
    )


class GenieMcpClient:
    """One-shot Genie asks with explicit polling; no retry of an uncertain ask."""

    @classmethod
    def from_workspace_client(
        cls,
        workspace: Any,
        *,
        expected_principal_id: str,
        expected_workspace_id: str,
        session: Any | None = None,
        timeout_seconds: float = 60,
    ) -> GenieMcpClient:
        caller = workspace.current_user.me()
        workspace_id = str(workspace.get_workspace_id())
        if caller.active is False or caller.id != expected_principal_id:
            raise ContractError("Genie credential has an unexpected principal")
        if workspace_id != expected_workspace_id:
            raise ContractError("Genie credential has an unexpected workspace")
        return cls(
            workspace.config.host,
            workspace.config.authenticate,
            principal_id=caller.id,
            workspace_id=workspace_id,
            session=session,
            timeout_seconds=timeout_seconds,
        )

    def __init__(
        self,
        workspace_host: str,
        auth_headers: Callable[[], Mapping[str, str]],
        *,
        principal_id: str,
        workspace_id: str,
        session: Any | None = None,
        timeout_seconds: float = 60,
    ) -> None:
        parsed = urlparse(workspace_host)
        if (
            parsed.scheme != "https"
            or not parsed.netloc
            or parsed.path not in {"", "/"}
        ):
            raise ValueError("Genie workspace host must be an HTTPS origin")
        if not principal_id or not workspace_id or timeout_seconds <= 0:
            raise ValueError("Genie identity and a positive timeout are required")
        self._url = (
            f"{workspace_host.rstrip('/')}/ai-gateway/mcp-services/{MCP_SERVICE}"
        )
        self._auth_headers = auth_headers
        self._session = requests.Session() if session is None else session
        self._timeout_seconds = timeout_seconds
        self.principal_id = principal_id
        self.workspace_id = workspace_id

    def ask(self, question: str) -> ProviderResponse:
        if not question:
            raise ContractError("Genie question must not be empty")
        return self._call(MCP_ASK_TOOL, {"question": question}, submission=True)

    def poll(self, conversation_id: str, response_id: str) -> ProviderResponse:
        if not conversation_id or not response_id:
            raise ContractError("Genie polling requires conversation and response IDs")
        return self._call(
            MCP_POLL_TOOL,
            {"conversation_id": conversation_id, "response_id": response_id},
            submission=False,
        )

    def _call(
        self,
        tool_name: str,
        arguments: Mapping[str, str],
        *,
        submission: bool,
    ) -> ProviderResponse:
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": dict(arguments)},
        }
        try:
            headers = dict(self._auth_headers())
        except Exception as error:
            if submission:
                raise PreSubmissionError("ASK_AUTH") from error
            raise PollError("POLL_AUTH", retryable=False) from error
        try:
            response = self._session.post(
                self._url,
                headers={
                    **headers,
                    "Accept": "application/json, text/event-stream",
                    "Content-Type": "application/json",
                },
                json=request,
                timeout=self._timeout_seconds,
                allow_redirects=False,
            )
        except requests.RequestException as error:
            if submission:
                raise SubmissionUnknownError("ASK_TRANSPORT") from error
            raise PollError("POLL_TRANSPORT", retryable=True) from error
        if response.status_code != 200:
            if submission:
                raise SubmissionUnknownError("ASK_HTTP")
            retryable = response.status_code == 429 or response.status_code >= 500
            raise PollError(f"POLL_HTTP_{response.status_code}", retryable=retryable)
        try:
            envelope = response.json()
        except (TypeError, ValueError) as error:
            if submission:
                raise SubmissionUnknownError("ASK_INVALID_JSON") from error
            raise PollError("POLL_INVALID_JSON", retryable=False) from error
        if not isinstance(envelope, Mapping):
            if submission:
                raise SubmissionUnknownError("ASK_INVALID_ENVELOPE")
            raise PollError("POLL_INVALID_ENVELOPE", retryable=False)
        try:
            return parse_provider_response(envelope)
        except ContractError as error:
            if submission:
                raise SubmissionUnknownError("ASK_INVALID_RESPONSE") from error
            # Polling is idempotent, and Genie can transiently return an incomplete
            # structured payload while the response is still being assembled.
            raise PollError("POLL_INVALID_RESPONSE", retryable=True) from error


def extract_provenance(
    response: ProviderResponse, execution_host: str
) -> ProvenanceResult:
    """Classify only sources actually observed in the response, never inferred source use."""
    discovered: list[ObservedSource] = []
    seen: set[tuple[SourceKind, str]] = set()

    def add(
        reference: str,
        *,
        title: str | None,
        source_kind: SourceKind,
        availability: AvailabilityClass,
        method: str,
        reason: str,
    ) -> None:
        key = (source_kind, reference)
        if key in seen:
            return
        seen.add(key)
        discovered.append(
            ObservedSource(
                ordinal=len(discovered) + 1,
                reference=reference,
                title=title,
                source_kind=source_kind,
                availability_class=availability,
                extraction_method=method,
                reason_code=reason,
            )
        )

    for item in response.query_items:
        add(
            item.item_id,
            title=None,
            source_kind=SourceKind.QUERY,
            availability=AvailabilityClass.PRIVATE,
            method="query-item",
            reason="QUERY_EXECUTED_IN_EVALUATION_WORKSPACE",
        )
        if item.sql:
            for match in _UC_RELATION.finditer(item.sql):
                add(
                    match.group(1).replace(chr(96), ""),
                    title=None,
                    source_kind=SourceKind.UC_RELATION,
                    availability=AvailabilityClass.PRIVATE,
                    method="sql-relation",
                    reason="RELATION_QUERIED_IN_EVALUATION_WORKSPACE",
                )
    if response.final_answer:
        for title, url in _MARKDOWN_LINK.findall(response.final_answer):
            source_kind, availability, reason = _classify_url(url, execution_host)
            add(
                url,
                title=title,
                source_kind=source_kind,
                availability=availability,
                method="markdown-link",
                reason=reason,
            )

    sources = tuple(discovered)
    return ProvenanceResult(
        observed_sources=sources,
        internal_sources_observed=any(
            source.availability_class is AvailabilityClass.PRIVATE
            for source in sources
        ),
    )


def _required_string(payload: Mapping[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value:
        raise ContractError(f"Genie MCP response has invalid {field}")
    return value


def _optional_string(payload: Mapping[str, Any], field: str) -> str | None:
    value = payload.get(field)
    if value is not None and not isinstance(value, str):
        raise ContractError(f"Genie MCP response has invalid {field}")
    return value


def _parse_query_items(value: Any) -> tuple[QueryItem, ...]:
    if value is None:
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ContractError("Genie MCP response has invalid query_items")
    parsed: list[QueryItem] = []
    seen: set[str] = set()
    for raw_item in value:
        if not isinstance(raw_item, Mapping):
            raise ContractError("Genie MCP response has invalid query item")
        item_id = _required_string(raw_item, "item_id")
        if item_id in seen:
            raise ContractError("Genie MCP response has duplicate query item")
        seen.add(item_id)
        parsed.append(QueryItem(item_id, _optional_string(raw_item, "sql")))
    return tuple(parsed)


def _classify_url(
    url: str, execution_host: str
) -> tuple[SourceKind, AvailabilityClass, str]:
    host = (urlparse(url).hostname or "").lower()
    execution_hostname = (urlparse(execution_host).hostname or "").lower()
    if host == execution_hostname:
        path = urlparse(url).path.lower()
        kind = (
            SourceKind.GENIE_CONVERSATION
            if "conversation" in path
            else SourceKind.WEB_URL
        )
        return kind, AvailabilityClass.PRIVATE, "EVALUATION_WORKSPACE_URL"
    if host in _PRIVATE_HOSTS:
        return (
            SourceKind.WEB_URL,
            AvailabilityClass.PRIVATE,
            "PRIVATE_HOST",
        )
    if host in _PUBLIC_HOSTS:
        return SourceKind.WEB_URL, AvailabilityClass.PUBLIC, "PUBLIC_HOST_ALLOWLIST"
    if host.endswith(
        (".azuredatabricks.net", ".cloud.databricks.com", ".gcp.databricks.com")
    ):
        return (
            SourceKind.WEB_URL,
            AvailabilityClass.UNKNOWN,
            "OTHER_WORKSPACE_ACCESS_UNVERIFIED",
        )
    return SourceKind.WEB_URL, AvailabilityClass.UNKNOWN, "UNRECOGNIZED_WEB_HOST"


def poll_genie(
    genie: Any,
    response: ProviderResponse,
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> ProviderResponse:
    conversation_id, response_id = response.conversation_id, response.response_id
    deadline = monotonic() + POLL_TIMEOUT_SECONDS
    while not response.status.is_terminal:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Genie polling timed out")
        sleep(min(POLL_INTERVAL_SECONDS, remaining))
        try:
            response = genie.poll(conversation_id, response_id)
        except PollError as error:
            if error.retryable:
                continue
            raise
        if (
            response.conversation_id != conversation_id
            or response.response_id != response_id
        ):
            raise RuntimeError("Genie response IDs changed during polling")
    return response
