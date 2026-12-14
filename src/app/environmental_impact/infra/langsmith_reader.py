"""Read only scoped model-run facts; never fetch conversation content."""

import asyncio
import json
import math
import random
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from types import TracebackType
from typing import Literal, NoReturn, Self
from uuid import UUID

import httpx
from langsmith import APIConnectionError, APIResponseValidationError, APIStatusError
from langsmith._openapi_client import AsyncLangsmith, omit
from langsmith._openapi_client.pagination import AsyncItemsCursorPostPagination
from langsmith._openapi_client.types.run import Run
from langsmith._openapi_client.types.run_select_field import RunSelectField
from pydantic import AnyHttpUrl, SecretStr, TypeAdapter, ValidationError

from src.app.environmental_impact.domain.models import (
    ImpactReadWindow,
    ImpactRunInput,
    ImpactSource,
)
from src.app.shared.utils.logger import logger as utils_logger

logger = utils_logger(__name__)

ReadErrorCode = Literal[
    "invalid_configuration",
    "invalid_response",
    "scope_violation",
    "pagination_cycle",
    "authentication_error",
    "permission_denied",
    "query_rejected",
    "rate_limited",
    "source_unavailable",
]
_SELECTS: tuple[RunSelectField, ...] = (
    "ID",
    "PROJECT_ID",
    "TRACE_ID",
    "RUN_TYPE",
    "START_TIME",
    "END_TIME",
    "STATUS",
    "METADATA",
)
_METADATA_KEYS = (
    "ls_provider",
    "component",
    "agent",
    "operation",
    "prompt",
    "principal_kind",
    "welearn_user_id",
    "ecologits",
)
_MAX_START_SPAN = timedelta(days=400)
_MAX_ATTEMPTS = 3
_MAX_RETRY_DELAY = 60.0
_url = TypeAdapter(AnyHttpUrl)


class ImpactReadError(RuntimeError):
    """Safe to report without exposing response bodies, credentials or metadata."""

    def __init__(self, code: ReadErrorCode) -> None:
        self.code = code
        super().__init__(code)


def _fail(code: ReadErrorCode) -> NoReturn:
    logger.error("impact_reader_failed code=%s", code)
    raise ImpactReadError(code) from None


def _endpoint_origin(endpoint: str) -> str:
    try:
        url = _url.validate_python(endpoint)
    except ValidationError:
        _fail("invalid_configuration")
    if (
        len(endpoint) > 512
        or url.username is not None
        or url.password is not None
        or url.path not in (None, "/")
        or url.query is not None
        or url.fragment is not None
        or endpoint != endpoint.strip()
    ):
        _fail("invalid_configuration")
    return str(url).rstrip("/")


def _retry_delay(error: APIStatusError, attempt: int) -> float:
    delay = 2.0**attempt + random.uniform(0, 0.25)
    raw = error.response.headers.get("retry-after")
    if raw is None:
        return delay
    try:
        try:
            requested = float(raw)
        except ValueError:
            retry_at = parsedate_to_datetime(raw)
            if retry_at.tzinfo is None:
                raise ValueError("Retry date must be aware")
            requested = (retry_at - datetime.now(UTC)).total_seconds()
        if not math.isfinite(requested):
            raise ValueError("Retry delay must be finite")
    except (ValueError, TypeError, OverflowError):
        logger.warning("impact_reader_retry issue=invalid_retry_after")
        return delay
    return max(delay, requested)


class LangSmithImpactReader:
    """Own a read-only v2 SDK client, bound to one approved source configuration."""

    def __init__(
        self,
        *,
        source: ImpactSource,
        endpoint: str,
        api_key: SecretStr,
        workspace_id: UUID | None = None,
    ) -> None:
        origin = _endpoint_origin(endpoint)
        key = api_key.get_secret_value()
        if not key.strip() or key != key.strip():
            _fail("invalid_configuration")
        self.source = source
        self.endpoint = origin
        # The public facade does not expose retry/strict-parsing controls or
        # close its v2 HTTP client. Keep this SDK-specific boundary isolated here.
        self._client = AsyncLangsmith(
            base_url=origin,
            api_key=key,
            tenant_id=str(workspace_id) if workspace_id is not None else None,
            timeout=30,
            max_retries=0,
            http_client=httpx.AsyncClient(follow_redirects=False),
            _strict_response_validation=True,
        )

    async def __aenter__(self) -> Self:
        await self._client.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self._client.__aexit__(exc_type, exc, traceback)

    async def _page(
        self,
        *,
        window: ImpactReadWindow,
        started_from: datetime,
        started_before: datetime,
        cursor: str | None,
    ) -> AsyncItemsCursorPostPagination[Run]:
        query_filter = (
            f'and(gte(start_time,"{started_from.isoformat()}"),'
            f'lt(start_time,"{started_before.isoformat()}"),'
            f'gte(end_time,"{window.completed_from.isoformat()}"),'
            f'lt(end_time,"{window.completed_before.isoformat()}"))'
        )
        for attempt in range(_MAX_ATTEMPTS):
            try:
                return await self._client.runs.query(
                    project_ids=[str(self.source.project_id)],
                    min_start_time=started_from,
                    max_start_time=started_before,
                    run_type="LLM",
                    filter=query_filter,
                    selects=list(_SELECTS),
                    page_size=500,
                    cursor=cursor if cursor is not None else omit,
                )
            except APIConnectionError:
                code: ReadErrorCode = "source_unavailable"
                delay = 2.0**attempt + random.uniform(0, 0.25)
            except APIStatusError as error:
                if error.status_code == 401:
                    _fail("authentication_error")
                if error.status_code == 403:
                    _fail("permission_denied")
                if error.status_code not in (408, 409, 429) and error.status_code < 500:
                    _fail("query_rejected")
                code = (
                    "rate_limited" if error.status_code == 429 else "source_unavailable"
                )
                delay = _retry_delay(error, attempt)
                if error.response.headers.get("x-should-retry") == "false":
                    _fail(code)
            except (APIResponseValidationError, json.JSONDecodeError):
                _fail("invalid_response")
            if attempt == _MAX_ATTEMPTS - 1 or delay > _MAX_RETRY_DELAY:
                _fail(code)
            logger.warning("impact_reader_retry code=%s attempt=%s", code, attempt + 1)
            await asyncio.sleep(delay)
        _fail("source_unavailable")

    def _project(
        self,
        run: Run,
        window: ImpactReadWindow,
        started_from: datetime,
        started_before: datetime,
    ) -> ImpactRunInput:
        if run.status not in ("SUCCESS", "ERROR") or run.run_type != "LLM":
            _fail("invalid_response")
        metadata = run.metadata
        try:
            projected = ImpactRunInput.model_validate(
                {
                    "id": run.id,
                    "trace_id": run.trace_id,
                    "project_id": run.project_id,
                    "run_type": "llm",
                    "start_time": run.start_time,
                    "end_time": run.end_time,
                    "error": "model_error" if run.status == "ERROR" else None,
                    "metadata": {
                        key: metadata[key]
                        for key in _METADATA_KEYS
                        if metadata is not None and key in metadata
                    },
                }
            )
        except ValidationError:
            _fail("invalid_response")
        if (
            projected.project_id != self.source.project_id
            or not started_from <= projected.start_time < started_before
            or projected.end_time is None
            or projected.end_time < projected.start_time
            or not window.completed_from <= projected.end_time < window.completed_before
        ):
            _fail("scope_violation")
        return projected

    async def read_window(
        self, window: ImpactReadWindow
    ) -> AsyncIterator[ImpactRunInput]:
        """Yield every projected run, or raise; partial iteration is not success."""
        if window.completed_from < self.source.tracking_started_at:
            _fail("invalid_configuration")
        started_from = self.source.tracking_started_at
        while started_from < window.completed_before:
            started_before = min(
                started_from + _MAX_START_SPAN, window.completed_before
            )
            cursor: str | None = None
            seen_cursors: set[str] = set()
            while True:
                page = await self._page(
                    window=window,
                    started_from=started_from,
                    started_before=started_before,
                    cursor=cursor,
                )
                next_cursor = page.next_cursor
                if next_cursor and next_cursor in seen_cursors:
                    _fail("pagination_cycle")
                for run in page.items:
                    yield self._project(run, window, started_from, started_before)
                if not next_cursor:
                    break
                seen_cursors.add(next_cursor)
                cursor = next_cursor
            started_from = started_before
