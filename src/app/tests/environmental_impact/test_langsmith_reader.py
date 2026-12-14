import asyncio
import json
import unittest
from collections import deque
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from unittest.mock import AsyncMock, patch
from uuid import UUID, uuid4

import httpx
from pydantic import SecretStr, ValidationError

from src.app.environmental_impact.domain.models import ImpactReadWindow, ImpactSource
from src.app.environmental_impact.infra import langsmith_reader
from src.app.environmental_impact.infra.langsmith_reader import (
    ImpactReadError,
    LangSmithImpactReader,
)
from src.app.environmental_impact.services.normalization import normalize_impact_run


class LangSmithImpactReaderTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.source = ImpactSource(
            project_id=UUID("11111111-2222-4333-8444-555555555555"),
            environment="test",
            tracking_started_at=datetime(2026, 12, 1, tzinfo=UTC),
        )
        self.window = ImpactReadWindow(
            completed_from=datetime(2026, 12, 14, 12, tzinfo=UTC),
            completed_before=datetime(2026, 12, 14, 13, tzinfo=UTC),
        )
        self.responses: deque[httpx.Response | BaseException] = deque()
        self.requests: list[httpx.Request] = []
        self.http_clients: list[httpx.AsyncClient] = []
        logger_patch = patch.object(langsmith_reader, "logger")
        self.logger = logger_patch.start()
        self.addCleanup(logger_patch.stop)
        sleep_patch = patch.object(
            langsmith_reader.asyncio, "sleep", new_callable=AsyncMock
        )
        self.sleep = sleep_patch.start()
        self.addCleanup(sleep_patch.stop)
        jitter_patch = patch.object(langsmith_reader.random, "uniform", return_value=0)
        jitter_patch.start()
        self.addCleanup(jitter_patch.stop)
        self.reader = self.make_reader()
        await self.reader.__aenter__()

    def make_reader(self):
        async def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            self.assertTrue(self.responses, "Unexpected SDK request")
            response = self.responses.popleft()
            if isinstance(response, BaseException):
                raise response
            return response

        def http_client(**kwargs):
            client = httpx.AsyncClient(transport=httpx.MockTransport(handler), **kwargs)
            self.http_clients.append(client)
            return client

        with patch.object(langsmith_reader, "httpx", wraps=httpx) as mocked_httpx:
            mocked_httpx.AsyncClient.side_effect = http_client
            reader = LangSmithImpactReader(
                source=self.source,
                endpoint="https://langsmith.example.org",
                api_key=SecretStr("test-read-only-key"),
                workspace_id=UUID("aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"),
            )
        self.addAsyncCleanup(reader.__aexit__, None, None, None)
        return reader

    def model_run(self, **overrides):
        return {
            "id": str(uuid4()),
            "project_id": str(self.source.project_id),
            "trace_id": str(uuid4()),
            "run_type": "LLM",
            "status": "SUCCESS",
            "start_time": self.window.completed_from.isoformat(),
            "end_time": (self.window.completed_from + timedelta(seconds=1)).isoformat(),
            "metadata": {
                "ls_provider": "mistral",
                "component": "chat_agent",
                "principal_kind": "account",
                "welearn_user_id": "bbbbbbbb-cccc-4ddd-8eee-ffffffffffff",
                "ecologits": {
                    "energy": {"value": 0.000001, "unit": "kWh"},
                    "gwp": {"value": 0.0000001, "unit": "kgCO2eq"},
                    "wcf": {"value": 0.00001, "unit": "L"},
                },
            },
            **overrides,
        }

    def page(self, *runs, cursor=None):
        return httpx.Response(200, json={"items": list(runs), "next_cursor": cursor})

    async def collect(self):
        return [run async for run in self.reader.read_window(self.window)]

    async def test_complete_pagination_including_empty_intermediate_page(self):
        first, second = self.model_run(), self.model_run()
        self.responses.extend(
            [
                self.page(first, cursor="opaque-first"),
                self.page(cursor="opaque-second"),
                self.page(second),
            ]
        )
        result = await self.collect()
        self.assertEqual([str(run.id) for run in result], [first["id"], second["id"]])
        self.assertEqual(len(self.requests), 3)
        bodies = [json.loads(request.content) for request in self.requests]
        self.assertNotIn("cursor", bodies[0])
        self.assertEqual(bodies[1].pop("cursor"), "opaque-first")
        self.assertEqual(bodies[2].pop("cursor"), "opaque-second")
        self.assertEqual(bodies[0], bodies[1])
        self.assertEqual(bodies[0], bodies[2])
        body = bodies[0]
        self.assertEqual(body["project_ids"], [str(self.source.project_id)])
        self.assertEqual(body["run_type"], "LLM")
        self.assertEqual(body["page_size"], 500)
        self.assertEqual(
            set(body["selects"]),
            {
                "ID",
                "PROJECT_ID",
                "TRACE_ID",
                "RUN_TYPE",
                "START_TIME",
                "END_TIME",
                "STATUS",
                "METADATA",
            },
        )
        self.assertEqual(
            set(body),
            {
                "project_ids",
                "run_type",
                "page_size",
                "selects",
                "filter",
                "min_start_time",
                "max_start_time",
            },
        )
        self.assertEqual(
            datetime.fromisoformat(body["min_start_time"]),
            self.source.tracking_started_at,
        )
        self.assertEqual(
            datetime.fromisoformat(body["max_start_time"]), self.window.completed_before
        )
        self.assertIn(
            f'gte(end_time,"{self.window.completed_from.isoformat()}")', body["filter"]
        )
        self.assertIn(
            f'lt(end_time,"{self.window.completed_before.isoformat()}")', body["filter"]
        )
        for request in self.requests:
            self.assertEqual(
                str(request.url), "https://langsmith.example.org/api/v2/runs/query"
            )
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.headers["x-api-key"], "test-read-only-key")
        self.sleep.assert_not_awaited()

    async def test_projection_maps_status_and_excludes_private_source_fields(self):
        private = "private@example.org Bearer secret"
        run = self.model_run(
            status="ERROR",
            inputs={"prompt": private},
            outputs={"answer": private},
            error=private,
        )
        run["metadata"].update(
            owner_user_id=private, session_id=private, course_title=private
        )
        self.responses.append(self.page(run))
        projected = (await self.collect())[0]
        self.assertEqual(projected.run_type, "llm")
        self.assertEqual(projected.error, "model_error")
        self.assertNotIn(private, projected.model_dump_json())
        normalized = normalize_impact_run(projected, source=self.source)
        self.assertTrue(normalized.model_has_error)
        self.assertEqual(normalized.energy_kwh.status, "available")
        self.assertNotIn(private, normalized.model_dump_json())
        self.assertNotIn(private, str(self.logger.mock_calls))

    async def test_missing_attribution_and_estimates_are_not_filtered_out(self):
        self.responses.append(
            self.page(
                self.model_run(
                    metadata={"ls_provider": "mistral", "component": "chat_agent"}
                ),
                self.model_run(metadata=None),
            )
        )
        projected = await self.collect()
        self.assertEqual(len(projected), 2)
        normalized = normalize_impact_run(projected[0], source=self.source)
        self.assertEqual(normalized.attribution_status, "missing")
        self.assertEqual(normalized.energy_kwh.status, "missing")
        self.assertEqual(projected[1].metadata, {})

    async def test_start_partitions_keep_long_running_calls_and_half_open_boundaries(
        self,
    ):
        self.source = self.source.model_copy(
            update={
                "tracking_started_at": self.window.completed_before
                - timedelta(days=801)
            }
        )
        await self.reader.__aexit__(None, None, None)
        self.reader = self.make_reader()
        await self.reader.__aenter__()
        starts = [
            self.source.tracking_started_at,
            self.source.tracking_started_at + timedelta(days=400),
            self.source.tracking_started_at + timedelta(days=800),
        ]
        runs = [self.model_run(start_time=start.isoformat()) for start in starts]
        self.responses.extend(self.page(run) for run in runs)
        result = await self.collect()
        self.assertEqual([run.start_time for run in result], starts)
        self.assertEqual(len(self.requests), 3)
        for request, start in zip(self.requests, starts):
            body = json.loads(request.content)
            before = min(start + timedelta(days=400), self.window.completed_before)
            self.assertEqual(datetime.fromisoformat(body["min_start_time"]), start)
            self.assertEqual(datetime.fromisoformat(body["max_start_time"]), before)
            self.assertIn(f'gte(start_time,"{start.isoformat()}")', body["filter"])
            self.assertIn(f'lt(start_time,"{before.isoformat()}")', body["filter"])
        self.assertLess(result[0].start_time, self.window.completed_from)

    async def test_transient_failures_retry_only_the_same_page(self):
        first, second = self.model_run(), self.model_run()
        self.responses.extend(
            [
                self.page(first, cursor="next-page"),
                httpx.Response(503, json={"error": "private-response"}),
                httpx.Response(
                    429,
                    headers={"Retry-After": "3"},
                    json={"error": "private-response"},
                ),
                self.page(second),
            ]
        )
        result = await self.collect()
        self.assertEqual(len(result), 2)
        self.assertEqual(len(self.requests), 4)
        bodies = [json.loads(request.content) for request in self.requests[1:]]
        self.assertTrue(all(body["cursor"] == "next-page" for body in bodies))
        self.assertEqual(self.sleep.await_args_list[0].args, (1.0,))
        self.assertEqual(self.sleep.await_args_list[1].args, (3.0,))
        self.assertNotIn("private-response", str(self.logger.mock_calls))

    async def test_transport_timeouts_and_connection_failures_are_retried(self):
        for error_type in (httpx.ReadTimeout, httpx.ConnectError):
            with self.subTest(error=error_type):
                self.requests.clear()
                self.sleep.reset_mock()
                self.responses.extend(
                    [error_type("private-connection-error"), self.page()]
                )
                self.assertEqual(await self.collect(), [])
                self.assertEqual(len(self.requests), 2)
                self.sleep.assert_awaited_once_with(1.0)
        self.assertNotIn("private-connection-error", str(self.logger.mock_calls))

    async def test_retry_after_http_date_is_respected(self):
        now = datetime(2026, 12, 14, 13, tzinfo=UTC)
        self.responses.extend(
            [
                httpx.Response(
                    429,
                    headers={
                        "Retry-After": format_datetime(
                            now + timedelta(seconds=7), usegmt=True
                        )
                    },
                ),
                self.page(),
            ]
        )
        with patch.object(langsmith_reader, "datetime", wraps=datetime) as clock:
            clock.now.return_value = now
            self.assertEqual(await self.collect(), [])
        self.sleep.assert_awaited_once_with(7.0)

    async def test_long_retry_after_and_explicit_no_retry_fail_without_retrying_early(
        self,
    ):
        for status, headers, code in (
            (429, {"Retry-After": "61"}, "rate_limited"),
            (503, {"x-should-retry": "false"}, "source_unavailable"),
        ):
            with self.subTest(status=status):
                self.requests.clear()
                self.responses.append(httpx.Response(status, headers=headers))
                with self.assertRaises(ImpactReadError) as raised:
                    await self.collect()
                self.assertEqual(raised.exception.code, code)
                self.assertEqual(len(self.requests), 1)
        self.sleep.assert_not_awaited()

    async def test_bad_retry_after_is_logged_without_leaking_and_backoff_is_bounded(
        self,
    ):
        for header in ("private@example.org", "NaN", "Infinity"):
            with self.subTest(header=header):
                self.requests.clear()
                self.sleep.reset_mock()
                self.responses.extend(
                    [httpx.Response(429, headers={"Retry-After": header}), self.page()]
                )
                self.assertEqual(await self.collect(), [])
                self.sleep.assert_awaited_once_with(1.0)
                self.logger.warning.assert_any_call(
                    "impact_reader_retry issue=invalid_retry_after"
                )
                self.assertNotIn(header, str(self.logger.mock_calls))

    async def test_retry_exhaustion_is_an_error_not_an_empty_success(self):
        self.responses.extend(
            httpx.Response(503, text="private-response") for _ in range(3)
        )
        with self.assertRaises(ImpactReadError) as raised:
            await self.collect()
        self.assertEqual(raised.exception.code, "source_unavailable")
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(
            [call.args for call in self.sleep.await_args_list], [(1.0,), (2.0,)]
        )
        self.assertNotIn("private-response", str(raised.exception))

    async def test_permanent_failures_and_redirects_are_not_retried(self):
        for status, code in (
            (400, "query_rejected"),
            (401, "authentication_error"),
            (403, "permission_denied"),
            (404, "query_rejected"),
            (422, "query_rejected"),
            (307, "query_rejected"),
        ):
            with self.subTest(status=status):
                self.requests.clear()
                self.responses.append(
                    httpx.Response(
                        status,
                        headers={"Location": "https://other.example.org"},
                        text="private-response",
                    )
                )
                with self.assertRaises(ImpactReadError) as raised:
                    await self.collect()
                self.assertEqual(raised.exception.code, code)
                self.assertEqual(len(self.requests), 1)
                self.assertNotIn("private-response", str(raised.exception))
        self.sleep.assert_not_awaited()

    async def test_failure_after_an_earlier_page_is_not_swallowed(self):
        self.responses.extend(
            [
                self.page(self.model_run(), cursor="private-cursor"),
                httpx.Response(401, text="private-response"),
            ]
        )
        stream = self.reader.read_window(self.window)
        await anext(stream)
        with self.assertRaises(ImpactReadError) as raised:
            await anext(stream)
        self.assertEqual(raised.exception.code, "authentication_error")
        self.assertNotIn("private-cursor", str(self.logger.mock_calls))

    async def test_malformed_pages_and_runs_fail_explicitly(self):
        for response in (
            httpx.Response(200, text="not JSON"),
            httpx.Response(200, json={"unexpected": []}),
            httpx.Response(200, json={"items": "not-a-list"}),
            self.page(self.model_run(status=None)),
            self.page(self.model_run(status="PENDING")),
            self.page(self.model_run(run_type="CHAIN")),
            self.page(self.model_run(id="private-id")),
            self.page(self.model_run(start_time="2026-12-14T12:00:00")),
            self.page(self.model_run(metadata=["invalid"])),
        ):
            with self.subTest(response=response):
                self.responses.append(response)
                with self.assertRaises(ImpactReadError) as raised:
                    await self.collect()
                self.assertEqual(raised.exception.code, "invalid_response")
        self.assertNotIn("private-id", str(self.logger.mock_calls))
        self.sleep.assert_not_awaited()

    async def test_out_of_scope_responses_fail_instead_of_silently_disappearing(self):
        for fields in (
            {"project_id": str(uuid4())},
            {"end_time": None},
            {
                "start_time": (
                    self.source.tracking_started_at - timedelta(seconds=1)
                ).isoformat()
            },
            {"end_time": self.window.completed_before.isoformat()},
            {
                "start_time": self.source.tracking_started_at.isoformat(),
                "end_time": (
                    self.window.completed_from - timedelta(seconds=1)
                ).isoformat(),
            },
            {
                "start_time": (
                    self.window.completed_from + timedelta(seconds=2)
                ).isoformat()
            },
        ):
            with self.subTest(fields=fields):
                self.responses.append(self.page(self.model_run(**fields)))
                with self.assertRaises(ImpactReadError) as raised:
                    await self.collect()
                self.assertEqual(raised.exception.code, "scope_violation")
        self.responses.append(
            self.page(
                self.model_run(
                    start_time=self.source.tracking_started_at.isoformat(),
                    end_time=self.window.completed_from.isoformat(),
                )
            )
        )
        self.assertEqual(len(await self.collect()), 1)

    async def test_repeated_cursors_fail_without_an_infinite_loop(self):
        self.responses.extend(
            [self.page(cursor="repeated"), self.page(cursor="repeated")]
        )
        with self.assertRaises(ImpactReadError) as raised:
            await self.collect()
        self.assertEqual(raised.exception.code, "pagination_cycle")
        self.assertEqual(len(self.requests), 2)

    async def test_configuration_windows_cancellation_and_client_cleanup(self):
        for endpoint, key in (
            ("https://user:private@example.org", "test-key"),
            ("https://example.org?token=private", "test-key"),
            ("https://example.org/path", "test-key"),
            ("not-a-url", "test-key"),
            ("https://example.org", " "),
        ):
            with self.subTest(endpoint=endpoint):
                with self.assertRaises(ImpactReadError) as raised:
                    LangSmithImpactReader(
                        source=self.source, endpoint=endpoint, api_key=SecretStr(key)
                    )
                self.assertEqual(raised.exception.code, "invalid_configuration")
                self.assertNotIn("private", str(raised.exception))
        for start, end in (
            (self.window.completed_from, self.window.completed_from),
            (self.window.completed_before, self.window.completed_from),
            (datetime(2026, 12, 14), self.window.completed_before),
        ):
            with self.subTest(start=start), self.assertRaises(ValidationError):
                ImpactReadWindow(completed_from=start, completed_before=end)
        window = ImpactReadWindow(
            completed_from=self.source.tracking_started_at - timedelta(seconds=1),
            completed_before=self.window.completed_before,
        )
        with self.assertRaises(ImpactReadError) as raised:
            _ = [run async for run in self.reader.read_window(window)]
        self.assertEqual(raised.exception.code, "invalid_configuration")
        self.assertEqual(self.requests, [])
        self.responses.append(asyncio.CancelledError())
        with self.assertRaises(asyncio.CancelledError):
            await self.collect()
        await self.reader.__aexit__(None, None, None)
        self.assertTrue(all(client.is_closed for client in self.http_clients))
