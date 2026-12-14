import unittest
from threading import get_ident
from unittest.mock import MagicMock, call, patch
from uuid import uuid4

from sqlalchemy.engine import Engine

from src.app.environmental_impact.domain.totals import (
    AccountImpactResult,
    ImpactQueryError,
)
from src.app.environmental_impact.services import account_impact
from src.app.shared.domain.exceptions import EnvironmentalImpactDisabledError
from src.app.shared.utils.dependencies import get_settings
from src.app.tests.environmental_impact.test_responses import metric, result_for


class AccountImpactAdapterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.user_id = uuid4()
        self.settings = get_settings().model_copy(
            update={
                "ENVIRONMENTAL_IMPACT_ENABLED": True,
                "IMPACT_SOURCE_ENVIRONMENT": "approved-impact",
                "ENV": "different-web-environment",
            }
        )
        self._patch("get_settings", return_value=self.settings)
        self.engine = MagicMock(spec=Engine)
        self.database = self._patch("WL_SQL")
        self.database.return_value.engine = self.engine
        self.totals = self._patch(
            "get_account_impact_totals_sync",
            return_value=result_for(metric(error=1), freshness="stale"),
        )
        self.logger = self._patch("logger")

    def _patch(self, name, **kwargs):
        patcher = patch.object(account_impact, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    async def read(self):
        return await account_impact.get_account_impact_response(self.user_id)

    async def test_disabled_reporting_neither_initializes_engine_nor_queries(self):
        self.settings.ENVIRONMENTAL_IMPACT_ENABLED = False

        with self.assertRaises(EnvironmentalImpactDisabledError):
            await self.read()

        self.database.assert_not_called()
        self.totals.assert_not_called()

    async def test_reuses_application_engine_and_only_the_explicit_environment(self):
        await self.read()
        await self.read()

        self.assertEqual(self.totals.call_count, 2)
        self.totals.assert_has_calls(
            [call(self.engine, self.user_id, environment="approved-impact")] * 2
        )
        self.engine.dispose.assert_not_called()

    async def test_engine_initialization_and_query_both_run_off_the_event_loop(self):
        event_loop_thread = get_ident()
        database = self.database.return_value
        result = self.totals.return_value

        def database_factory():
            self.assertNotEqual(get_ident(), event_loop_thread)
            return database

        def query(engine, user_id, *, environment):
            self.assertNotEqual(get_ident(), event_loop_thread)
            return result

        self.database.side_effect = database_factory
        self.totals.side_effect = query

        await self.read()

        self.database.assert_called_once_with()
        self.totals.assert_called_once_with(
            self.engine, self.user_id, environment="approved-impact"
        )

    async def test_projects_known_stale_partial_totals_without_global_fields(self):
        response = await self.read()
        payload = response.model_dump(mode="json")

        self.assertEqual(payload["status"], "recorded_usage")
        self.assertEqual(payload["freshness"], "stale")
        self.assertIs(payload["partial"], True)
        self.assertEqual(
            payload["totals"]["energy_kwh"]["bounds"],
            {"minimum": "1E-50", "maximum": "2E-50"},
        )
        self.assertNotIn("has_unallocated_runs", payload)
        self.assertNotIn("failure_code", payload["coverage"])

    async def test_uninitialized_source_remains_unavailable_not_empty_usage(self):
        self.totals.return_value = AccountImpactResult(
            status="unavailable",
            unavailable_reason="source_not_initialized",
            coverage=None,
            totals=None,
            freshness="unavailable",
            sync_lag_seconds=None,
            has_unallocated_runs=None,
        )

        response = await self.read()

        self.assertEqual(response.status, "unavailable")
        self.assertIsNone(response.totals)
        self.assertIsNone(response.partial)

    async def test_missing_source_after_bypassed_settings_validation_fails_explicitly(
        self,
    ):
        self.settings.IMPACT_SOURCE_ENVIRONMENT = None

        with self.assertRaises(ImpactQueryError) as ctx:
            await self.read()

        self.assertEqual(ctx.exception.code, "invalid_configuration")
        self.logger.error.assert_called_once_with(
            "impact_totals_query_failed code=invalid_configuration"
        )
        self.database.assert_not_called()
        self.totals.assert_not_called()

    async def test_query_errors_propagate_without_an_unavailable_or_zero_fallback(self):
        for code in (
            "invalid_configuration",
            "schema_unavailable",
            "database_error",
            "invalid_persisted_data",
        ):
            with self.subTest(code=code):
                error = ImpactQueryError(code)
                self.totals.side_effect = error

                with self.assertRaises(ImpactQueryError) as ctx:
                    await self.read()

                self.assertIs(ctx.exception, error)
