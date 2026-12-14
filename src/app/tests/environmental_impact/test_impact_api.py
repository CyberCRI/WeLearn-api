import unittest
from unittest.mock import MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError

from src.app.core.config import settings
from src.app.environmental_impact.domain.totals import (
    AccountImpactResult,
    ImpactQueryError,
    MetricTotal,
)
from src.app.environmental_impact.services import account_impact
from src.app.shared.domain.exceptions import AccessExpiredError
from src.app.shared.utils.dependencies import get_settings
from src.app.tests.environmental_impact.test_responses import metric, result_for
from src.app.user.infra.keycloak import (
    KeycloakConfigError,
    KeycloakTokenError,
    KeycloakUnavailableError,
    KeycloakUser,
)
from src.app.user.services import account
from src.main import app

BASE = f"{settings.API_V1_STR}/user"
URL = f"{BASE}/environmental-impact"
HEADERS = {"X-API-Key": "test", "Authorization": "Bearer test-token"}


@patch(
    "src.app.shared.infra.security.check_api_key_sync",
    new=MagicMock(return_value=True),
)
class AccountImpactApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.user_id = uuid4()
        self.keycloak_user = KeycloakUser(keycloak_id=uuid4())
        self.decode = self._patch(
            account, "decode_keycloak_token", return_value=self.keycloak_user
        )
        self.lookup = self._patch(
            account,
            "get_keycloak_user_and_session_sync",
            return_value=(self.user_id, None),
        )
        self.config = get_settings().model_copy(
            update={
                "ENVIRONMENTAL_IMPACT_ENABLED": True,
                "IMPACT_SOURCE_ENVIRONMENT": "approved-impact",
            }
        )
        self._patch(account_impact, "get_settings", return_value=self.config)
        self.database = self._patch(account_impact, "WL_SQL")
        self.engine = MagicMock(spec=Engine)
        self.database.return_value.engine = self.engine
        self.totals = self._patch(
            account_impact,
            "get_account_impact_totals_sync",
            return_value=result_for(metric(error=1), freshness="stale"),
        )

    def _patch(self, module, name, **kwargs):
        patcher = patch.object(module, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def assert_private(self, response):
        self.assertEqual(response.headers["cache-control"], "private, no-store")
        self.assertNotIn("set-cookie", response.headers)

    def assert_error(self, response, status_code, code):
        self.assertEqual(response.status_code, status_code, response.text)
        self.assertEqual(response.json()["detail"]["code"], code)
        self.assert_private(response)

    def test_account_owned_response_preserves_decimal_ranges_and_degraded_state(self):
        response = self.client.get(
            URL,
            headers={**HEADERS, "X-Session-Id": str(uuid4())},
            params={"user_id": str(uuid4()), "environment": "other-source"},
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assert_private(response)
        self.lookup.assert_called_once_with(self.keycloak_user.keycloak_id, None)
        self.totals.assert_called_once_with(
            self.engine, self.user_id, environment="approved-impact"
        )
        body = response.json()
        self.assertEqual(body["status"], "recorded_usage")
        self.assertEqual(body["freshness"], "stale")
        self.assertIs(body["partial"], True)
        self.assertEqual(
            body["totals"]["energy_kwh"]["bounds"],
            {"minimum": "1E-50", "maximum": "2E-50"},
        )
        self.assertEqual(body["totals"]["energy_kwh"]["unavailable_run_count"], 1)
        self.assertNotIn("has_unallocated_runs", body)
        self.assertNotIn("failure_code", body["coverage"])
        self.assertNotIn(str(self.user_id), response.text)

    def test_unavailable_and_successfully_empty_usage_remain_distinct(self):
        unavailable = AccountImpactResult(
            status="unavailable",
            coverage=None,
            totals=None,
            freshness="unavailable",
            sync_lag_seconds=None,
            has_unallocated_runs=None,
        )
        empty_metric = MetricTotal(
            bounds=None,
            contributing_run_count=0,
            missing_run_count=0,
            error_run_count=0,
            invalid_run_count=0,
        )
        for result in (unavailable, result_for(empty_metric)):
            with self.subTest(status=result.status):
                self.totals.return_value = result
                response = self.client.get(URL, headers=HEADERS)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["status"], result.status)
                self.assert_private(response)
                if result.totals is None:
                    self.assertIsNone(response.json()["totals"])
                else:
                    self.assertEqual(response.json()["totals"]["observed_run_count"], 0)
                    self.assertIsNone(response.json()["totals"]["energy_kwh"]["bounds"])

    def test_guests_remain_unauthorized_even_when_reporting_is_disabled(self):
        self.config.ENVIRONMENTAL_IMPACT_ENABLED = False
        for enabled in (False, True):
            with (
                self.subTest(guest_restrictions=enabled),
                patch.object(account.settings, "GUEST_RESTRICTIONS_ENABLED", enabled),
            ):
                response = self.client.get(
                    URL,
                    headers={"X-API-Key": "test", "X-Session-Id": str(uuid4())},
                )
                self.assert_error(response, 401, "ACCOUNT_REQUIRED")
        self.lookup.assert_not_called()
        self.database.assert_not_called()

    def test_invalid_or_unverifiable_bearer_never_reads_totals(self):
        for error, expected in (
            (KeycloakTokenError("expired"), 401),
            (KeycloakUnavailableError("unavailable"), 503),
            (KeycloakConfigError("not configured"), 503),
        ):
            with self.subTest(error=type(error).__name__):
                self.decode.side_effect = error
                response = self.client.get(URL, headers=HEADERS)
                self.assertEqual(response.status_code, expected)
                self.assert_private(response)
        self.lookup.assert_not_called()
        self.totals.assert_not_called()

    def test_expired_access_and_unlinked_account_are_not_empty_successes(self):
        with patch.object(
            account, "check_limited_access", side_effect=AccessExpiredError()
        ):
            response = self.client.get(URL, headers=HEADERS)
        self.assert_error(response, 403, "ACCESS_EXPIRED")
        self.lookup.assert_not_called()
        self.lookup.return_value = (None, None)

        response = self.client.get(URL, headers=HEADERS)

        self.assert_error(response, 404, "ACCOUNT_NOT_LINKED")
        self.totals.assert_not_called()

    def test_disabled_reporting_is_503_without_a_totals_query(self):
        self.config.ENVIRONMENTAL_IMPACT_ENABLED = False

        response = self.client.get(URL, headers=HEADERS)

        self.assert_error(response, 503, "ENVIRONMENTAL_IMPACT_DISABLED")
        self.database.assert_not_called()
        self.totals.assert_not_called()

    def test_query_failures_are_generic_503_not_unavailable_successes(self):
        for code in (
            "invalid_configuration",
            "schema_unavailable",
            "database_error",
            "invalid_persisted_data",
        ):
            with self.subTest(code=code):
                self.totals.side_effect = ImpactQueryError(code)
                response = self.client.get(URL, headers=HEADERS)
                self.assert_error(response, 503, "ENVIRONMENTAL_IMPACT_UNAVAILABLE")
                self.assertNotIn(code, response.text)

    def test_identity_database_failure_uses_existing_sanitized_503(self):
        self.lookup.side_effect = OperationalError(
            "private query", {}, RuntimeError("private credentials")
        )

        response = self.client.get(URL, headers=HEADERS)

        self.assert_error(response, 503, "DATABASE_UNAVAILABLE")
        self.assertNotIn("private credentials", response.text)
        self.totals.assert_not_called()

    def test_unexpected_failures_remain_private_generic_500_responses(self):
        self.totals.side_effect = RuntimeError("unexpected processing failure")

        response = self.client.get(URL, headers=HEADERS)

        self.assert_error(response, 500, "INTERNAL_ERROR")
        self.assertNotIn("unexpected processing failure", response.text)

    def test_api_key_is_still_required_before_account_or_totals_lookup(self):
        response = self.client.get(URL, headers={"Authorization": "Bearer test-token"})

        self.assertEqual(response.status_code, 403)
        self.assert_private(response)
        self.decode.assert_not_called()
        self.totals.assert_not_called()

    def test_private_policy_uses_matched_route_under_a_proxy_root_path(self):
        response = TestClient(app, root_path="/gateway").get(
            f"/gateway{URL}", headers=HEADERS
        )

        self.assertEqual(response.status_code, 200, response.text)
        self.assert_private(response)

    def test_cache_policy_does_not_change_other_routes(self):
        response = self.client.get(f"{BASE}/access", headers=HEADERS)

        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotIn("cache-control", response.headers)

    def test_openapi_declares_response_errors_and_no_client_identity_parameters(self):
        schema = app.openapi()
        operation = schema["paths"][URL]["get"]

        self.assertNotIn("parameters", operation)
        self.assertEqual(
            operation["responses"]["200"]["content"]["application/json"]["schema"],
            {"$ref": "#/components/schemas/AccountImpactResponse"},
        )
        self.assertTrue(
            {"401", "403", "404", "500", "503"} <= operation["responses"].keys()
        )
        bounds = schema["components"]["schemas"]["ImpactBounds"]["properties"]
        self.assertEqual(bounds["minimum"]["type"], "string")
        self.assertEqual(bounds["maximum"]["type"], "string")
