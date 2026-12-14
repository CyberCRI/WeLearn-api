import time
import unittest
from collections.abc import Iterator
from datetime import datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from src.app.core.config import settings
from src.app.environmental_impact.domain.synchronization import (
    ImpactSyncError,
    SyncOptions,
)
from src.app.environmental_impact.domain.totals import (
    AccountImpactResult,
    ImpactQueryError,
    MetricTotal,
)
from src.app.environmental_impact.infra.langsmith_reader import ImpactReadError
from src.app.environmental_impact.services import account_impact
from src.app.environmental_impact.services import totals as totals_service
from src.app.shared.domain.exceptions import AccessExpiredError
from src.app.shared.utils.dependencies import get_settings
from src.app.tests.environmental_impact.test_responses import metric, result_for
from src.app.tests.environmental_impact.test_synchronization import (
    NOW,
    SOURCE,
    USER,
    FixtureReader,
    model_run,
    rows,
    sync,
)
from src.app.tests.user.test_keycloak import (
    CLIENT_ID,
    KEYCLOAK_REALM,
    KEYCLOAK_URL,
    OTHER_PRIVATE_KEY,
    PRIVATE_KEY,
    make_token,
)
from src.app.user.infra import keycloak, queries
from src.app.user.infra.keycloak import (
    KeycloakConfigError,
    KeycloakTokenError,
    KeycloakUnavailableError,
    KeycloakUser,
)
from src.app.user.services import account, limited_access
from src.main import app

BASE = f"{settings.API_V1_STR}/user"
URL = f"{BASE}/environmental-impact"
HEADERS = {"X-API-Key": "test", "Authorization": "Bearer test-token"}
OTHER_USER, GUEST_USER = uuid4(), uuid4()
ACCOUNT_SUBJECT, OTHER_SUBJECT = uuid4(), uuid4()
OTHER_SESSION, GUEST_SESSION = uuid4(), uuid4()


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


@pytest.fixture
def impact_api_engine(database_engine: Engine) -> Iterator[Engine]:
    with database_engine.begin() as connection:
        connection.execute(
            sa.text(
                "ALTER TABLE user_related.inferred_user "
                "ADD COLUMN keycloak_id UUID UNIQUE"
            )
        )
        connection.execute(
            sa.text(
                "UPDATE user_related.inferred_user SET keycloak_id = :subject "
                "WHERE id = :id"
            ),
            {"id": USER, "subject": ACCOUNT_SUBJECT},
        )
        connection.execute(
            sa.text(
                "INSERT INTO user_related.inferred_user (id, keycloak_id) "
                "VALUES (:id, :subject)"
            ),
            [
                {"id": OTHER_USER, "subject": OTHER_SUBJECT},
                {"id": GUEST_USER, "subject": None},
            ],
        )
        connection.execute(
            sa.text(
                "CREATE TABLE user_related.session ("
                "id UUID PRIMARY KEY, inferred_user_id UUID NOT NULL "
                "REFERENCES user_related.inferred_user(id), end_at TIMESTAMP NOT NULL)"
            )
        )
        connection.execute(
            sa.text("INSERT INTO user_related.session VALUES (:id, :user, :end_at)"),
            [
                {
                    "id": session_id,
                    "user": user_id,
                    "end_at": datetime.now() + timedelta(hours=1),
                }
                for session_id, user_id in (
                    (OTHER_SESSION, OTHER_USER),
                    (GUEST_SESSION, GUEST_USER),
                )
            ],
        )
    # Production web requests use psycopg2; the ingestion fixture uses psycopg 3.
    engine = sa.create_engine(
        database_engine.url.set(drivername="postgresql+psycopg2"),
        hide_parameters=True,
    )
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def impact_api_clock(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    clock = MagicMock(wraps=datetime)
    clock.now.return_value = NOW
    monkeypatch.setattr(totals_service, "datetime", clock)
    return clock


@pytest.fixture
def impact_api_client(
    impact_api_engine: Engine,
    impact_api_clock: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[TestClient]:
    configuration = get_settings().model_copy(
        update={
            "ENVIRONMENTAL_IMPACT_ENABLED": True,
            "IMPACT_SOURCE_ENVIRONMENT": SOURCE.environment,
            "KEYCLOAK_URL": KEYCLOAK_URL,
            "KEYCLOAK_REALM": KEYCLOAK_REALM,
            "KEYCLOAK_CLIENT_ID": CLIENT_ID,
            "KEYCLOAK_AUDIENCE": None,
        }
    )
    for module in (keycloak, account, limited_access):
        monkeypatch.setattr(module, "settings", configuration)
    monkeypatch.setattr(account_impact, "get_settings", lambda: configuration)
    monkeypatch.setattr(
        account_impact, "WL_SQL", lambda: SimpleNamespace(engine=impact_api_engine)
    )
    monkeypatch.setattr(queries, "session_maker", sessionmaker(impact_api_engine))
    monkeypatch.setattr(
        keycloak,
        "get_jwks_client",
        lambda issuer: SimpleNamespace(
            get_signing_key_from_jwt=lambda token: SimpleNamespace(
                key=PRIVATE_KEY.public_key()
            )
        ),
    )
    monkeypatch.setattr(
        "src.app.shared.infra.security.check_api_key_sync", lambda api_key: True
    )
    client = TestClient(
        app,
        headers={
            "X-API-Key": "test",
            "Authorization": f"Bearer {make_token(sub=str(ACCOUNT_SUBJECT))}",
        },
    )
    try:
        yield client
    finally:
        client.close()


def test_http_totals_isolate_accounts_sources_and_guest_history(
    database_engine, impact_api_client
):
    first = model_run()
    point = model_run(
        metadata={
            **first.metadata,
            "ecologits": {
                "energy": {"value": Decimal("0.2"), "unit": "kWh"},
                "gwp": {"value": -1, "unit": "kgCO2eq"},
            },
        }
    )
    other = model_run(metadata={**first.metadata, "welearn_user_id": str(OTHER_USER)})
    guest_history = model_run(metadata={**first.metadata, "principal_kind": "guest"})
    missing = model_run(metadata={**first.metadata, "ecologits": {}})
    failed = model_run(
        metadata={**first.metadata, "ecologits": {"error": "model_not_registered"}}
    )
    unallocated = model_run(
        metadata={"ls_provider": "mistral", "component": "chat_agent"}
    )
    sync(
        database_engine,
        FixtureReader(
            [first, point, other, guest_history, missing, failed, unallocated]
        ),
    )
    other_source = SOURCE.model_copy(
        update={"environment": "other", "project_id": uuid4()}
    )
    sync(
        database_engine,
        FixtureReader(
            [model_run(project_id=other_source.project_id)], source=other_source
        ),
    )

    response = impact_api_client.get(
        URL,
        headers={
            "X-Session-Id": str(OTHER_SESSION),
            "Cookie": f"x-session-id={GUEST_SESSION}",
        },
        params={"user_id": str(OTHER_USER), "environment": "other"},
    )

    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "private, no-store"
    assert "set-cookie" not in response.headers
    body = response.json()
    assert body["status"] == "recorded_usage"
    assert body["partial"] is True and body["freshness"] == "fresh"
    assert body["totals"]["observed_run_count"] == 4
    assert body["totals"]["energy_kwh"] == {
        "bounds": {
            "minimum": "0.20000000000000000000000000000000000000000000000001",
            "maximum": "0.20000000000000000000000000000000000000000000000002",
        },
        "contributing_run_count": 2,
        "missing_run_count": 1,
        "error_run_count": 1,
        "invalid_run_count": 0,
        "unavailable_run_count": 2,
    }
    assert body["totals"]["gwp_kgco2e"]["invalid_run_count"] == 1
    assert body["totals"]["water_l"]["bounds"] == {"minimum": "0", "maximum": "0"}
    assert set(body) == {"status", "coverage", "totals", "freshness", "partial"}
    assert set(body["coverage"]) == {
        "coverage_started_at",
        "processed_through",
        "last_success_at",
    }
    assert all(
        str(identifier) not in response.text
        for identifier in (
            USER,
            OTHER_USER,
            first.id,
            first.trace_id,
            SOURCE.project_id,
        )
    )

    other_response = impact_api_client.get(
        URL,
        headers={"Authorization": f"Bearer {make_token(sub=str(OTHER_SUBJECT))}"},
        params={"user_id": str(USER)},
    )
    assert other_response.status_code == 200, other_response.text
    assert other_response.json()["totals"]["observed_run_count"] == 1
    assert other_response.json()["totals"]["energy_kwh"]["bounds"] == {
        "minimum": "1E-50",
        "maximum": "2E-50",
    }


@pytest.mark.parametrize(
    "state", ["uninitialized", "never_succeeded", "empty", "missing", "zero"]
)
def test_http_availability_distinguishes_unknown_usage_and_estimates(
    database_engine, impact_api_client, state
):
    run = model_run()
    if state == "never_succeeded":
        with pytest.raises(ImpactSyncError, match="source_unavailable"):
            sync(
                database_engine,
                FixtureReader([run], failure=ImpactReadError("source_unavailable")),
                options=SyncOptions(batch_size=1),
            )
    elif state != "uninitialized":
        if state == "missing":
            run = model_run(metadata={**run.metadata, "ecologits": {}})
        elif state == "zero":
            run = model_run(
                metadata={
                    **run.metadata,
                    "ecologits": {
                        name: {"value": 0, "unit": unit}
                        for name, unit in (
                            ("energy", "kWh"),
                            ("gwp", "kgCO2eq"),
                            ("wcf", "L"),
                        )
                    },
                }
            )
        sync(database_engine, FixtureReader([] if state == "empty" else [run]))

    response = impact_api_client.get(URL)

    assert response.status_code == 200, response.text
    body = response.json()
    if state in ("uninitialized", "never_succeeded"):
        assert body["status"] == body["freshness"] == "unavailable"
        assert body["totals"] is body["partial"] is None
        assert (body["coverage"] is None) is (state == "uninitialized")
        if body["coverage"] is not None:
            assert body["coverage"]["processed_through"] is None
    else:
        assert body["status"] == (
            "no_recorded_usage" if state == "empty" else "recorded_usage"
        )
        assert body["totals"]["observed_run_count"] == int(state != "empty")
        assert body["partial"] is (state == "missing")
        for name in ("energy_kwh", "gwp_kgco2e", "water_l"):
            result = body["totals"][name]
            assert result["bounds"] == (
                {"minimum": "0", "maximum": "0"} if state == "zero" else None
            )
            assert result["contributing_run_count"] == int(state == "zero")
            assert result["unavailable_run_count"] == int(state == "missing")


def test_http_checkpoint_freshness_is_independent_of_recent_reconciliation(
    database_engine, impact_api_client, impact_api_clock
):
    sync(database_engine, FixtureReader([model_run()]))
    checkpoint = NOW - timedelta(minutes=2)
    for lag, freshness in (
        (timedelta(minutes=15), "fresh"),
        (timedelta(minutes=15, microseconds=1), "stale"),
        (timedelta(seconds=-1), "stale"),
    ):
        impact_api_clock.now.return_value = checkpoint + lag
        response = impact_api_client.get(URL)
        assert response.status_code == 200, response.text
        assert response.json()["freshness"] == freshness
        assert response.json()["partial"] is False

    sync(database_engine, FixtureReader([]), options=SyncOptions(reconcile_days=7))
    recent = NOW + timedelta(hours=1)
    with database_engine.begin() as connection:
        connection.execute(
            sa.text(
                "UPDATE user_related.llm_impact_sync_state "
                "SET last_attempt_at = :now, last_success_at = :now"
            ),
            {"now": recent},
        )
    impact_api_clock.now.return_value = recent

    response = impact_api_client.get(URL)

    assert response.status_code == 200, response.text
    assert response.json()["freshness"] == "stale"
    assert (
        datetime.fromisoformat(response.json()["coverage"]["last_success_at"]) == recent
    )
    assert (
        datetime.fromisoformat(response.json()["coverage"]["processed_through"])
        == checkpoint
    )


def test_http_failed_window_retains_known_totals_and_excludes_checkpoint_boundary(
    database_engine, impact_api_client
):
    sync(database_engine, FixtureReader([model_run()]))
    checkpoint = NOW - timedelta(minutes=2)
    pending = model_run(start_time=checkpoint, end_time=checkpoint)
    with pytest.raises(ImpactSyncError, match="source_unavailable"):
        sync(
            database_engine,
            FixtureReader([pending], failure=ImpactReadError("source_unavailable")),
            as_of=NOW + timedelta(minutes=1),
            options=SyncOptions(batch_size=1),
        )
    assert len(rows(database_engine)) == 2

    response = impact_api_client.get(URL)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "recorded_usage" and body["freshness"] == "stale"
    assert body["totals"]["observed_run_count"] == 1
    assert body["partial"] is False
    assert datetime.fromisoformat(body["coverage"]["processed_through"]) == checkpoint


@pytest.mark.parametrize("restrictions", [False, True])
def test_http_guest_cannot_use_an_existing_session_as_an_account(
    impact_api_client, restrictions
):
    account.settings.GUEST_RESTRICTIONS_ENABLED = restrictions
    impact_api_client.headers.pop("Authorization")

    response = impact_api_client.get(
        URL,
        headers={
            "X-Session-Id": str(OTHER_SESSION),
            "Cookie": f"x-session-id={GUEST_SESSION}",
        },
    )

    assert response.status_code == 401, response.text
    assert response.json()["detail"]["code"] == "ACCOUNT_REQUIRED"
    assert response.headers["cache-control"] == "private, no-store"


@pytest.mark.parametrize("credential", ["wrong_signature", "expired", "unlinked"])
def test_http_rejected_credentials_do_not_create_or_link_users(
    database_engine, impact_api_client, credential
):
    if credential == "wrong_signature":
        token = make_token(key=OTHER_PRIVATE_KEY, sub=str(ACCOUNT_SUBJECT))
    elif credential == "expired":
        token = make_token(sub=str(ACCOUNT_SUBJECT), exp=int(time.time()) - 60)
    else:
        token = make_token()

    response = impact_api_client.get(
        URL,
        headers={
            "Authorization": f"Bearer {token}",
            "X-Session-Id": str(GUEST_SESSION),
            "Cookie": f"x-session-id={GUEST_SESSION}",
        },
    )

    assert response.status_code == (
        404 if credential == "unlinked" else 401
    ), response.text
    assert response.headers["cache-control"] == "private, no-store"
    if credential == "unlinked":
        assert response.json()["detail"]["code"] == "ACCOUNT_NOT_LINKED"
    with database_engine.connect() as connection:
        assert (
            connection.execute(
                sa.text("SELECT count(*) FROM user_related.inferred_user")
            ).scalar_one()
            == 3
        )
        assert (
            connection.execute(
                sa.text(
                    "SELECT keycloak_id FROM user_related.inferred_user WHERE id = :id"
                ),
                {"id": GUEST_USER},
            ).scalar_one()
            is None
        )
    assert rows(database_engine, "llm_impact_sync_state") == []


def test_http_gets_are_select_only_and_preserve_identity_ledger_and_progress(
    database_engine, impact_api_engine, impact_api_client
):
    sync(database_engine, FixtureReader([model_run()]))

    def snapshot():
        with database_engine.connect() as connection:
            return {
                table: connection.execute(
                    sa.text(f"SELECT * FROM user_related.{table} ORDER BY {key}")
                ).all()
                for table, key in (
                    ("inferred_user", "id"),
                    ("session", "id"),
                    ("llm_impact_run", "run_id"),
                    ("llm_impact_sync_state", "id"),
                )
            }

    before = snapshot()
    statements = []
    readonly = []

    def observe(connection, cursor, statement, parameters, context, many):
        statements.append(statement)
        if statement.startswith("WITH impact_source AS"):
            readonly.append(
                connection.exec_driver_sql("SHOW transaction_read_only").scalar_one()
            )

    sa.event.listen(impact_api_engine, "after_cursor_execute", observe)
    try:
        first = impact_api_client.get(URL)
        second = impact_api_client.get(URL)
    finally:
        sa.event.remove(impact_api_engine, "after_cursor_execute", observe)

    assert first.status_code == second.status_code == 200, first.text
    assert first.json() == second.json()
    assert readonly == ["on", "on"]
    assert all(
        statement.lstrip().upper().startswith(("SELECT", "WITH", "SHOW"))
        for statement in statements
    )
    assert snapshot() == before


def test_http_missing_ledger_schema_is_a_bounded_failure_not_unavailable_data(
    database_engine, impact_api_client
):
    with database_engine.begin() as connection:
        connection.execute(
            sa.text(
                "ALTER TABLE user_related.llm_impact_run RENAME COLUMN operation TO missing"
            )
        )

    response = impact_api_client.get(URL)

    assert response.status_code == 503, response.text
    assert response.json()["detail"]["code"] == "ENVIRONMENTAL_IMPACT_UNAVAILABLE"
    assert response.headers["cache-control"] == "private, no-store"
    assert "llm_impact_run" not in response.text
    assert "schema_unavailable" not in response.text
