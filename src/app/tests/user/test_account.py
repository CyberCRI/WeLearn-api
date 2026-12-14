import unittest
import uuid
from datetime import datetime, timedelta
from threading import get_ident
from unittest import mock

from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.exc import OperationalError
from starlette.requests import Request
from welearn_database.data.models import InferredUser, Session

from src.app.core.config import settings
from src.app.shared.domain.exceptions import AccessExpiredError, AccountNotLinkedError
from src.app.tests.data_collection.sqlite_db import make_sqlite_session_maker
from src.app.user.infra import queries
from src.app.user.infra.keycloak import (
    KeycloakConfigError,
    KeycloakTokenError,
    KeycloakUnavailableError,
    KeycloakUser,
)
from src.app.user.services import account
from src.main import app

ROUTER = "src.app.user.api.router"
BASE = f"{settings.API_V1_STR}/user"
BEARER = {"Authorization": "Bearer a.b.c"}

client = TestClient(app)


def make_request(headers: dict[str, str]) -> Request:
    return Request(
        {
            "type": "http",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        }
    )


def restrictions(enabled: bool):
    return mock.patch.object(account.settings, "GUEST_RESTRICTIONS_ENABLED", enabled)


class RequireAccountTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.account = KeycloakUser(keycloak_id=uuid.uuid4())
        patcher = mock.patch.object(
            account, "decode_keycloak_token", return_value=self.account
        )
        self.decode = patcher.start()
        self.addCleanup(patcher.stop)

    async def assert_http_error(self, headers, status_code, detail):
        with self.assertRaises(HTTPException) as ctx:
            await account.require_account(make_request(headers))
        self.assertEqual(ctx.exception.status_code, status_code)
        self.assertEqual(ctx.exception.detail, detail)

    async def test_restrictions_off_checks_nothing(self):
        with restrictions(False):
            self.assertIsNone(await account.require_account(make_request({})))
            self.assertIsNone(await account.require_account(make_request(BEARER)))
        self.decode.assert_not_called()

    async def test_restrictions_on_without_token_requires_an_account(self):
        with restrictions(True):
            await self.assert_http_error(
                {"X-Session-Id": str(uuid.uuid4())},
                401,
                {
                    "message": "An account is required for this feature",
                    "code": "ACCOUNT_REQUIRED",
                },
            )
        self.decode.assert_not_called()

    async def test_restrictions_on_with_token_returns_the_account(self):
        with restrictions(True):
            result = await account.require_account(make_request(BEARER))
        self.assertEqual(result, self.account)
        self.decode.assert_called_once_with("a.b.c")

    async def test_invalid_token_is_a_plain_401_without_account_required(self):
        # the client must tell "sign in again" from "create an account"
        self.decode.side_effect = KeycloakTokenError("expired")
        with restrictions(True):
            await self.assert_http_error(BEARER, 401, "Invalid or expired token")

    async def test_keycloak_unavailable_is_503(self):
        self.decode.side_effect = KeycloakUnavailableError("down")
        with restrictions(True):
            await self.assert_http_error(BEARER, 503, "Keycloak unavailable")

    async def test_keycloak_not_configured_is_503_auth_not_configured(self):
        self.decode.side_effect = KeycloakConfigError("missing")
        with restrictions(True):
            with self.assertRaises(HTTPException) as ctx:
                await account.require_account(make_request(BEARER))
        self.assertEqual(ctx.exception.status_code, 503)
        self.assertEqual(ctx.exception.detail["code"], "AUTH_NOT_CONFIGURED")

    async def test_verify_account_token_without_token_returns_none(self):
        self.assertIsNone(await account.verify_account_token(make_request({})))
        self.decode.assert_not_called()


class RequireExistingAccountUserIdTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.user_id = uuid.uuid4()
        self.account = KeycloakUser(keycloak_id=uuid.uuid4())
        self.decode = self._patch("decode_keycloak_token", return_value=self.account)
        self.lookup = self._patch(
            "get_keycloak_user_and_session_sync", return_value=(self.user_id, None)
        )
        self.check_access = self._patch(
            "check_limited_access", new_callable=mock.AsyncMock
        )

    def _patch(self, name, **kwargs):
        patcher = mock.patch.object(account, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    async def resolve(self, headers):
        return await account.require_existing_account_user_id(make_request(headers))

    async def test_guests_and_malformed_credentials_are_rejected_with_either_flag(self):
        for enabled in (False, True):
            for authorization in (None, "Basic token", "Bearer", "Bearer "):
                with self.subTest(enabled=enabled, authorization=authorization):
                    headers = {
                        "X-Session-Id": str(uuid.uuid4()),
                        "Cookie": f"x-session-id={uuid.uuid4()}",
                    }
                    if authorization is not None:
                        headers["Authorization"] = authorization
                    with restrictions(enabled):
                        with self.assertRaises(HTTPException) as ctx:
                            await self.resolve(headers)
                    self.assertEqual(ctx.exception.status_code, 401)
                    self.assertEqual(ctx.exception.detail["code"], "ACCOUNT_REQUIRED")
        self.decode.assert_not_called()
        self.check_access.assert_not_awaited()
        self.lookup.assert_not_called()

    async def test_verified_account_returns_welearn_uuid_with_either_flag(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), restrictions(enabled):
                self.assertEqual(await self.resolve(BEARER), self.user_id)
        self.assertNotEqual(self.user_id, self.account.keycloak_id)
        self.lookup.assert_has_calls([mock.call(self.account.keycloak_id, None)] * 2)
        self.check_access.assert_has_awaits([mock.call(self.account)] * 2)

    async def test_blocking_verification_and_lookup_run_off_the_event_loop(self):
        event_loop_thread = get_ident()

        def decode(token):
            self.assertNotEqual(get_ident(), event_loop_thread)
            return self.account

        def lookup(keycloak_id, session_id):
            self.assertNotEqual(get_ident(), event_loop_thread)
            return self.user_id, None

        self.decode.side_effect = decode
        self.lookup.side_effect = lookup

        self.assertEqual(await self.resolve(BEARER), self.user_id)

    async def test_invalid_or_unverifiable_tokens_never_reach_the_lookup(self):
        for error, status_code in (
            (KeycloakTokenError("expired"), 401),
            (KeycloakUnavailableError("unavailable"), 503),
            (KeycloakConfigError("not configured"), 503),
        ):
            with self.subTest(error=type(error).__name__):
                self.decode.side_effect = error
                with self.assertRaises(HTTPException) as ctx:
                    await self.resolve({**BEARER, "X-Session-Id": str(uuid.uuid4())})
                self.assertEqual(ctx.exception.status_code, status_code)
        self.check_access.assert_not_awaited()
        self.lookup.assert_not_called()

    async def test_expired_access_is_rejected_before_the_lookup(self):
        self.check_access.side_effect = AccessExpiredError()

        with self.assertRaises(AccessExpiredError):
            await self.resolve(BEARER)

        self.lookup.assert_not_called()

    async def test_database_failure_propagates_to_existing_sanitized_handlers(self):
        error = OperationalError(
            "private query", {}, RuntimeError("private credentials")
        )
        self.lookup.side_effect = error

        with self.assertRaises(OperationalError) as ctx:
            await self.resolve(BEARER)

        self.assertIs(ctx.exception, error)


class ExistingAccountLookupTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.engine, self.s_maker = make_sqlite_session_maker()
        self.addCleanup(self.engine.dispose)
        self.user_id = uuid.uuid4()
        self.keycloak_id = uuid.uuid4()
        self.other_user_id = uuid.uuid4()
        self.guest_user_id = uuid.uuid4()
        self.other_session_id = uuid.uuid4()
        self.guest_session_id = uuid.uuid4()
        with self.s_maker() as session:
            session.add_all(
                [
                    InferredUser(id=self.user_id, keycloak_id=self.keycloak_id),
                    InferredUser(id=self.other_user_id, keycloak_id=uuid.uuid4()),
                    InferredUser(id=self.guest_user_id),
                ]
            )
            session.commit()
            session.add_all(
                [
                    Session(
                        id=session_id,
                        inferred_user_id=user_id,
                        end_at=datetime.now() + timedelta(hours=1),
                    )
                    for session_id, user_id in (
                        (self.other_session_id, self.other_user_id),
                        (self.guest_session_id, self.guest_user_id),
                    )
                ]
            )
            session.commit()
        self.statements = []

        def record_statement(connection, cursor, statement, parameters, context, many):
            self.statements.append(statement)

        event.listen(self.engine, "before_cursor_execute", record_statement)
        patcher = mock.patch.object(queries, "session_maker", self.s_maker)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.object(
            account,
            "decode_keycloak_token",
            return_value=KeycloakUser(
                keycloak_id=self.keycloak_id, identity_provider="university"
            ),
        )
        self.decode = patcher.start()
        self.addCleanup(patcher.stop)

    async def test_token_identity_ignores_session_headers_cookies_and_supplied_ids(
        self,
    ):
        request = make_request(
            {
                **BEARER,
                "X-Session-Id": str(self.other_session_id),
                "Cookie": f"x-session-id={self.guest_session_id}",
            }
        )
        request.scope["query_string"] = (
            f"user_id={self.other_user_id}&keycloak_id={uuid.uuid4()}"
        ).encode()

        result = await account.require_existing_account_user_id(request)

        self.assertEqual(result, self.user_id)
        self.assertEqual(len(self.statements), 1)
        self.assertTrue(self.statements[0].lstrip().upper().startswith("SELECT"))
        self.assertNotIn("user_related.session", self.statements[0])

    async def test_unlinked_account_is_404_without_creating_or_linking_a_user(self):
        self.decode.return_value = KeycloakUser(
            keycloak_id=uuid.uuid4(), identity_provider="university"
        )

        with self.assertRaises(AccountNotLinkedError) as ctx:
            await account.require_existing_account_user_id(
                make_request(
                    {
                        **BEARER,
                        "X-Session-Id": str(self.guest_session_id),
                        "Cookie": f"x-session-id={self.guest_session_id}",
                    }
                )
            )

        self.assertEqual(ctx.exception.status_code, 404)
        self.assertEqual(ctx.exception.detail["code"], "ACCOUNT_NOT_LINKED")
        self.assertEqual(len(self.statements), 1)
        self.assertTrue(self.statements[0].lstrip().upper().startswith("SELECT"))
        with self.s_maker() as session:
            self.assertEqual(session.query(InferredUser).count(), 3)
            guest = session.get(InferredUser, self.guest_user_id)
            assert guest is not None
            self.assertIsNone(guest.keycloak_id)
            self.assertEqual(session.query(Session).count(), 2)


@mock.patch(
    "src.app.shared.infra.security.check_api_key_sync",
    new=mock.MagicMock(return_value=True),
)
class BookmarksGuestRestrictionsTests(unittest.TestCase):
    def setUp(self):
        self.user_id = uuid.uuid4()
        self.document_id = uuid.uuid4()
        self.cookie_headers = {"X-API-Key": "test", "X-Session-Id": str(uuid.uuid4())}
        self.resolve_guest = self._patch(
            "resolve_user_and_session", return_value=(self.user_id, uuid.uuid4())
        )
        self.resolve_account = self._patch(
            "resolve_keycloak_user_and_session",
            return_value=(self.user_id, uuid.uuid4()),
        )
        self.get_bookmarks = self._patch("get_user_bookmarks_sync", return_value=[])
        self.add_bookmark = self._patch(
            "add_user_bookmark_sync", return_value=self.document_id
        )
        self.delete_bookmark = self._patch(
            "delete_user_bookmark_sync", return_value=self.document_id
        )
        self.delete_bookmarks = self._patch(
            "delete_user_bookmarks_sync", return_value=0
        )

    def _patch(self, name, **kwargs):
        patcher = mock.patch(f"{ROUTER}.{name}", **kwargs)
        m = patcher.start()
        self.addCleanup(patcher.stop)
        return m

    def _calls(self, headers):
        url = f"{BASE}/bookmarks/{self.document_id}"
        legacy = f"{BASE}/bookmarks/:document_id?document_id={self.document_id}"
        return [
            client.get(f"{BASE}/bookmarks", headers=headers),
            client.delete(f"{BASE}/bookmarks", headers=headers),
            client.post(url, headers=headers),
            client.delete(url, headers=headers),
            client.post(legacy, headers=headers),
            client.delete(legacy, headers=headers),
        ]

    def test_restrictions_on_guest_cookie_gets_account_required(self):
        with restrictions(True):
            responses = self._calls(self.cookie_headers)

        for response in responses:
            self.assertEqual(response.status_code, 401, response.request.url)
            self.assertEqual(response.json()["detail"]["code"], "ACCOUNT_REQUIRED")
        self.resolve_guest.assert_not_called()
        for query in (
            self.get_bookmarks,
            self.add_bookmark,
            self.delete_bookmark,
            self.delete_bookmarks,
        ):
            query.assert_not_called()

    def test_restrictions_on_account_token_is_served(self):
        with restrictions(True):
            responses = self._calls({**self.cookie_headers, **BEARER})

        for response in responses:
            self.assertEqual(response.status_code, 200, response.request.url)
        self.get_bookmarks.assert_called_once_with(self.user_id)
        self.resolve_guest.assert_not_called()

    def test_restrictions_off_guest_cookie_is_served(self):
        with restrictions(False):
            responses = self._calls(self.cookie_headers)

        for response in responses:
            self.assertEqual(response.status_code, 200, response.request.url)
        self.resolve_account.assert_not_called()

    def test_restrictions_on_invalid_token_is_a_plain_401(self):
        self.resolve_account.side_effect = KeycloakTokenError("expired")
        with restrictions(True):
            response = client.get(
                f"{BASE}/bookmarks", headers={**self.cookie_headers, **BEARER}
            )

        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["detail"], "Invalid or expired token")
        self.get_bookmarks.assert_not_called()


class AccountRequiredOpenApiTests(unittest.TestCase):
    def test_account_only_routes_document_account_required(self):
        paths = app.openapi()["paths"]
        api = settings.API_V1_STR
        operations = [
            paths[f"{api}/user/bookmarks"]["get"],
            paths[f"{api}/user/bookmarks/{{document_id}}"]["post"],
            paths[f"{api}/bibliography/export_bibliography"]["post"],
            paths[f"{api}/metric/syllabus_downloaded"]["post"],
        ]
        for operation in operations:
            self.assertIn(
                "ACCOUNT_REQUIRED", operation["responses"]["401"]["description"]
            )
        # the session route only reads an optional token: no ACCOUNT_REQUIRED
        session = paths[f"{api}/user/user_and_session"]["post"]
        self.assertNotIn("ACCOUNT_REQUIRED", session["responses"]["401"]["description"])
