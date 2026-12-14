import unittest
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy.exc import SQLAlchemyError
from starlette.requests import Request

from src.app.user.infra.keycloak import (
    KeycloakConfigError,
    KeycloakTokenError,
    KeycloakUnavailableError,
    KeycloakUser,
)
from src.app.user.services import impact_attribution


def make_request(headers: dict[str, str]) -> Request:
    return Request(
        {
            "type": "http",
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        }
    )


class ResolveImpactAttributionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.user_id = uuid4()
        self.session_id = uuid4()
        self.account = KeycloakUser(keycloak_id=uuid4())
        self.decode = self._patch("decode_keycloak_token", return_value=self.account)
        self.account_lookup = self._patch(
            "get_keycloak_user_and_session_sync",
            return_value=(self.user_id, self.session_id),
        )
        self.guest_lookup = self._patch(
            "get_guest_user_from_session_sync", return_value=self.user_id
        )
        self.logger = self._patch("logger")

    def _patch(self, name, **kwargs):
        patcher = patch.object(impact_attribution, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    async def resolve(self, **headers):
        return await impact_attribution.resolve_impact_attribution(
            make_request(headers)
        )

    async def test_token_resolves_without_a_session(self):
        self.account_lookup.return_value = (self.user_id, None)
        result = await self.resolve(Authorization="Bearer token")
        self.assertEqual(
            result.trace_metadata(),
            {"principal_kind": "account", "welearn_user_id": str(self.user_id)},
        )
        self.decode.assert_called_once_with("token")
        self.account_lookup.assert_called_once_with(self.account.keycloak_id, None)
        self.guest_lookup.assert_not_called()

    async def test_matching_account_session_resolves(self):
        result = await self.resolve(
            Authorization="Bearer token", **{"X-Session-Id": str(self.session_id)}
        )
        self.assertEqual(result.welearn_user_id, self.user_id)
        self.account_lookup.assert_called_once_with(
            self.account.keycloak_id, self.session_id
        )

    async def test_unknown_account_and_conflicting_session_are_unattributed(self):
        for lookup in ((None, None), (self.user_id, None)):
            with self.subTest(lookup=lookup):
                self.account_lookup.return_value = lookup
                result = await self.resolve(
                    Authorization="Bearer token",
                    **{"X-Session-Id": str(self.session_id)},
                )
                self.assertEqual(
                    result.trace_metadata(), {"principal_kind": "unattributed"}
                )
        self.guest_lookup.assert_not_called()

    async def test_guest_session_resolves(self):
        result = await self.resolve(**{"X-Session-Id": str(self.session_id)})
        self.assertEqual(
            result.trace_metadata(),
            {"principal_kind": "guest", "welearn_user_id": str(self.user_id)},
        )
        self.guest_lookup.assert_called_once_with(self.session_id)
        self.decode.assert_not_called()

    async def test_missing_and_unresolvable_sessions_are_unattributed(self):
        result = await self.resolve()
        self.assertEqual(result.trace_metadata(), {"principal_kind": "unattributed"})
        self.guest_lookup.assert_not_called()
        self.guest_lookup.return_value = None
        result = await self.resolve(**{"X-Session-Id": str(self.session_id)})
        self.assertEqual(result.trace_metadata(), {"principal_kind": "unattributed"})

    async def test_malformed_credentials_never_fall_back_to_guest(self):
        for headers in (
            {"Authorization": "Bearer", "X-Session-Id": str(self.session_id)},
            {"Authorization": "Basic token", "X-Session-Id": str(self.session_id)},
            {"Authorization": "Bearer token", "X-Session-Id": "invalid"},
        ):
            with self.subTest(headers=headers):
                result = await self.resolve(**headers)
                self.assertEqual(
                    result.trace_metadata(), {"principal_kind": "unattributed"}
                )
        self.guest_lookup.assert_not_called()
        self.decode.assert_not_called()
        self.logger.warning.assert_called()

    async def test_verification_failures_do_not_fall_back_or_change_authorization(self):
        for error in (
            KeycloakTokenError,
            KeycloakUnavailableError,
            KeycloakConfigError,
        ):
            with self.subTest(error=error):
                self.decode.side_effect = error("sensitive details")
                result = await self.resolve(
                    Authorization="Bearer token",
                    **{"X-Session-Id": str(self.session_id)},
                )
                self.assertEqual(
                    result.trace_metadata(), {"principal_kind": "unattributed"}
                )
                self.logger.warning.assert_called_with(
                    "impact_attribution_unattributed error=%s", error.__name__
                )
        self.account_lookup.assert_not_called()
        self.guest_lookup.assert_not_called()

    async def test_database_failure_is_logged_without_sensitive_details(self):
        self.guest_lookup.side_effect = SQLAlchemyError("sensitive details")
        result = await self.resolve(**{"X-Session-Id": str(self.session_id)})
        self.assertEqual(result.trace_metadata(), {"principal_kind": "unattributed"})
        self.logger.warning.assert_called_with(
            "impact_attribution_unattributed error=%s", "SQLAlchemyError"
        )
