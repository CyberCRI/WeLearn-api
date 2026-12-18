import unittest
import uuid
from datetime import datetime, timedelta
from unittest import mock

from fastapi.testclient import TestClient
from welearn_database.data.enumeration import ConsentPurpose
from welearn_database.data.models import Consent, InferredUser

from src.app.core.config import settings
from src.app.shared.infra.consents import (
    get_latest_consents_sync,
    has_granted_consent_sync,
)
from src.app.tests.data_collection.sqlite_db import make_sqlite_session_maker
from src.app.user.domain.models import ConsentPurposes
from src.app.user.services import account
from src.app.user.services import consents as consents_service
from src.main import app

BASE = f"{settings.API_V1_STR}/user/consents"
GUEST, ACCOUNT, SESSION = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

client = TestClient(app)


def use_consent_db(test: unittest.TestCase):
    """Patch a fresh database with the guest and the account in for `test`."""
    engine, s_maker = make_sqlite_session_maker()
    patcher = mock.patch("src.app.shared.infra.consents.session_maker", s_maker)
    patcher.start()
    test.addCleanup(patcher.stop)
    test.addCleanup(engine.dispose)
    with s_maker() as s:
        s.add_all([InferredUser(id=GUEST), InferredUser(id=ACCOUNT)])
        s.commit()
    return s_maker


def checks(enabled: bool):
    return mock.patch.object(
        consents_service.settings, "CONSENT_CHECKS_ENABLED", enabled
    )


def body(*choices: tuple[str, bool], source="banner", policy_version="1.1"):
    return {
        "choices": [{"purpose": p, "granted": g} for p, g in choices],
        "policy_version": policy_version,
        "source": source,
    }


class ConsentPurposesTests(unittest.TestCase):
    def test_one_field_per_purpose(self):
        self.assertEqual(
            set(ConsentPurposes.model_fields), {p.value for p in ConsentPurpose}
        )


class LatestConsentsQueryTests(unittest.TestCase):
    def setUp(self):
        self.s_maker = use_consent_db(self)

    def add(self, purpose, granted, created_at, user_id=GUEST):
        with self.s_maker() as s:
            s.add(
                Consent(
                    inferred_user_id=user_id,
                    purpose=purpose,
                    granted=granted,
                    policy_version="1.1",
                    source="banner",
                    created_at=created_at,
                )
            )
            s.commit()

    def test_latest_row_of_each_purpose(self):
        now = datetime.now()
        self.add("audience", True, now - timedelta(days=2))
        self.add("audience", False, now - timedelta(days=1))
        self.add("replay", True, now - timedelta(days=3))
        self.add("audience", True, now, user_id=ACCOUNT)

        latest = {c.purpose: c.granted for c in get_latest_consents_sync(GUEST)}

        self.assertEqual(latest, {"audience": False, "replay": True})

    def test_no_choice(self):
        self.assertEqual(get_latest_consents_sync(GUEST), [])
        self.assertFalse(has_granted_consent_sync(GUEST, "research"))

    def test_granted_is_the_latest_choice_of_the_purpose(self):
        now = datetime.now()
        self.add("research", True, now - timedelta(days=2))
        self.assertTrue(has_granted_consent_sync(GUEST, "research"))

        self.add("research", False, now - timedelta(days=1))
        self.add("profile", True, now)
        self.assertFalse(has_granted_consent_sync(GUEST, "research"))
        self.assertTrue(has_granted_consent_sync(GUEST, "profile"))
        self.assertFalse(has_granted_consent_sync(ACCOUNT, "profile"))


@mock.patch(
    "src.app.shared.infra.security.check_api_key_sync",
    new=mock.MagicMock(return_value=True),
)
class ConsentRouteTests(unittest.TestCase):
    guest_headers = {"X-API-Key": "test", "X-Session-Id": str(SESSION)}

    def setUp(self):
        self.s_maker = use_consent_db(self)
        for patcher in (
            mock.patch(
                "src.app.user.api.router.resolve_user_and_session",
                new_callable=mock.AsyncMock,
                return_value=(GUEST, SESSION),
            ),
            mock.patch(
                "src.app.user.services.consents.get_data_collection_service",
                return_value=mock.MagicMock(
                    research_collection_active=mock.AsyncMock(return_value=True)
                ),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def rows(self, user_id=GUEST):
        with self.s_maker() as s:
            return s.query(Consent).filter_by(inferred_user_id=user_id).count()

    def test_no_choice_yet(self):
        response = client.get(BASE, headers=self.guest_headers)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "purposes": {p.value: None for p in ConsentPurpose},
                "research_collection_active": True,
            },
        )

    def test_choices_are_recorded_and_read_back(self):
        response = client.post(
            BASE,
            headers=self.guest_headers,
            json=body(("audience", True), ("replay", False)),
        )

        self.assertEqual(response.status_code, 200)
        purposes = response.json()["purposes"]
        self.assertTrue(purposes["audience"]["granted"])
        # a refusal is recorded too
        self.assertFalse(purposes["replay"]["granted"])
        self.assertEqual(purposes["replay"]["policy_version"], "1.1")
        self.assertEqual(purposes["replay"]["source"], "banner")
        self.assertIsNone(purposes["research"])
        self.assertEqual(
            client.get(BASE, headers=self.guest_headers).json()["purposes"], purposes
        )

    def test_a_new_choice_is_a_new_row(self):
        client.post(BASE, headers=self.guest_headers, json=body(("audience", True)))
        response = client.post(
            BASE,
            headers=self.guest_headers,
            json=body(("audience", False), source="preferences"),
        )

        audience = response.json()["purposes"]["audience"]
        self.assertFalse(audience["granted"])
        self.assertEqual(audience["source"], "preferences")
        # the earlier choice stays as proof
        self.assertEqual(self.rows(), 2)

    def test_invalid_bodies_are_refused(self):
        invalid = {
            "unknown purpose": body(("marketing", True)),
            "unknown source": body(("audience", True), source="email"),
            "no choice": body(),
            "same purpose twice": body(("audience", True), ("audience", False)),
            "blank policy version": body(("audience", True), policy_version="  "),
            "long policy version": body(("audience", True), policy_version="1" * 33),
        }
        for case, data in invalid.items():
            with self.subTest(case):
                response = client.post(BASE, headers=self.guest_headers, json=data)
                self.assertEqual(response.status_code, 422)
        self.assertEqual(self.rows(), 0)

    def test_no_session_nor_token(self):
        headers = {"X-API-Key": "test"}
        self.assertEqual(client.get(BASE, headers=headers).status_code, 401)
        response = client.post(BASE, headers=headers, json=body(("audience", True)))
        self.assertEqual(response.status_code, 401)

    def test_guests_can_choose_with_restrictions_on(self):
        with mock.patch.object(account.settings, "GUEST_RESTRICTIONS_ENABLED", True):
            response = client.post(
                BASE, headers=self.guest_headers, json=body(("audience", True))
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.rows(), 1)

    @mock.patch(
        "src.app.user.api.router.resolve_keycloak_user_and_session",
        new_callable=mock.AsyncMock,
        return_value=(ACCOUNT, SESSION),
    )
    def test_an_account_chooses_for_the_account(self, _):
        headers = {**self.guest_headers, "Authorization": "Bearer a.b.c"}

        client.post(BASE, headers=headers, json=body(("profile", True)))

        self.assertEqual(self.rows(ACCOUNT), 1)
        self.assertEqual(self.rows(GUEST), 0)

    def test_research_collection_inactive(self):
        with mock.patch(
            "src.app.user.services.consents.get_data_collection_service",
            return_value=mock.MagicMock(
                research_collection_active=mock.AsyncMock(return_value=False)
            ),
        ):
            response = client.get(BASE, headers=self.guest_headers)
        self.assertFalse(response.json()["research_collection_active"])

    def institution(self):
        return client.post(
            f"{settings.API_V1_STR}/user/institution-data",
            json={"institution": "LPI", "role": "teacher"},
            headers=self.guest_headers,
        )

    @mock.patch("src.app.user.api.router.add_institution_data_to_user_sync")
    def test_institution_data_needs_a_profile_yes_when_checks_are_on(self, add_data):
        with checks(True):
            refused = self.institution()
            client.post(BASE, headers=self.guest_headers, json=body(("profile", True)))
            accepted = self.institution()

        self.assertEqual(refused.status_code, 403)
        self.assertEqual(refused.json()["detail"]["code"], "CONSENT_REQUIRED")
        self.assertEqual(accepted.status_code, 200)
        add_data.assert_called_once_with(GUEST, "LPI", "teacher")

    @mock.patch("src.app.user.api.router.add_institution_data_to_user_sync")
    def test_institution_data_without_checks(self, add_data):
        with checks(False):
            self.assertEqual(self.institution().status_code, 200)
        add_data.assert_called_once()
