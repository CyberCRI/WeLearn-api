import unittest
import uuid
from datetime import datetime, timedelta
from unittest import mock

from fastapi.testclient import TestClient
from welearn_database.data.models import (
    Consent,
    DataCollectionCampaignManagement,
    InferredUser,
    ResearchCohort,
)

from src.app.core.config import settings
from src.app.data_collection.infra.queries import get_research_invite_sync
from src.app.data_collection.services.research_invites import identity_provider_allowed
from src.app.shared.infra.consents import (
    add_consents_sync,
    get_latest_research_cohort_id_sync,
    has_research_choice_for_campaign_sync,
)
from src.app.tests.data_collection.sqlite_db import make_sqlite_session_maker
from src.app.user.infra.keycloak import KeycloakUser
from src.main import app

CONSENTS = f"{settings.API_V1_STR}/user/consents"
INVITES = f"{settings.API_V1_STR}/user/research-invites"
GUEST, ACCOUNT, SESSION = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
CY_STUDY, OTHER_STUDY, ENDED_STUDY, PAUSED_STUDY = (uuid.uuid4() for _ in range(4))
CY_GROUP, CY_OTHER_GROUP, OTHER_GROUP = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()

client = TestClient(app)


def use_research_db(test: unittest.TestCase):
    """
    A fresh database with the guest, the account and four studies:
    - "cy-2027", open to CY logins only, with two groups ("cy-a", "cy-b");
    - "open", open to any login, one group ("open-a");
    - "ended" (end date past) and "paused" (inactive), one group each.
    """
    engine, s_maker = make_sqlite_session_maker()
    for target in (
        "src.app.shared.infra.consents.session_maker",
        "src.app.data_collection.infra.queries.session_maker",
    ):
        patcher = mock.patch(target, s_maker)
        patcher.start()
        test.addCleanup(patcher.stop)
    test.addCleanup(engine.dispose)

    later, earlier = datetime.now() + timedelta(days=30), datetime.now() - timedelta(1)

    def study(id, name, end_at, providers=None, is_active=True):
        return DataCollectionCampaignManagement(
            id=id,
            name=name,
            is_active=is_active,
            end_at=end_at,
            identity_providers=providers,
        )

    def group(id, campaign_id, code):
        return ResearchCohort(id=id, campaign_id=campaign_id, code=code, label=code)

    with s_maker() as s:
        s.add_all([InferredUser(id=GUEST), InferredUser(id=ACCOUNT)])
        s.add_all(
            [
                study(CY_STUDY, "cy-2027", later, ["CY-Cergy"]),
                study(OTHER_STUDY, "open", later),
                study(ENDED_STUDY, "ended", earlier),
                study(PAUSED_STUDY, "paused", later, is_active=False),
            ]
        )
        s.flush()
        s.add_all(
            [
                group(CY_GROUP, CY_STUDY, "cy-a"),
                group(CY_OTHER_GROUP, CY_STUDY, "cy-b"),
                group(OTHER_GROUP, OTHER_STUDY, "open-a"),
                group(uuid.uuid4(), ENDED_STUDY, "ended-a"),
                group(uuid.uuid4(), PAUSED_STUDY, "paused-a"),
            ]
        )
        s.commit()
    return s_maker


def research_rows(s_maker, user_id=ACCOUNT):
    with s_maker() as s:
        return [
            (c.purpose, c.granted, c.research_cohort_id)
            for c in s.query(Consent)
            .filter_by(inferred_user_id=user_id)
            .order_by(Consent.created_at, Consent.id)
        ]


class IdentityProviderAllowedTests(unittest.TestCase):
    def test_no_listed_provider_accepts_any_login(self):
        self.assertTrue(identity_provider_allowed(None, ()))
        self.assertTrue(identity_provider_allowed("google", ()))

    def test_listed_providers_whatever_the_case(self):
        self.assertTrue(identity_provider_allowed("cy-cergy", ("CY-Cergy",)))
        self.assertFalse(identity_provider_allowed("google", ("CY-Cergy",)))
        # an email and password login has no provider
        self.assertFalse(identity_provider_allowed(None, ("CY-Cergy",)))


class ResearchQueriesTests(unittest.TestCase):
    def setUp(self):
        self.s_maker = use_research_db(self)

    def test_invite_of_a_code(self):
        cohort, campaign, is_open = get_research_invite_sync("cy-a")

        self.assertEqual(cohort.id, CY_GROUP)
        self.assertEqual(campaign.id, CY_STUDY)
        self.assertEqual(campaign.identity_providers, ["CY-Cergy"])
        self.assertTrue(is_open)

    def test_ended_or_inactive_studies_are_closed(self):
        self.assertFalse(get_research_invite_sync("ended-a")[2])
        self.assertFalse(get_research_invite_sync("paused-a")[2])

    def test_unknown_code(self):
        self.assertIsNone(get_research_invite_sync("nope"))

    def test_the_cohort_goes_on_the_research_row_only(self):
        add_consents_sync(
            ACCOUNT,
            [("audience", True), ("research", True)],
            "1.1",
            "workshop",
            CY_GROUP,
        )

        self.assertCountEqual(
            research_rows(self.s_maker),
            [("audience", True, None), ("research", True, CY_GROUP)],
        )

    def test_latest_research_cohort(self):
        self.assertIsNone(get_latest_research_cohort_id_sync(ACCOUNT))

        add_consents_sync(ACCOUNT, [("research", True)], "1.1", "workshop", CY_GROUP)
        add_consents_sync(ACCOUNT, [("audience", True)], "1.1", "banner")

        self.assertEqual(get_latest_research_cohort_id_sync(ACCOUNT), CY_GROUP)
        self.assertIsNone(get_latest_research_cohort_id_sync(GUEST))

    def test_research_choice_for_a_study(self):
        self.assertFalse(has_research_choice_for_campaign_sync(ACCOUNT, CY_STUDY))

        # a refusal is an answer too, through any group of the study
        add_consents_sync(
            ACCOUNT, [("research", False)], "1.1", "workshop", CY_OTHER_GROUP
        )

        self.assertTrue(has_research_choice_for_campaign_sync(ACCOUNT, CY_STUDY))
        self.assertFalse(has_research_choice_for_campaign_sync(ACCOUNT, OTHER_STUDY))
        self.assertFalse(has_research_choice_for_campaign_sync(GUEST, CY_STUDY))


def keycloak_user(identity_provider: str | None) -> KeycloakUser:
    return KeycloakUser(keycloak_id=uuid.uuid4(), identity_provider=identity_provider)


@mock.patch(
    "src.app.shared.infra.security.check_api_key_sync",
    new=mock.MagicMock(return_value=True),
)
class ResearchInviteRouteTests(unittest.TestCase):
    guest_headers = {"X-API-Key": "test", "X-Session-Id": str(SESSION)}
    account_headers = {**guest_headers, "Authorization": "Bearer a.b.c"}

    def setUp(self):
        self.s_maker = use_research_db(self)
        self.verify_token = mock.AsyncMock(return_value=keycloak_user("cy-cergy"))
        for patcher in (
            mock.patch(
                "src.app.user.api.router.verify_account_token", self.verify_token
            ),
            mock.patch(
                "src.app.user.api.router.resolve_user_and_session",
                new_callable=mock.AsyncMock,
                return_value=(GUEST, SESSION),
            ),
            mock.patch(
                "src.app.user.api.router.resolve_keycloak_user_and_session",
                new_callable=mock.AsyncMock,
                return_value=(ACCOUNT, SESSION),
            ),
            mock.patch(
                "src.app.user.services.consents.get_data_collection_service",
                return_value=mock.MagicMock(
                    research_collection_active=mock.AsyncMock(return_value=False)
                ),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def login_through(self, identity_provider: str | None):
        self.verify_token.return_value = keycloak_user(identity_provider)

    def invite(self, code, headers=None):
        response = client.get(
            f"{INVITES}/{code}", headers=headers or self.account_headers
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    def consent(self, granted=True, invite_code="cy-a", headers=None, **extra):
        data = {
            "choices": [{"purpose": "research", "granted": granted}],
            "policy_version": "1.1",
            "source": "workshop",
            **extra,
        }
        if invite_code is not None:
            data["invite_code"] = invite_code
        return client.post(CONSENTS, headers=headers or self.account_headers, json=data)

    # GET /user/research-invites/{code}

    def test_a_cy_account_can_join(self):
        self.assertEqual(
            self.invite("cy-a"),
            {
                "eligible": True,
                "reason": None,
                "label": "cy-a",
                "identity_providers": ["CY-Cergy"],
                "answered": False,
            },
        )

    def test_unknown_code(self):
        invite = self.invite("nope")

        self.assertFalse(invite["eligible"])
        self.assertEqual(invite["reason"], "INVITE_NOT_FOUND")
        self.assertIsNone(invite["label"])

    def test_study_over(self):
        for code in ("ended-a", "paused-a"):
            with self.subTest(code):
                invite = self.invite(code)
                self.assertEqual(invite["reason"], "STUDY_OVER")
                self.assertIsNone(invite["label"])

    def test_a_guest_must_log_in(self):
        self.verify_token.return_value = None

        invite = self.invite("cy-a", headers=self.guest_headers)

        self.assertFalse(invite["eligible"])
        self.assertEqual(invite["reason"], "ACCOUNT_REQUIRED")
        # the client tells which login the study expects
        self.assertEqual(invite["identity_providers"], ["CY-Cergy"])

    def test_another_login_than_the_studys(self):
        for provider in ("google", None):
            with self.subTest(provider):
                self.login_through(provider)
                invite = self.invite("cy-a")
                self.assertFalse(invite["eligible"])
                self.assertEqual(invite["reason"], "WRONG_IDENTITY_PROVIDER")
                self.assertEqual(invite["label"], "cy-a")

    def test_a_study_without_providers_takes_any_login(self):
        self.login_through(None)

        self.assertTrue(self.invite("open-a")["eligible"])

    def test_answered_once_a_research_choice_is_made_for_the_study(self):
        self.consent(granted=False, invite_code="cy-b")

        self.assertTrue(self.invite("cy-a")["answered"])
        self.assertFalse(self.invite("open-a")["answered"])

    # POST /user/consents with invite_code

    def test_the_research_choice_joins_the_invitation_cohort(self):
        response = self.consent()

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["purposes"]["research"]["granted"])
        self.assertEqual(research_rows(self.s_maker), [("research", True, CY_GROUP)])

    def test_an_invitation_that_cannot_be_used_records_nothing(self):
        cases = {
            "nope": ("google", "INVITE_NOT_FOUND"),
            "ended-a": ("cy-cergy", "STUDY_OVER"),
            "cy-a": ("google", "WRONG_IDENTITY_PROVIDER"),
        }
        for code, (provider, error) in cases.items():
            with self.subTest(code):
                self.login_through(provider)
                response = self.consent(invite_code=code)
                self.assertEqual(response.status_code, 403)
                self.assertEqual(response.json()["detail"]["code"], error)
        self.assertEqual(research_rows(self.s_maker), [])

    def test_a_guest_cannot_use_an_invitation(self):
        self.verify_token.return_value = None

        response = self.consent(headers=self.guest_headers)

        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json()["detail"]["code"], "ACCOUNT_REQUIRED")
        self.assertEqual(research_rows(self.s_maker, GUEST), [])

    def test_an_invite_code_needs_a_research_choice(self):
        response = client.post(
            CONSENTS,
            headers=self.account_headers,
            json={
                "choices": [{"purpose": "audience", "granted": True}],
                "policy_version": "1.1",
                "source": "banner",
                "invite_code": "cy-a",
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_a_withdrawal_without_code_stays_with_the_study(self):
        self.consent()

        response = self.consent(granted=False, invite_code=None, source="preferences")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            research_rows(self.s_maker),
            [("research", True, CY_GROUP), ("research", False, CY_GROUP)],
        )
        # no token check without a code
        self.verify_token.assert_awaited_once()

    def test_a_research_choice_outside_any_study(self):
        self.consent(invite_code=None)

        self.assertEqual(research_rows(self.s_maker), [("research", True, None)])
