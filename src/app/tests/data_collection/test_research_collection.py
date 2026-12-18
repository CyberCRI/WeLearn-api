import unittest
import uuid
from unittest import mock

from fastapi.testclient import TestClient

from src.app.core.config import settings
from src.app.data_collection.services.data_collection import DataCollection, _cache
from src.app.shared.domain.exceptions import SessionNotFoundError
from src.app.shared.infra.consents import add_consents_sync, get_open_study_choices_sync
from src.app.tests.user.test_research_invites import (
    ACCOUNT,
    CY_GROUP,
    CY_OTHER_GROUP,
    GUEST,
    OTHER_GROUP,
    SESSION,
    keycloak_user,
    use_research_db,
)
from src.main import app

MODULE = "src.app.data_collection.services.data_collection"
ENDED_GROUP_CODE = "ended-a"

client = TestClient(app)


async def fake_run_in_threadpool(func, *args, **kwargs):
    return func(*args, **kwargs)


def research(granted: bool, cohort_id=None, user_id=ACCOUNT):
    add_consents_sync(user_id, [("research", granted)], "1.1", "workshop", cohort_id)


def reset_campaign_cache():
    _cache["is_campaign_active"] = None
    _cache["expires"] = None


class OpenStudyChoicesQueryTests(unittest.TestCase):
    def setUp(self):
        self.s_maker = use_research_db(self)

    def ended_group(self):
        from welearn_database.data.models import ResearchCohort

        with self.s_maker() as s:
            return s.query(ResearchCohort).filter_by(code=ENDED_GROUP_CODE).one().id

    def test_no_study(self):
        self.assertEqual(get_open_study_choices_sync(ACCOUNT), [])

    def test_the_latest_choice_of_the_study(self):
        research(True, CY_GROUP)
        self.assertEqual(get_open_study_choices_sync(ACCOUNT), [True])

        # a withdrawal through another group of the same study
        research(False, CY_OTHER_GROUP)
        self.assertEqual(get_open_study_choices_sync(ACCOUNT), [False])
        self.assertEqual(get_open_study_choices_sync(GUEST), [])

    def test_one_choice_per_open_study(self):
        research(True, CY_GROUP)
        research(False, OTHER_GROUP)

        self.assertCountEqual(get_open_study_choices_sync(ACCOUNT), [True, False])

    def test_a_yes_to_an_ended_study_does_not_count(self):
        research(True, self.ended_group())

        self.assertEqual(get_open_study_choices_sync(ACCOUNT), [])

    def test_a_research_choice_outside_any_study_does_not_count(self):
        research(True)

        self.assertEqual(get_open_study_choices_sync(ACCOUNT), [])


class ParticipantCollectionTests(unittest.IsolatedAsyncioTestCase):
    """A study participant on the normal app origin (not a workshop)."""

    def setUp(self):
        for name, kwargs in {
            "run_in_threadpool": {"side_effect": fake_run_in_threadpool},
            "get_current_data_collection_campaign": {
                "return_value": mock.MagicMock(is_active=True)
            },
        }.items():
            patcher = mock.patch(f"{MODULE}.{name}", **kwargs)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.get_user = self._patch("get_user_from_session_id", return_value=ACCOUNT)
        self.choices = self._patch("get_open_study_choices_sync", return_value=[True])
        self.granted = self._patch("has_granted_consent_sync")
        self.write_user_query = self._patch(
            "write_user_query", return_value=(uuid.uuid4(), uuid.uuid4())
        )
        self.write_returned_docs = self._patch("write_returned_docs")
        self.write_chat_answer = self._patch("write_chat_answer")
        self.update_click = self._patch("update_returned_document_click")
        reset_campaign_cache()
        self.addCleanup(reset_campaign_cache)
        self.dc = DataCollection(origin="welearn-demo.learningplanetinstitute.org")

    def _patch(self, name, **kwargs):
        patcher = mock.patch(f"{MODULE}.{name}", **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    async def search(self, session_id=SESSION):
        return await self.dc.register_search_data(session_id, "query", [])

    def test_the_origin_path_is_off(self):
        self.assertTrue(self.dc.is_campaign_active)
        self.assertFalse(self.dc.collects_by_origin)

    async def test_a_yes_is_recorded_whatever_the_consent_checks(self):
        for checks in (False, True):
            with self.subTest(checks=checks):
                with mock.patch(f"{MODULE}.settings.CONSENT_CHECKS_ENABLED", checks):
                    self.assertIsNotNone(await self.search())
        self.get_user.assert_called_with(SESSION)
        self.choices.assert_called_with(ACCOUNT)
        # the participant path reads the study choices, not the global one
        self.granted.assert_not_called()

    async def test_every_kind_of_data_is_recorded(self):
        await self.dc.register_chat_data(SESSION, "q", None, "a", [])
        await self.dc.register_document_click(uuid.uuid4(), uuid.uuid4(), SESSION)

        self.write_user_query.assert_called_once()
        self.write_chat_answer.assert_called_once()
        self.update_click.assert_called_once()

    async def test_nothing_without_a_yes_to_an_open_study(self):
        for choices in ([False], []):
            with self.subTest(choices=choices):
                self.choices.return_value = choices
                self.assertIsNone(await self.search())
                self.assertEqual(
                    await self.dc.register_chat_data(SESSION, "q", None, "a", []),
                    (None, None),
                )
                await self.dc.register_document_click(
                    uuid.uuid4(), uuid.uuid4(), SESSION
                )
        self.write_user_query.assert_not_called()
        self.update_click.assert_not_called()

    async def test_a_missing_or_unknown_session_records_nothing_without_error(self):
        self.assertIsNone(await self.search(session_id=None))

        self.get_user.side_effect = SessionNotFoundError("gone")
        self.assertIsNone(await self.search())

        self.get_user.side_effect = None
        self.get_user.return_value = None
        self.assertIsNone(await self.search())

        self.choices.assert_not_called()
        self.write_user_query.assert_not_called()

    async def test_no_query_without_an_active_campaign(self):
        reset_campaign_cache()
        with mock.patch(
            f"{MODULE}.get_current_data_collection_campaign", return_value=None
        ):
            dc = DataCollection(origin="welearn-demo.learningplanetinstitute.org")

        self.assertIsNone(await dc.register_search_data(SESSION, "query", []))
        self.assertFalse(await dc.research_collection_active(ACCOUNT))
        self.get_user.assert_not_called()
        self.choices.assert_not_called()

    async def test_research_collection_active_for_a_participant(self):
        for choices, active in (([True], True), ([False], True), ([], False)):
            with self.subTest(choices=choices):
                self.choices.return_value = choices
                self.assertIs(await self.dc.research_collection_active(ACCOUNT), active)

    async def test_research_collection_active_on_a_workshop_origin(self):
        dc = DataCollection(origin="workshop.example.com")

        self.assertTrue(await dc.research_collection_active(ACCOUNT))
        self.choices.assert_not_called()


@mock.patch(
    "src.app.shared.infra.security.check_api_key_sync",
    new=mock.MagicMock(return_value=True),
)
class ConsentsOfAParticipantTests(unittest.TestCase):
    """GET /user/consents tells a participant their research choice applies."""

    headers = {
        "X-API-Key": "test",
        "X-Session-Id": str(SESSION),
        "Authorization": "Bearer a.b.c",
    }

    def setUp(self):
        self.s_maker = use_research_db(self)
        reset_campaign_cache()
        self.addCleanup(reset_campaign_cache)
        for patcher in (
            mock.patch(
                "src.app.user.api.router.verify_account_token",
                new_callable=mock.AsyncMock,
                return_value=keycloak_user("cy-cergy"),
            ),
            mock.patch(
                "src.app.user.api.router.resolve_keycloak_user_and_session",
                new_callable=mock.AsyncMock,
                return_value=(ACCOUNT, SESSION),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def research_collection_active(self) -> bool:
        response = client.get(
            f"{settings.API_V1_STR}/user/consents", headers=self.headers
        )
        self.assertEqual(response.status_code, 200)
        return response.json()["research_collection_active"]

    def test_only_after_joining_a_study(self):
        self.assertFalse(self.research_collection_active())

        response = client.post(
            f"{settings.API_V1_STR}/user/consents",
            headers=self.headers,
            json={
                "choices": [{"purpose": "research", "granted": False}],
                "policy_version": "1.1",
                "source": "workshop",
                "invite_code": "cy-a",
            },
        )

        self.assertEqual(response.status_code, 200)
        # a refusal too: the toggle stays so they can change their mind
        self.assertTrue(response.json()["research_collection_active"])
        self.assertTrue(self.research_collection_active())
