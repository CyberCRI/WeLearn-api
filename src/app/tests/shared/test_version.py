import time
from unittest import TestCase
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from src.app.shared.api import version
from src.app.tests.shared.log_helpers import format_records
from src.main import app


def _session_maker_with(session):
    ctx = MagicMock()
    ctx.__enter__.return_value = session
    ctx.__exit__.return_value = False
    return MagicMock(return_value=ctx)


class ExpectedDbVersionTests(TestCase):
    def test_is_the_head_of_the_installed_welearn_database_package(self):
        expected = version.expected_db_version()

        self.assertIsNotNone(expected)
        self.assertNotIn(",", expected)


class RootVersionTests(TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_reports_the_database_version_it_reads(self):
        session = MagicMock()
        session.execute.return_value.scalar_one_or_none.return_value = "1_5_8"

        with (
            patch(
                "src.app.shared.api.version.session_maker",
                _session_maker_with(session),
            ),
            patch(
                "src.app.shared.api.version.expected_db_version",
                return_value="1_5_8",
            ),
        ):
            response = self.client.get("/", headers={})

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["db_version"], "1_5_8")
        self.assertEqual(body["db_version_expected"], "1_5_8")
        self.assertIn("semver", body)
        self.assertEqual(
            str(session.execute.call_args.args[0]),
            "SELECT version_num FROM public.alembic_version",
        )

    def test_db_version_is_null_when_the_table_is_empty(self):
        session = MagicMock()
        session.execute.return_value.scalar_one_or_none.return_value = None

        with patch(
            "src.app.shared.api.version.session_maker", _session_maker_with(session)
        ):
            response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["db_version"])

    def test_answers_with_null_when_the_database_fails(self):
        session = MagicMock()
        session.execute.side_effect = OperationalError(
            "SELECT version_num", {}, Exception("password=secret host unreachable")
        )

        with (
            patch(
                "src.app.shared.api.version.session_maker",
                _session_maker_with(session),
            ),
            self.assertLogs("src.app.shared.api.version", "WARNING") as logs,
        ):
            response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["db_version"])
        self.assertNotIn("secret", response.text)
        self.assertNotIn("secret", format_records(logs.records))

    def test_answers_with_null_when_the_connection_fails_with_os_error(self):
        maker = MagicMock(side_effect=OSError("connection refused"))

        with patch("src.app.shared.api.version.session_maker", maker):
            response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["db_version"])

    def test_answers_with_null_when_the_database_is_too_slow(self):
        def slow_read():
            time.sleep(0.5)
            return "1_5_8"

        with (
            patch("src.app.shared.api.version.DB_VERSION_TIMEOUT_SECONDS", 0.05),
            patch("src.app.shared.api.version._read_db_version", slow_read),
        ):
            response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["db_version"])
