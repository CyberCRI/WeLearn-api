import os
import unittest
from unittest.mock import patch

from psycopg.conninfo import conninfo_to_dict
from pydantic import ValidationError

from src.app.core.config import Settings, settings
from src.app.shared.utils.dependencies import get_settings


class PostgresConninfoTests(unittest.TestCase):
    def _settings(self, **overrides):
        return get_settings().model_copy(update=overrides)

    def test_password_with_url_special_characters_round_trips(self):
        # "%Og" made psycopg fail with "invalid percent-encoded token" in a URL (B-12)
        password = "p%Og#:@/{x}<>$ 'q'\\z"
        settings = self._settings(
            PG_USER="welearn",
            PG_PASSWORD=password,
            PG_HOST="db.example",
            PG_PORT="5432",
            PG_DATABASE="welearn_dev",
        )

        params = conninfo_to_dict(settings.postgres_conninfo())

        self.assertEqual(
            params,
            {
                "host": "db.example",
                "port": "5432",
                "dbname": "welearn_dev",
                "user": "welearn",
                "password": password,
            },
        )

    def test_unset_values_are_left_out(self):
        settings = self._settings(
            PG_USER=None,
            PG_PASSWORD=None,
            PG_HOST=None,
            PG_PORT=None,
            PG_DATABASE="welearn_dev",
        )

        self.assertEqual(
            conninfo_to_dict(settings.postgres_conninfo()), {"dbname": "welearn_dev"}
        )


class EmbeddingModelsToPreloadTests(unittest.TestCase):
    def test_default_preloads_the_multilingual_model(self):
        default = Settings.model_fields["EMBEDDING_MODELS_TO_PRELOAD"].default
        self.assertEqual(default, ["granite-embedding-107m-multilingual"])

    def test_env_value_is_read_as_a_json_list(self):
        for raw, expected in (
            ("[]", []),
            ('["model-a", "model-b"]', ["model-a", "model-b"]),
        ):
            with (
                self.subTest(raw=raw),
                patch.dict(os.environ, {"EMBEDDING_MODELS_TO_PRELOAD": raw}),
            ):
                self.assertEqual(Settings().EMBEDDING_MODELS_TO_PRELOAD, expected)


class EnvironmentalImpactSettingsTests(unittest.TestCase):
    def test_unconfigured_reporting_starts_disabled_without_a_source(self):
        with patch.dict(os.environ):
            os.environ.pop("ENVIRONMENTAL_IMPACT_ENABLED", None)
            os.environ.pop("IMPACT_SOURCE_ENVIRONMENT", None)
            configured = Settings(_env_file=None)

        self.assertFalse(configured.ENVIRONMENTAL_IMPACT_ENABLED)
        self.assertIsNone(configured.IMPACT_SOURCE_ENVIRONMENT)

    def test_enabled_reporting_requires_an_explicit_source_despite_env(self):
        with self.assertRaises(ValidationError) as ctx:
            Settings(
                _env_file=None,
                ENVIRONMENTAL_IMPACT_ENABLED=True,
                IMPACT_SOURCE_ENVIRONMENT=None,
            )

        self.assertEqual(
            ctx.exception.errors()[0]["loc"], ("IMPACT_SOURCE_ENVIRONMENT",)
        )
        self.assertNotIn("PG_PASSWORD", str(ctx.exception))

    def test_env_config_preserves_the_explicit_case_sensitive_source(self):
        with patch.dict(
            os.environ,
            {
                "ENVIRONMENTAL_IMPACT_ENABLED": "true",
                "IMPACT_SOURCE_ENVIRONMENT": "Approved_Source-2",
                "ENV": "development",
            },
        ):
            configured = Settings(_env_file=None)

        self.assertTrue(configured.ENVIRONMENTAL_IMPACT_ENABLED)
        self.assertEqual(configured.IMPACT_SOURCE_ENVIRONMENT, "Approved_Source-2")
        self.assertEqual(configured.ENV, "development")

    def test_source_names_use_the_same_contract_as_the_worker(self):
        for invalid in ("", " ", "../production", "prod\n", "a" * 65, "prod\u00e9", 42):
            with self.subTest(source=invalid):
                with self.assertRaises(ValidationError):
                    Settings(
                        _env_file=None,
                        ENVIRONMENTAL_IMPACT_ENABLED=True,
                        IMPACT_SOURCE_ENVIRONMENT=invalid,
                    )


class ApiVersionTests(unittest.TestCase):
    def test_default_is_dev(self):
        # run from the source, without the value CI bakes into the image
        self.assertEqual(Settings.model_fields["APP_VERSION"].default, "dev")

    def test_reports_the_version_from_the_env(self):
        with patch.dict(os.environ, {"APP_VERSION": "v0.8.0"}):
            settings = Settings()

        self.assertEqual(settings.get_api_version()["semver"], "v0.8.0")

    def test_root_route_and_openapi_info_report_it(self):
        from fastapi.testclient import TestClient

        from src.main import app

        # no `with`: the lifespan (models, database) is not needed here
        with patch("src.app.shared.api.version._read_db_version", return_value="1_5_8"):
            response = TestClient(app).get("/")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["semver"], settings.APP_VERSION)
        self.assertEqual(app.openapi()["info"]["version"], settings.APP_VERSION)
