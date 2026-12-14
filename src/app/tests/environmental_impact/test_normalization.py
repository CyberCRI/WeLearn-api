import copy
import unittest
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import patch
from uuid import UUID, uuid4

from ecologits.estimations import text_impacts
from ecologits.utils.range_value import RangeValue
from pydantic import ValidationError

from src.app.environmental_impact.domain.models import (
    ImpactBounds,
    ImpactRunInput,
    ImpactSource,
    MetricEstimate,
    NormalizedImpactRun,
)
from src.app.environmental_impact.services import normalization
from src.app.environmental_impact.services.normalization import (
    ImpactRunRejectedError,
    normalize_impact_run,
)


def model_run():
    return {
        "id": str(uuid4()),
        "trace_id": str(uuid4()),
        "project_id": "11111111-2222-4333-8444-555555555555",
        "run_type": "llm",
        "start_time": "2026-12-14T12:00:00+02:00",
        "end_time": "2026-12-14T12:00:01+02:00",
        "error": None,
        "metadata": {
            "ls_provider": "mistral",
            "component": "chat_agent",
            "principal_kind": "account",
            "welearn_user_id": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
            "ecologits": {
                "energy": {"value": 0.000001, "unit": "kWh"},
                "gwp": {"value": 0.0000001, "unit": "kgCO2eq"},
                "wcf": {"value": 0.00001, "unit": "L"},
            },
        },
    }


class ImpactNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.source = ImpactSource(
            project_id=UUID("11111111-2222-4333-8444-555555555555"),
            environment="test",
            tracking_started_at=datetime(2026, 12, 1, tzinfo=UTC),
        )
        self.run = model_run()
        self.metadata = self.run["metadata"]
        logger_patch = patch.object(normalization, "logger")
        self.logger = logger_patch.start()
        self.addCleanup(logger_patch.stop)

    def normalize(self):
        return normalize_impact_run(self.run, source=self.source)

    def test_points_use_decimal_bounds_and_only_allowlisted_data_is_retained(self):
        private = "private@example.org Bearer secret session-private"
        self.run.update(inputs={"query": private}, outputs={"answer": private})
        self.metadata.update(
            owner_user_id=str(uuid4()),
            course_title=private,
            session_id=private,
            environment="prod",
        )
        self.metadata["ecologits"]["usage"] = {"energy": {"value": 999, "unit": "kWh"}}
        self.metadata["ecologits"]["embodied"] = {
            "energy": {"value": 999, "unit": "kWh"}
        }
        original = copy.deepcopy(self.run)

        result = self.normalize()

        self.assertEqual(self.run, original)
        self.assertEqual(result.run_id, UUID(self.run["id"]))
        self.assertEqual(result.trace_id, UUID(self.run["trace_id"]))
        self.assertEqual(result.source, self.source)
        self.assertEqual(result.started_at, datetime(2026, 12, 14, 10, tzinfo=UTC))
        self.assertEqual(result.ended_at, result.started_at + timedelta(seconds=1))
        self.assertEqual(result.attribution_status, "valid")
        self.assertEqual(
            result.attribution.trace_metadata(),
            {
                "principal_kind": "account",
                "welearn_user_id": self.metadata["welearn_user_id"],
            },
        )
        for metric, expected in (
            (result.energy_kwh, "0.000001"),
            (result.gwp_kgco2e, "0.0000001"),
            (result.water_l, "0.00001"),
        ):
            self.assertEqual(metric.status, "available")
            self.assertEqual(metric.bounds.minimum, Decimal(expected))
            self.assertEqual(metric.bounds.maximum, Decimal(expected))
        serialized = result.model_dump_json()
        self.assertNotIn(private, serialized)
        self.assertNotIn("owner_user_id", serialized)
        self.assertNotIn("usage", serialized)
        self.assertNotIn("embodied", serialized)
        self.assertEqual(NormalizedImpactRun.model_validate_json(serialized), result)

    def test_preserves_ecologits_ranges_zero_and_very_small_values(self):
        payload = self.metadata["ecologits"]
        payload["energy"]["value"] = RangeValue(min=0.1, max=0.3).model_dump(
            mode="json"
        )
        payload["gwp"]["value"] = Decimal("1e-50")
        payload["wcf"]["value"] = 0

        result = self.normalize()

        self.assertEqual(
            result.energy_kwh.bounds,
            ImpactBounds(minimum=Decimal("0.1"), maximum=Decimal("0.3")),
        )
        self.assertEqual(result.gwp_kgco2e.bounds.minimum, Decimal("1e-50"))
        self.assertEqual(result.water_l.status, "available")
        self.assertEqual(result.water_l.bounds.minimum, Decimal(0))

    def test_current_ecologits_serializer_is_accepted(self):
        payload = text_impacts(
            model_name="mistralai/mistral-small-latest",
            provider="mistralai",
            input_tokens=10,
            output_tokens=3,
            request_latency=1,
        ).model_dump(mode="json", exclude_none=True)
        self.metadata["ecologits"] = payload

        result = self.normalize()

        for name, estimate in (
            ("energy", result.energy_kwh),
            ("gwp", result.gwp_kgco2e),
            ("wcf", result.water_l),
        ):
            self.assertEqual(estimate.status, "available")
            self.assertEqual(
                estimate.bounds.minimum, Decimal(str(payload[name]["value"]))
            )

    def test_guest_and_unattributed_keep_the_recorded_principal_kind(self):
        for kind in ("guest", "unattributed"):
            with self.subTest(kind=kind):
                self.metadata["principal_kind"] = kind
                if kind == "unattributed":
                    self.metadata.pop("welearn_user_id")
                result = self.normalize()
                self.assertEqual(result.attribution_status, "valid")
                self.assertEqual(result.attribution.principal_kind, kind)
                if kind == "unattributed":
                    self.assertEqual(
                        result.attribution.trace_metadata(), {"principal_kind": kind}
                    )

    def test_bad_identity_is_not_replaced_by_owner_or_guest_identity(self):
        cases = [
            ({}, "missing"),
            ({"principal_kind": "account"}, "invalid"),
            ({"welearn_user_id": str(uuid4())}, "invalid"),
            ({"principal_kind": "guest", "welearn_user_id": "private-user"}, "invalid"),
            (
                {"principal_kind": "unattributed", "welearn_user_id": str(uuid4())},
                "invalid",
            ),
            ({"principal_kind": "unattributed", "welearn_user_id": None}, "invalid"),
            ({"principal_kind": "other", "welearn_user_id": str(uuid4())}, "invalid"),
        ]
        for fields, expected in cases:
            with self.subTest(fields=fields):
                self.metadata.pop("principal_kind", None)
                self.metadata.pop("welearn_user_id", None)
                self.metadata.update(fields, owner_user_id=str(uuid4()))
                result = self.normalize()
                self.assertEqual(result.attribution_status, expected)
                self.assertIsNone(result.attribution)
                self.assertEqual(result.energy_kwh.status, "available")
        self.logger.warning.assert_called()
        self.assertNotIn("private-user", str(self.logger.mock_calls))

    def test_source_errors_and_warnings_are_codes_not_messages(self):
        private = "private@example.org secret"
        self.metadata["ecologits"] = {
            "energy": {"value": 0.1, "unit": "kWh"},
            "warnings": [{"code": "model-approximation", "message": private}],
            "errors": [{"code": "model-not-registered", "message": private}],
            "error": "missing_token_usage",
        }

        result = self.normalize()

        self.assertEqual(result.warning_codes, ("model-approximation",))
        self.assertEqual(
            result.error_codes, ("model-not-registered", "missing_token_usage")
        )
        self.assertEqual(result.energy_kwh.status, "available")
        self.assertEqual(result.gwp_kgco2e.status, "error")
        self.assertIsNone(result.gwp_kgco2e.bounds)
        self.assertEqual(result.water_l.issue, "source_error")
        self.assertNotIn(private, result.model_dump_json())

    def test_missing_and_malformed_payloads_are_not_zero(self):
        for present, payload, expected in (
            (False, None, "missing"),
            (True, None, "invalid"),
            (True, [], "invalid"),
            (True, "private-payload", "invalid"),
            (True, {}, "missing"),
        ):
            with self.subTest(present=present, payload=payload):
                self.metadata.pop("ecologits", None)
                if present:
                    self.metadata["ecologits"] = payload
                result = self.normalize()
                for estimate in (result.energy_kwh, result.gwp_kgco2e, result.water_l):
                    self.assertEqual(estimate.status, expected)
                    self.assertIsNone(estimate.bounds)
        self.assertNotIn("private-payload", str(self.logger.mock_calls))

    def test_invalid_metric_does_not_discard_other_estimates(self):
        for value in (
            True,
            False,
            "0.1",
            None,
            -1,
            float("nan"),
            float("inf"),
            Decimal("NaN"),
            Decimal("-Infinity"),
            {"min": 0.1},
            {"min": 0.3, "max": 0.1},
            {"min": False, "max": 1},
            {"min": 0.1, "max": 1, "mean": 0.5},
        ):
            with self.subTest(value=value):
                self.metadata["ecologits"]["energy"]["value"] = value
                result = self.normalize()
                self.assertEqual(result.energy_kwh.status, "invalid")
                self.assertIsNone(result.energy_kwh.bounds)
                self.assertEqual(result.gwp_kgco2e.status, "available")
                self.assertEqual(result.water_l.status, "available")

    def test_units_and_top_level_metrics_are_required(self):
        self.metadata["ecologits"]["energy"]["unit"] = "MWh"
        self.metadata["ecologits"]["gwp"]["unit"] = "gCO2eq"
        self.metadata["ecologits"].pop("wcf")
        self.metadata["ecologits"]["usage"] = {"wcf": {"value": 1, "unit": "L"}}

        result = self.normalize()

        self.assertEqual(result.energy_kwh.issue, "unsupported_unit")
        self.assertEqual(result.gwp_kgco2e.issue, "unsupported_unit")
        self.assertEqual(result.water_l.status, "missing")
        self.assertIsNone(result.water_l.bounds)

    def test_invalid_diagnostics_are_visible_without_leaking_their_contents(self):
        private = "private@example.org Bearer secret"
        for key, value, issue in (
            ("warnings", [{"code": private}], "invalid_warnings"),
            ("errors", {"code": "not-a-list"}, "invalid_errors"),
            ("error", private, "invalid_error"),
            (
                "warnings",
                [{"code": f"warning-{n}"} for n in range(33)],
                "invalid_warnings",
            ),
        ):
            with self.subTest(key=key):
                payload = self.metadata["ecologits"]
                payload.pop("warnings", None)
                payload.pop("errors", None)
                payload.pop("error", None)
                payload[key] = value
                result = self.normalize()
                self.assertIn(issue, result.diagnostic_issues)
                self.assertEqual(result.energy_kwh.status, "available")
                self.assertNotIn(private, result.model_dump_json())
        self.assertNotIn(private, str(self.logger.mock_calls))

    def test_each_covered_operation_can_be_identified(self):
        cases = [
            ({"component": "chat_agent"}, "chat"),
            ({"operation": "extract_files_summaries"}, "file_extraction"),
            (
                {"component": "tutor_syllabus", "agent": "FeedbackAgent"},
                "syllabus_feedback",
            ),
            *(
                ({"component": "tutor_syllabus", "agent": agent}, "syllabus")
                for agent in (
                    "SinglePassSyllabus",
                    "UniversityTeacherAgent",
                    "SDGExpertAgent",
                    "PedagogicalEngineerAgent",
                )
            ),
            *(
                ({"prompt": prompt}, prompt)
                for prompt in (
                    "read",
                    "read_outline",
                    "ideas",
                    "selection",
                    "adaptation",
                    "verification",
                )
            ),
        ]
        for fields, expected in cases:
            with self.subTest(fields=fields):
                self.metadata.pop("component", None)
                self.metadata.pop("agent", None)
                self.metadata.pop("operation", None)
                self.metadata.pop("prompt", None)
                self.metadata.update(fields)
                self.assertEqual(self.normalize().operation, expected)

    def test_out_of_scope_and_invalid_envelopes_have_bounded_rejections(self):
        cases = [
            ({"id": "private-id"}, {}, "invalid_run"),
            ({"start_time": "2026-12-14T10:00:00"}, {}, "invalid_run"),
            ({"project_id": str(uuid4())}, {}, "project_mismatch"),
            ({"run_type": "chain"}, {}, "not_model_run"),
            ({"end_time": None}, {}, "run_incomplete"),
            ({"end_time": "2026-12-14T09:00:00Z"}, {}, "invalid_timestamps"),
            ({"start_time": "2026-11-30T10:00:00Z"}, {}, "outside_tracking_period"),
            ({}, {"ls_provider": "openai"}, "unsupported_provider"),
            ({}, {"component": "baml"}, "unsupported_operation"),
        ]
        for fields, metadata, expected in cases:
            with self.subTest(expected=expected):
                run = copy.deepcopy(self.run)
                run.update(fields)
                run["metadata"].update(metadata)
                with self.assertRaises(ImpactRunRejectedError) as error:
                    normalize_impact_run(run, source=self.source)
                self.assertEqual(error.exception.code, expected)
                self.assertEqual(str(error.exception), expected)
        self.assertNotIn("private-id", str(self.logger.mock_calls))

    def test_model_error_does_not_discard_a_recorded_estimate(self):
        self.run["error"] = "private-provider-error"
        result = self.normalize()
        self.assertTrue(result.model_has_error)
        self.assertEqual(result.energy_kwh.status, "available")
        self.assertNotIn("private-provider-error", result.model_dump_json())

    def test_typed_input_is_supported_and_output_invariants_are_enforced(self):
        result = normalize_impact_run(
            ImpactRunInput.model_validate(self.run), source=self.source
        )
        for fields in (
            {"attribution_status": "invalid"},
            {"started_at": self.source.tracking_started_at - timedelta(seconds=1)},
            {"ended_at": result.started_at - timedelta(seconds=1)},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                NormalizedImpactRun.model_validate({**result.model_dump(), **fields})
        for fields in (
            {"status": "available"},
            {
                "status": "missing",
                "bounds": {"minimum": 0, "maximum": 0},
                "issue": "missing_metric",
            },
        ):
            with self.subTest(fields=fields), self.assertRaises(ValidationError):
                MetricEstimate.model_validate(fields)
