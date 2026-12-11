import unittest
from uuid import uuid4

from pydantic import ValidationError

from src.app.shared.domain.impact_attribution import ImpactAttribution


class ImpactAttributionTests(unittest.TestCase):
    def test_account_and_guest_metadata(self):
        user_id = uuid4()
        for kind in ("account", "guest"):
            with self.subTest(kind=kind):
                attribution = ImpactAttribution(
                    principal_kind=kind, welearn_user_id=user_id
                )
                self.assertEqual(
                    attribution.trace_metadata(),
                    {"principal_kind": kind, "welearn_user_id": str(user_id)},
                )

    def test_unattributed_metadata_omits_user_id(self):
        attribution = ImpactAttribution(principal_kind="unattributed")
        self.assertEqual(
            attribution.trace_metadata(),
            {"principal_kind": "unattributed"},
        )

    def test_inconsistent_or_invalid_identity_is_rejected(self):
        user_id = uuid4()
        cases = [
            {"principal_kind": "account"},
            {"principal_kind": "guest", "welearn_user_id": "not-a-uuid"},
            {
                "principal_kind": "unattributed",
                "welearn_user_id": user_id,
            },
            {
                "principal_kind": "unattributed",
                "unattributed_reason": "identity_conflict",
            },
        ]
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValidationError):
                ImpactAttribution.model_validate(case)
