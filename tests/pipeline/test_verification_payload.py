"""The independent verifier receives identical fields from every execution path."""

import unittest

from scripts.translation_review.proposals import validate_verification, verification_item


class VerificationPayloadTests(unittest.TestCase):
    def test_online_and_offline_verification_share_the_review_contract(self):
        unit_id = "0123456789abcdef0123456789abcdef"
        units = {
            unit_id: {
                "context_record": "term:1",
                "kinds": ["definition", "heading"],
                "en": "Star",
                "ru": "Стар",
                "target_ru_title": "Звезда",
            }
        }
        records = {"term:1": {"locales": {"en": {"title": "Star"}}}}
        review = {
            "unit": unit_id,
            "corrected_ru": "Звезда",
            "issues": [{"type": "terminology", "note": "Incorrect term"}],
        }

        item = verification_item(review, units, records)
        proposal_id = item.pop("proposal_sha256")
        self.assertEqual(
            item,
            {
                "id": unit_id,
                "kind": "definition/heading",
                "term_en": "Star",
                "en": "Star",
                "ru_current": "Стар",
                "ru_proposed": "Звезда",
                "reviewer_issues": review["issues"],
                "target_ru_title": "Звезда",
            },
        )

        self.assertRegex(proposal_id, r"^[0-9a-f]{64}$")
        self.assertEqual(proposal_id, verification_item(review, units, records)["proposal_sha256"])
        new_item = verification_item({**review, "corrected_ru": "Светило"}, units, records)
        self.assertNotEqual(proposal_id, new_item["proposal_sha256"])

    def test_rejects_missing_duplicate_and_stale_results(self):
        expected = {"unit": "a" * 64}
        accepted = {"id": "unit", "proposal_sha256": "a" * 64, "decision": "accept"}
        self.assertEqual(validate_verification([accepted], expected), {"unit": accepted})
        for result in ([], [accepted, accepted], [{**accepted, "proposal_sha256": "b" * 64}]):
            with self.subTest(result=result), self.assertRaises(ValueError):
                validate_verification(result, expected)

    def test_optional_target_title_is_included_as_null(self):
        units = {
            "full-id": {"context_record": "term:1", "kinds": ["heading"], "en": "Sky", "ru": "Небо"}
        }
        records = {"term:1": {"locales": {"en": {"title": "Star"}}}}
        review = {"unit": "full-id", "corrected_ru": "Свод", "issues": []}

        self.assertIsNone(verification_item(review, units, records)["target_ru_title"])
