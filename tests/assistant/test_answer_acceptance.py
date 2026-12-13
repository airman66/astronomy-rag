import unittest
from typing import Any

from experiments.answer_quality.acceptance import ERRORS, blockers


def report() -> dict[str, Any]:
    table = dict(
        n=20,
        both=10,
        only_candidate=7,
        only_baseline=1,
        neither=2,
        interval=dict(lower_pp=1.0, upper_pp=60.0),
    )

    def arm(count: int) -> dict[str, int]:
        return dict(strict=count, grounded=count, success=20, **dict.fromkeys(ERRORS, 0))

    return dict(
        **table,
        grounded=table.copy(),
        variants=dict(baseline=arm(11), candidate=arm(17)),
        review=dict(p_pairs=20, q_pairs=20),
    )


class AcceptanceTests(unittest.TestCase):
    def test_consistent_improvement_passes(self):
        self.assertEqual(blockers(report()), [])

    def test_higher_total_cannot_buy_an_extra_error(self):
        for name in ERRORS:
            data = report()
            data["variants"]["candidate"][name] = 1
            self.assertEqual(blockers(data), [f"{name} increased from 0 to 1"])

    def test_independent_content_interval_is_required(self):
        for lower in (0, -0.5, True, float("nan"), float("inf")):
            data = report()
            data["grounded"]["interval"] = dict(lower_pp=lower, upper_pp=60)
            self.assertTrue(blockers(data))

    def test_partial_or_inconsistent_experiment_fails(self):
        for path, key, value in (
            ((), "n", True),
            ((), "both", 9),
            (("review",), "q_pairs", 19),
            (("variants", "candidate"), "success", 19),
            (("variants", "baseline"), "grounded", 12),
            (("variants", "candidate"), "false_attribution", None),
        ):
            data = report()
            row = data
            for part in path:
                row = row[part]
            row[key] = value
            self.assertTrue(blockers(data))
        self.assertTrue(blockers({}))
