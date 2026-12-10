"""EVAL-01: a failing boundary case reports its ID, code and partial result."""

import asyncio
import os
import unittest
from typing import Any
from unittest.mock import patch

from app.llm.client import Completion
from app.llm.errors import LLMNotConfigured, LLMUnavailable
from scripts.evaluation import scope


class FakeClient:
    """LLM client stub that records closes and can fail selected questions."""

    def __init__(self, outcomes: dict[str, object]) -> None:
        self.outcomes = outcomes
        self.closes = 0
        self.asked: list[str] = []

    def validate(self) -> None:
        """Pretend the profile is configured."""

    async def aclose(self) -> None:
        """Count closes; the CLI must close the client exactly once."""
        self.closes += 1

    async def complete(self, system: str, payload: dict[str, Any], **kwargs: object) -> Completion:
        """Return a canned answer or raise the scheduled failure."""
        del system, kwargs
        question = payload["question"]
        self.asked.append(question)
        outcome = self.outcomes.get(question, answer_with("general"))
        if isinstance(outcome, BaseException):
            raise outcome
        assert isinstance(outcome, Completion)
        return outcome


def answer_with(mode: str) -> Completion:
    return Completion(
        {
            "mode": mode,
            "coverage": "complete",
            "article_fallback": "default",
            "article_reference": None,
            "definition_id": None,
            "blocks": [],
        },
        "fixture",
    )


class ScopeCaseTests(unittest.TestCase):
    def run_scope(self, client: FakeClient, *, in_scope=("A?",), out_of_scope=("B?",), deadline=5.0):
        output: list[str] = []
        with patch.dict(os.environ, {"ASSISTANT_DEADLINE": str(deadline)}):
            with self.assertRaises(SystemExit) as raised:
                asyncio.run(
                    scope.run(
                        client=client,
                        in_scope=in_scope,
                        out_of_scope=out_of_scope,
                        output=output.append,
                    )
                )
        return raised.exception.code, output

    def test_status_case_failure_reports_id_and_keeps_later_results(self):
        """A 402 on the first question names it and still grades the rest."""
        error = LLMUnavailable("LLM request failed: HTTP 402", usage={})
        error.status = 402  # type: ignore[attr-defined]
        client = FakeClient({"B?": error})
        code, output = self.run_scope(client)
        self.assertEqual(code, 1)
        self.assertEqual(
            output[0], "FAIL out-1 (out_of_scope): error: LLM request failed: HTTP 402 (HTTP 402)"
        )
        self.assertEqual(output[-1], "Scope evaluation: 1/2 correct")
        self.assertEqual(client.asked, ["A?", "B?"])
        self.assertEqual(client.closes, 1)

    def test_per_case_deadline_fails_only_that_case(self):
        """A slow answer fails its own case; the run keeps the rest."""
        client = FakeClient({"B?": asyncio.TimeoutError()})
        code, output = self.run_scope(client)
        self.assertEqual(code, 1)
        self.assertEqual(output[0], "FAIL out-1 (out_of_scope): error: deadline")
        self.assertEqual(output[-1], "Scope evaluation: 1/2 correct")
        self.assertEqual(client.closes, 1)

    def test_unconfigured_account_stops_with_code_and_one_close(self):
        """A missing key aborts before asking and closes the client once."""
        client = FakeClient({})
        with (
            patch.object(client, "validate", side_effect=LLMNotConfigured("DEEPSEEK_API_KEY is required")),
            patch.dict(os.environ, {"ASSISTANT_DEADLINE": "5"}),
        ):
            with self.assertRaises(SystemExit) as raised:
                asyncio.run(scope.run(client=client, in_scope=("A?",), out_of_scope=()))
        self.assertEqual(str(raised.exception), "DEEPSEEK_API_KEY is required")
        self.assertEqual(client.asked, [])
        self.assertEqual(client.closes, 1)

    def test_total_deadline_stops_the_run_instead_of_multiplying(self):
        """One overall deadline covers every case, not a budget per question."""
        called: list[str] = []

        async def slow(question: str, locale: str) -> str:
            called.append(question)
            if question == "B?":
                await asyncio.sleep(30)
            return "in_scope"

        async def main() -> list[scope.Outcome]:
            runner = scope.ScopeRunner(slow, deadline=0.05, clock=asyncio.get_running_loop().time)
            return await runner.run(scope.cases(("A?", "B?", "C?"), ()))

        first, timed_out, skipped = asyncio.run(main())
        self.assertTrue(first.passed)
        self.assertEqual(timed_out.case.id, "in-2")
        self.assertEqual(timed_out.error, "deadline (0.05s) exceeded")
        self.assertEqual(skipped.case.id, "in-3")
        self.assertEqual(skipped.error, "not run after deadline")
        self.assertEqual(scope.report([first, timed_out, skipped])[0], "Scope evaluation: 1/3 correct")
        self.assertEqual(called, ["A?", "B?"])


class ScopeReportTests(unittest.TestCase):
    def test_report_keeps_order_and_summary(self):
        """Legacy diagnostic lines keep their shape and order."""
        results = [
            scope.Outcome(scope.Case("in-1", "A?", "in_scope"), actual="in_scope"),
            scope.Outcome(scope.Case("out-1", "B?", "out_of_scope"), actual="in_scope"),
        ]
        summary, failures = scope.report(results)
        self.assertEqual(summary, "Scope evaluation: 1/2 correct")
        self.assertEqual(failures, ["FAIL out-1 (out_of_scope): got in_scope: B?"])
        self.assertEqual([case.id for case in scope.cases(("x",), ("y",))], ["in-1", "out-1"])


if __name__ == "__main__":
    unittest.main()
