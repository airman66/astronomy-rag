import asyncio
import argparse
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import experiments.qwen4.run as run_module
from app.infra.files import checksum
from experiments.gigachat4.run import digest

INPUTS = {
    "configuration": {"frozen": True},
    "system": "SYSTEM",
    "cases": [{"id": "astronomy/q001", "request": "request-1", "replicate": 0}],
    "requests": {
        "request-1": {
            "id": "request-1",
            "payload": {"question": "Q?", "locale": "ru", "requested_mode": "auto"},
            "evidence": [],
            "scope": None,
        }
    },
}


def arguments(out: Path, max_tokens: int) -> argparse.Namespace:
    return argparse.Namespace(
        out=out,
        profile=["qwen-off"],
        max_tokens=max_tokens,
        timeout=180,
        qwen_route="alibaba",
        gigachat_workers=12,
        qwen_workers=24,
        replay=None,
    )


async def fake_preflight(candidate, http) -> dict:
    return {
        "reported_model": "fake",
        "reported_provider": "fake",
        "finish_reason": "stop",
        "reasoning_observed": False,
    }


async def fake_generate(system: str, snapshot: dict, candidate, http, timeout: int) -> dict:
    return {
        "id": snapshot["id"],
        "provider": candidate.name,
        "request_sha256": digest([system, snapshot["payload"]]),
        "reported_model": "fake",
        "finish_reason": "stop",
        "reasoning_observed": False,
        "usage": {},
        "llm_ms": 1.0,
    }


class CheckpointLockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.out = Path(self.folder.name)
        (self.out / "inputs.json").write_text(json.dumps(INPUTS))
        self.environment = mock.patch.dict(
            os.environ, {"OPENROUTER_API_KEY": "fake-test-key"}
        )
        self.environment.start()

    def tearDown(self) -> None:
        self.environment.stop()
        self.folder.cleanup()

    def test_competing_start_is_rejected_before_preflight(self) -> None:
        # The first start holds preflight on an Event with --max-tokens 8192.
        # A second start with 4096 in the same --out must fail at the lock
        # before it ever reaches preflight, and must not overwrite the marker.
        entered = asyncio.Event()
        release = asyncio.Event()
        preflight_limits: list[int] = []

        async def held_preflight(candidate, http) -> dict:
            preflight_limits.append(candidate.max_tokens)
            entered.set()
            await release.wait()
            return await fake_preflight(candidate, http)

        async def scenario() -> str:
            with mock.patch.object(
                run_module, "preflight", held_preflight
            ), mock.patch.object(run_module, "generate", fake_generate):
                winner = asyncio.create_task(run_module.run(arguments(self.out, 8192)))
                await asyncio.wait_for(entered.wait(), timeout=10)
                stream = io.StringIO()
                with contextlib.redirect_stdout(stream):
                    with self.assertRaises(SystemExit):
                        await run_module.run(arguments(self.out, 4096))
                # The loser exited at the lock: preflight saw only the winner.
                self.assertEqual(preflight_limits, [8192])
                release.set()
                await asyncio.wait_for(winner, timeout=10)
            return stream.getvalue()

        output = asyncio.run(scenario())
        self.assertIn("another launch already holds", output)
        marker = json.loads((self.out / "qwen-off-configuration.json").read_text())
        self.assertEqual(marker["configuration"]["request"]["max_tokens"], 8192)
        self.assertEqual(
            [json.loads(line)["id"] for line in
             (self.out / "qwen-off-answers.jsonl").read_text().splitlines()],
            ["request-1"],
        )

    def test_orphan_answers_are_rejected_before_preflight(self) -> None:
        answer = {
            "id": "request-1",
            "replicate": 0,
            "provider": "qwen-off",
            "request_sha256": "stale",
            "llm_ms": 1.0,
        }
        (self.out / "qwen-off-answers.jsonl").write_text(json.dumps(answer) + "\n")
        preflight_calls: list[int] = []

        async def counting_preflight(candidate, http) -> dict:
            preflight_calls.append(candidate.max_tokens)
            return await fake_preflight(candidate, http)

        async def scenario() -> str:
            stream = io.StringIO()
            with mock.patch.object(
                run_module, "preflight", counting_preflight
            ), mock.patch.object(
                run_module, "generate", fake_generate
            ), contextlib.redirect_stdout(stream):
                with self.assertRaises(SystemExit):
                    await run_module.run(arguments(self.out, 8192))
            return stream.getvalue()

        output = asyncio.run(scenario())
        self.assertEqual(preflight_calls, [])
        self.assertIn("answers exist without a configuration manifest", output)
        self.assertFalse((self.out / "qwen-off-configuration.json").exists())

    def test_retry_connect_replays_only_pure_connection_failures(self) -> None:
        # A row whose attempt history includes a provider reply (HTTP 503) must
        # not be resent; a pure connect failure must be. Both rows also pin the
        # frozen request hash, so replay can verify them before any paid call.
        payload = INPUTS["requests"]["request-1"]["payload"]
        expected_sha = digest(["SYSTEM", payload])
        # Two planned keys (a repeated A/B case) so the base run can hold both a
        # mixed-history row and a pure connect row.
        (self.out / "inputs.json").write_text(
            json.dumps(
                {
                    "configuration": {"frozen": True},
                    "system": "SYSTEM",
                    "cases": [
                        {"id": "ab/q1", "request": "request-1", "replicate": 0},
                        {"id": "ab/q1", "request": "request-1", "replicate": 1},
                    ],
                    "requests": {
                        "request-1": INPUTS["requests"]["request-1"]
                    },
                }
            )
        )
        (self.out / "qwen-off-configuration.json").write_text(
            json.dumps(
                {
                    "configuration": {
                        "request": run_module.Candidate(
                            "qwen-off", 8192, "alibaba", "test-key"
                        ).configuration(),
                        "inputs_sha256": checksum(self.out / "inputs.json"),
                        "timeout_s": 180,
                    },
                    "preflight": {},
                }
            )
        )
        base = [
            {
                "id": "request-1",
                "replicate": 0,
                "request_sha256": expected_sha,
                "error": "ConnectError",
                "attempts": ["HTTP 503", "ConnectError", "ConnectError"],
                "llm_ms": 1.0,
            },
            {
                "id": "request-1",
                "replicate": 1,
                "request_sha256": expected_sha,
                "error": "ConnectTimeout",
                "attempts": ["ConnectTimeout"],
                "llm_ms": 1.0,
            },
        ]
        (self.out / "qwen-off-answers.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in base)
        )
        args = arguments(self.out, 8192)
        args.replay = "connection"

        async def scenario() -> None:
            with mock.patch.object(
                run_module, "preflight", fake_preflight
            ), mock.patch.object(run_module, "generate", fake_generate):
                await run_module.run(args)

        asyncio.run(scenario())
        retries = [
            json.loads(line)
            for line in (self.out / "qwen-off-connection-retries.jsonl")
            .read_text()
            .splitlines()
        ]
        self.assertEqual([(row["id"], row["replicate"]) for row in retries], [("request-1", 1)])


if __name__ == "__main__":
    unittest.main()
