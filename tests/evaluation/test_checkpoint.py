"""EVAL-03: checkpoint files keep their on-disk JSONL format after the move."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from app.evaluation import append_row, recover_rows


class CheckpointTests(unittest.TestCase):
    def test_complete_and_truncated_rows_are_recovered_in_place(self):
        """A lost newline is completed; a truncated row is dropped, not kept."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "answers.jsonl"
            with path.open("a+b") as handle:
                append_row(handle, {"id": "a"})
                append_row(handle, {"id": "b"})
                handle.write(b'{"id": "c"')
                handle.flush()
                rows = recover_rows(handle)
                self.assertEqual(rows, [{"id": "a"}, {"id": "b"}])
                handle.seek(0)
                self.assertEqual(handle.read(), b'{"id": "a"}\n{"id": "b"}\n')
                append_row(handle, {"id": "c"})
            self.assertEqual(
                [json.loads(line) for line in path.read_text().splitlines()],
                [{"id": "a"}, {"id": "b"}, {"id": "c"}],
            )

    def test_valid_final_row_without_newline_is_kept(self):
        """A whole row missing only its newline is a committed row."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_bytes(b'{"id": "a"}\n{"id": "b"}')
            with path.open("a+b") as handle:
                self.assertEqual(recover_rows(handle), [{"id": "a"}, {"id": "b"}])


class LiveBatchesTests(unittest.TestCase):
    def test_run_batches_resumes_and_appends_in_the_shared_format(self):
        """The rag_ab runner still resumes after an interrupt with the same rows."""

        async def scenario(root: Path) -> tuple[list[dict], list[dict]]:
            from experiments.rag_ab.live import run_batches

            calls: list[str] = []

            async def worker(key: str) -> dict:
                calls.append(key)
                return {"id": key, "value": key.upper()}

            first = await run_batches(["a", "b"], worker, root / "rows.jsonl", lambda row: row["id"], 2)
            await run_batches(["a", "b", "c"], worker, root / "rows.jsonl", lambda row: row["id"], 2)
            self.assertEqual(calls, ["a", "b", "c"])
            lines = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
            return list(first.values()), lines

        if __import__("importlib").util.find_spec("experiments.rag_ab.live") is None:  # pragma: no cover
            self.skipTest("experiments package unavailable")
        with tempfile.TemporaryDirectory() as directory:
            try:
                first, lines = asyncio.run(scenario(Path(directory)))
            except ImportError as exc:
                self.skipTest(f"experiments unavailable: {exc}")
        self.assertEqual(len(first), 2)
        self.assertEqual([row["id"] for row in lines], ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
