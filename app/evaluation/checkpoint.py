"""Append-only JSON-lines checkpoints for resumable experiment runs.

A checkpoint keeps one JSON object per line. Every completed row is flushed
before the next request starts, so an interrupted run resumes from the same
records; a final line without a newline is either a complete record whose
newline was lost or a truncated write, and both cases are recovered here.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any, BinaryIO, cast


def recover_rows(handle: BinaryIO) -> list[dict[str, Any]]:
    """Read a checkpoint, trimming or completing an interrupted final line.

    Complete lines are parsed. A trailing line that is valid JSON is kept and
    terminated with a newline; an unparsable trailing line is truncated, since
    it never held a committed row.
    """
    handle.seek(0)
    lines = handle.readlines()
    tail = lines.pop() if lines and not lines[-1].endswith(b"\n") else None
    rows = [json.loads(line) for line in lines]
    if tail is None:
        return rows
    try:
        rows.append(json.loads(tail))
    except (json.JSONDecodeError, UnicodeDecodeError):
        handle.truncate(handle.tell() - len(tail))
    else:
        handle.write(b"\n")
    return rows


def append_row(handle: BinaryIO, row: dict[str, Any]) -> None:
    """Write one row as a line and flush it before the run continues."""
    handle.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    handle.flush()


async def run_batches[Key, Row](
    keys: Sequence[Key],
    worker: Callable[[Key], Awaitable[Row]],
    out: Path,
    key_of: Callable[[Row], Key],
    concurrency: int,
) -> dict[Key, Row]:
    """Process requested keys with bounded concurrency, reusing committed rows."""
    if concurrency < 1:
        raise ValueError("Checkpoint concurrency must be positive")
    with out.open("a+b") as handle:
        existing: list[Row] = cast(list[Row], recover_rows(handle))
        by_key: dict[Key, Row] = {key_of(row): row for row in existing}
        if len(by_key) != len(existing) or not by_key.keys() <= set(keys):
            raise ValueError(f"Unexpected or duplicate checkpoint keys: {out}")
        pending = [key for key in keys if key not in by_key]

        async def save(key: Key) -> None:
            row = await worker(key)
            assert key_of(row) == key
            by_key[key] = row
            append_row(handle, cast(dict[str, Any], row))

        for offset in range(0, len(pending), concurrency):
            results = await asyncio.gather(
                *(save(key) for key in pending[offset : offset + concurrency]),
                return_exceptions=True,
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            progress = min(offset + concurrency, len(pending))
            if progress % 20 < concurrency or progress == len(pending):
                print(out.name, progress, "/", len(pending), flush=True)
    return by_key
