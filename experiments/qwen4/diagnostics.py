"""Reproduce the Qwen instant recipe and the DeepSeek max truncation follow-ups."""

import argparse
import asyncio
import fcntl
import os
import random
from collections import Counter
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import httpx

from app.assistant.service import ModelReply
from app.evaluation import recover_rows
from app.evaluation.artifacts import frozen_digest as digest
from app.evaluation.artifacts import read_json
from app.evaluation.checkpoint import run_batches
from app.evaluation.runner import generate
from app.infra.config import load_env
from app.infra.files import checksum, write_json
from app.llm.transport import LLMTransport
from experiments.qwen4.audit import checkpoint_rows
from experiments.qwen4.run import Candidate, transport_for


@dataclass(frozen=True)
class Recipe(Candidate):
    """Configuration and state for the recipe."""
    settings: dict[str, Any] = field(default_factory=dict)

    def configuration(self) -> dict[str, Any]:
        """Return the configuration for the current recipe operation."""
        return {**super().configuration(), **self.settings}


def read_rows(path: Path) -> list[dict[str, Any]]:
    """Read the rows."""
    if not path.exists():
        return []
    with path.open("r+b") as handle:
        return recover_rows(handle)


def manifest_path(path: Path) -> Path:
    """Return the manifest path for the current diagnostics operation."""
    return path.with_name(path.name + ".manifest.json")


def manifest(
    out: Path,
    candidate: Candidate,
    sample: Sequence[str | tuple[str, int]],
    base_run: Path | None = None,
) -> dict[str, Any]:
    """Return the manifest for the current diagnostics operation."""
    return {
        "version": 1,
        "inputs_sha256": checksum(out / "inputs.json"),
        "configuration": candidate.configuration(),
        "sample": sorted(
            (list(key) if isinstance(key, tuple) else key for key in sample), key=repr
        ),
        "base_run_sha256": checksum(base_run) if base_run and base_run.exists() else None,
    }


def verify_checkpoint(
    out: Path,
    path: Path,
    candidate: Candidate,
    sample: Sequence[str | tuple[str, int]],
    request_of: Callable[[str], str],
    base_run: Path | None = None,
) -> None:
    """Verify the checkpoint."""
    proof = manifest(out, candidate, sample, base_run)
    proof_path = manifest_path(path)
    nonempty = path.exists() and path.stat().st_size > 0
    if nonempty and not proof_path.exists():
        raise ValueError(
            f"{path}: unverified diagnostic checkpoint without a manifest; "
            "copy inputs.json and the baseline into a fresh --out directory"
        )
    if proof_path.exists() and read_json(proof_path) != proof:
        raise ValueError(
            f"{path}: checkpoint provenance changed (inputs, request options, "
            "sample or base run); copy inputs.json and the baseline into a "
            "fresh --out directory"
        )
    if not proof_path.exists():
        write_json(proof_path, proof)
        return
    for row in read_rows(path):
        if row.get("request_sha256") != request_of(row["id"]):
            raise ValueError(
                f"{path}: stale row {row['id']!r} has a different request hash; "
                "copy inputs.json and the baseline into a fresh --out directory"
            )


async def run_verified(
    out: Path,
    candidate: Candidate,
    path: Path,
    sample: Sequence[str | tuple[str, int]],
    key_of: Callable[[dict[str, Any]], str | tuple[str, int]],
    request_of: Callable[[str], str],
    worker: Callable[[Any], Awaitable[dict[str, Any]]],
    concurrency: int,
    base_run: Path | None = None,
) -> dict[str | tuple[str, int], dict[str, Any]]:
    """Run the verified."""
    verify_checkpoint(out, path, candidate, sample, request_of, base_run)
    return await run_batches(sample, worker, path, key_of, concurrency)


@contextmanager
def diagnostics_lock(out: Path) -> Generator[None]:
    """Return the diagnostics lock for the current diagnostics operation."""
    with (out / ".diagnostics.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"{lock.name}: another diagnostics run is active")
        yield


def usage_cost(row: Mapping[str, Any]) -> float:
    """Reported cost of one result row, zero when the provider omits it."""
    usage = row.get("usage")
    if not isinstance(usage, dict):
        return 0.0
    raw_cost: Any = cast("dict[str, Any]", usage).get("cost")
    return float(raw_cost) if isinstance(raw_cost, (int, float)) else 0.0


def usage_tokens(row: Mapping[str, Any]) -> int:
    """Reported completion tokens of one result row, zero when absent."""
    usage = row.get("usage")
    if not isinstance(usage, dict):
        return 0
    typed: dict[str, Any] = cast("dict[str, Any]", usage)
    raw_tokens: Any = typed.get("completion_tokens")
    return int(raw_tokens) if isinstance(raw_tokens, int) else 0


async def qwen(
    out: Path, frozen: dict[str, Any], http: httpx.AsyncClient | LLMTransport
) -> None:
    """Return the Qwen for the current diagnostics operation."""
    sampling: dict[str, Any] = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
    schema: dict[str, Any] = {
        "type": "json_schema",
        "json_schema": {
            "name": "astronomy_reply",
            "strict": True,
            "schema": ModelReply.model_json_schema(),
        },
    }
    profiles: dict[str, dict[str, Any]] = {
        "api-default": {},
        "instant-guide": sampling,
        "instant-guide-schema": {**sampling, "response_format": schema},
    }
    astronomy: list[str] = sorted(
        {
            case["request"]
            for case in frozen["cases"]
            if case["id"].startswith("astronomy/")
        }
    )
    sample = random.Random(7412026).sample(astronomy, 24)
    stats: dict[str, dict[str, Any]] = {}
    for name, options in profiles.items():
        candidate = Recipe(
            "qwen-off", 8192, "alibaba", os.environ["OPENROUTER_API_KEY"], options
        )

        async def call(key: str) -> dict[str, Any]:
            return await generate(
                frozen["system"], frozen["requests"][key], candidate, http, 100
            )

        results = await run_verified(
            out,
            candidate,
            out / f"qwen-json-recipe-{name}.jsonl",
            sample,
            lambda row: row["id"],
            lambda rid: digest(
                [frozen["system"], frozen["requests"][rid]["payload"]]
            ),
            call,
            6,
        )
        stats[name] = {
            "outcomes": dict(
                Counter(row.get("error") or "ok" for row in results.values())
            ),
            "provider": dict(
                Counter(
                    row["reported_provider"]
                    for row in results.values()
                    if row.get("reported_provider")
                )
            ),
            "reasoning_observed": sum(
                row.get("reasoning_observed") is True for row in results.values()
            ),
            "cost_usd_reported": round(sum(usage_cost(row) for row in results.values()), 8),
        }
    write_json(out / "qwen-json-recipes.json", stats)


async def deepseek(
    out: Path, frozen: dict[str, Any], http: httpx.AsyncClient | LLMTransport
) -> None:
    """Return the deepseek for the current diagnostics operation."""
    base = out / "deepseek-max-answers.jsonl"
    candidate = Candidate(
        "deepseek-max", 32768, "alibaba", os.environ["DEEPSEEK_API_KEY"]
    )
    base_config = read_json(out / "deepseek-max-configuration.json")["configuration"]
    if base_config["inputs_sha256"] != checksum(out / "inputs.json"):
        raise ValueError(
            "DeepSeek base run uses different frozen inputs; copy inputs.json and "
            "the baseline into a fresh --out directory"
        )
    base_candidate = Candidate(
        "deepseek-max",
        base_config["request"]["max_tokens"],
        "alibaba",
        os.environ["DEEPSEEK_API_KEY"],
    )
    if base_config["request"] != base_candidate.configuration():
        raise ValueError(
            "DeepSeek base run uses a different configuration; copy inputs.json and "
            "the baseline into a fresh --out directory"
        )
    rows = checkpoint_rows(base, partial=False)
    intended = {(case["request"], case["replicate"]) for case in frozen["cases"]}
    if rows.keys() != intended:
        raise ValueError("Complete the DeepSeek max run before replaying truncations")
    for (rid, _replicate), row in rows.items():
        if row.get("request_sha256") != digest(
            [frozen["system"], frozen["requests"][rid]["payload"]]
        ):
            raise ValueError(
                f"{base.name}: stale row {rid!r}; copy inputs.json and the baseline "
                "into a fresh --out directory"
            )
    sample = sorted(
        key for key, row in rows.items() if row.get("finish_reason") == "length"
    )

    async def call(key: tuple[str, int]) -> dict[str, Any]:
        row = await generate(
            frozen["system"], frozen["requests"][key[0]], candidate, http, 300
        )
        return {**row, "replicate": key[1]}

    results = await run_verified(
        out,
        candidate,
        out / "deepseek-max-32768-answers.jsonl",
        sample,
        lambda row: (row["id"], row["replicate"]),
        lambda rid: digest([frozen["system"], frozen["requests"][rid]["payload"]]),
        call,
        10,
        base_run=base,
    )
    write_json(
        out / "deepseek-max-tail.json",
        {
            "sample": len(sample),
            "outcomes": dict(
                Counter(row.get("error") or "ok" for row in results.values())
            ),
            "completion_tokens": sum(usage_tokens(row) for row in results.values()),
        },
    )


async def run(out: Path, diagnostic: str) -> None:
    """Return the run for the current diagnostics operation."""
    frozen = read_json(out / "inputs.json")
    limit = 300 if diagnostic == "deepseek" else 100
    with diagnostics_lock(out):
        async with transport_for(
            diagnostic,
            read_timeout=limit,
            connect_timeout=8,
            limits=httpx.Limits(keepalive_expiry=120),
        ) as http:
            await {"deepseek": deepseek, "qwen": qwen}[diagnostic](out, frozen, http)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic", choices=("deepseek", "qwen"))
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="fresh output directory; copy inputs.json (and the DeepSeek baseline) into it",
    )
    args = parser.parse_args()
    load_env()
    asyncio.run(run(args.out, args.diagnostic))
