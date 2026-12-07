"""Reproduce the Qwen instant recipe and the DeepSeek max truncation follow-ups."""

import argparse
import asyncio
import os
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from app.assistant.service import ModelReply
from app.infra.config import load_env
from app.infra.files import write_json
from experiments.gigachat4.run import generate, read_json
from experiments.qwen4.audit import checkpoint_rows
from experiments.qwen4.run import Candidate
from experiments.rag_ab.live import run_batches


@dataclass(frozen=True)
class Recipe(Candidate):
    settings: dict = field(default_factory=dict)

    def configuration(self) -> dict:
        return {**super().configuration(), **self.settings}


async def qwen(out: Path, frozen: dict, http: httpx.AsyncClient) -> None:
    sampling = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "astronomy_reply",
            "strict": True,
            "schema": ModelReply.model_json_schema(),
        },
    }
    profiles = {
        "api-default": {},
        "instant-guide": sampling,
        "instant-guide-schema": {**sampling, "response_format": schema},
    }
    astronomy = sorted(
        {
            case["request"]
            for case in frozen["cases"]
            if case["id"].startswith("astronomy/")
        }
    )
    sample = random.Random(7412026).sample(astronomy, 24)
    stats = {}
    for name, options in profiles.items():
        candidate = Recipe(
            "qwen-off", 8192, "alibaba", os.environ["OPENROUTER_API_KEY"], options
        )

        async def call(key: str) -> dict:
            return await generate(
                frozen["system"], frozen["requests"][key], candidate, http, 100
            )

        results = await run_batches(
            sample,
            call,
            out / f"qwen-json-recipe-{name}.jsonl",
            lambda row: row["id"],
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
            "cost_usd_reported": round(
                sum(
                    (row.get("usage") or {}).get("cost", 0) for row in results.values()
                ),
                8,
            ),
        }
    write_json(out / "qwen-json-recipes.json", stats)


async def deepseek(out: Path, frozen: dict, http: httpx.AsyncClient) -> None:
    rows = checkpoint_rows(out / "deepseek-max-answers.jsonl", partial=False)
    intended = {(case["request"], case["replicate"]) for case in frozen["cases"]}
    if rows.keys() != intended:
        raise ValueError("Complete the DeepSeek max run before replaying truncations")
    sample = sorted(
        key for key, row in rows.items() if row.get("finish_reason") == "length"
    )
    candidate = Candidate(
        "deepseek-max", 32768, "alibaba", os.environ["DEEPSEEK_API_KEY"]
    )

    async def call(key: tuple[str, int]) -> dict:
        row = await generate(
            frozen["system"], frozen["requests"][key[0]], candidate, http, 300
        )
        return {**row, "replicate": key[1]}

    results = await run_batches(
        sample,
        call,
        out / "deepseek-max-32768-answers.jsonl",
        lambda row: (row["id"], row["replicate"]),
        10,
    )
    write_json(
        out / "deepseek-max-tail.json",
        {
            "sample": len(sample),
            "outcomes": dict(
                Counter(row.get("error") or "ok" for row in results.values())
            ),
            "completion_tokens": sum(
                (row.get("usage") or {}).get("completion_tokens", 0)
                for row in results.values()
            ),
        },
    )


async def run(out: Path, diagnostic: str) -> None:
    frozen = read_json(out / "inputs.json")
    limit = 300 if diagnostic == "deepseek" else 100
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(limit, connect=8),
        limits=httpx.Limits(keepalive_expiry=120),
        trust_env=False,
    ) as http:
        await {"deepseek": deepseek, "qwen": qwen}[diagnostic](out, frozen, http)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic", choices=("deepseek", "qwen"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    load_env()
    asyncio.run(run(args.out, args.diagnostic))
