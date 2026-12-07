"""Replay frozen RAG requests against each model and thinking configuration."""

import argparse
import asyncio
import fcntl
import json
import os
import random
import ssl
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from app.infra.config import load_env
from app.infra.files import checksum, write_json
from experiments.gigachat4.providers import KEYS, MODELS, URLS
from experiments.gigachat4.run import (
    PROBE_PAYLOAD,
    PROBE_SYSTEM,
    digest,
    generate,
    read_json,
)
from experiments.rag_ab.live import read_checkpoint, run_batches

QWEN = "qwen"
FAMILIES = {
    **{name: (model, URLS[name], KEYS[name]) for name, model in MODELS.items()},
    QWEN: (
        "qwen/qwen4-35b-a3b",
        "https://openrouter.ai/api/v1/chat/completions",
        "OPENROUTER_API_KEY",
    ),
}
PROFILES = {
    "deepseek": {
        "off": {"thinking": {"type": "disabled"}},
        **{effort: {"reasoning_effort": effort} for effort in ("low", "high", "max")},
    },
    "gigachat": {
        "default": {},
        "instant": {"chat_template_kwargs": {"reasoning": False}},
        "reasoning": {"chat_template_kwargs": {"reasoning": True}},
        **{
            effort: {"reasoning_effort": effort}
            for effort in ("none", "low", "medium", "high")
        },
    },
    QWEN: {
        "default": {},
        "off": {"reasoning": {"enabled": False}},
        **{
            effort: {"reasoning": {"effort": effort}}
            for effort in ("low", "high", "xhigh", "minimal", "medium", "max")
        },
    },
}
PROFILE_NAMES = tuple(
    f"{family}-{mode}" for family in PROFILES for mode in PROFILES[family]
)
BATCH_SIZE = {"deepseek": 20, "gigachat": 12, QWEN: 24}
RETRY_STATUS = {408, 429, 500, 502, 503, 504, 529}
CONNECT_ERRORS = {"ConnectError", "ConnectTimeout"}
REPLAY_ERRORS = {"connection": CONNECT_ERRORS, "rate": {"HTTP 429"}}
USAGE_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
    "completion_tokens_details",
    "prompt_tokens_details",
    "cost",
)


@dataclass(frozen=True)
class Candidate:
    name: str
    max_tokens: int
    qwen_route: str
    api_key: str = field(repr=False)

    @property
    def family(self) -> str:
        return self.name.split("-", 1)[0]

    def configuration(self) -> dict:
        family, mode = self.name.split("-", 1)
        options = PROFILES[family][mode]
        request = {
            "model": FAMILIES[family][0],
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "stream": False,
            **options,
        }
        if family == QWEN:
            request["provider"] = {
                "only": [self.qwen_route],
                "require_parameters": True,
                "allow_fallbacks": False,
            }
        if family == "gigachat":
            request.update(
                temperature=0.5,
                top_p=0.95,
                presence_penalty=0,
                provider={"sort": "price"},
            )
        return request

    async def call(self, http: httpx.AsyncClient, system: str, payload: dict) -> dict:
        request = {
            **self.configuration(),
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": json.dumps(
                        payload, ensure_ascii=False, separators=(",", ":")
                    ),
                },
            ],
        }
        endpoint = FAMILIES[self.family][1]
        history = []
        for attempt in range(3):
            try:
                response = await http.post(
                    endpoint,
                    json=request,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                )
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                history.append(f"HTTP {status}")
                if status not in RETRY_STATUS or attempt == 2:
                    return {
                        "error": history[-1],
                        "http_status": status,
                        "attempts": history,
                    }
                retry_after = exc.response.headers.get("Retry-After", "")
                delay = (
                    min(int(retry_after), 60)
                    if retry_after.isdecimal()
                    else 2 ** (attempt + 1)
                )
                await asyncio.sleep(delay)
                continue
            except httpx.RequestError as exc:
                history.append(type(exc).__name__)
                if attempt == 2 or not isinstance(
                    exc, (httpx.ConnectError, httpx.ConnectTimeout)
                ):
                    return {"error": history[-1], "attempts": history}
                await asyncio.sleep(2 ** (attempt + 1))
                continue
            except ssl.SSLError:
                # The request may already have reached the provider when TLS read fails.
                return {"error": "SSLError", "attempts": history}
            return self.unpack(response, history)
        raise AssertionError("request loop exhausted")

    def unpack(self, response: httpx.Response, history: list[str]) -> dict:
        try:
            body = response.json()
            choice = body["choices"][0]
            message = choice["message"]
            usage = body.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            tokens = details.get("reasoning_tokens")
            reasoning = (
                message.get("reasoning") or message.get("reasoning_content") or ""
            )
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                raise TypeError("completion content must be text")
            return {
                "reported_model": body.get("model"),
                "reported_provider": body.get("provider"),
                "finish_reason": choice.get("finish_reason"),
                "usage": {key: usage[key] for key in USAGE_FIELDS if key in usage},
                "reasoning_observed": bool(
                    reasoning or message.get("reasoning_details") or tokens
                ),
                "reasoning_chars": len(reasoning),
                "content": content,
                "attempts": history,
            }
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return {"error": "completion envelope", "attempts": history}


async def preflight(candidate: Candidate, http: httpx.AsyncClient) -> dict:
    result = await candidate.call(http, PROBE_SYSTEM, PROBE_PAYLOAD)
    content = result.pop("content", None)
    try:
        result["probe_answer_correct"] = (
            float(json.loads(content or "")["answer"]) == 27000
        )
    except (ValueError, KeyError, TypeError):
        result["probe_answer_correct"] = False
    return result


def replayable(row: dict, policy: str) -> bool:
    """Replay rows rejected for the given reason, never ones the provider answered."""
    errors = REPLAY_ERRORS[policy]
    if policy == "connection":
        history = row.get("attempts") or []
        return row.get("error") in errors and all(
            attempt in CONNECT_ERRORS for attempt in history
        )
    return row.get("error") in errors


async def run(args: argparse.Namespace) -> None:
    path = args.out / "inputs.json"
    frozen = read_json(path)
    inputs_sha = checksum(path)
    if "cases" in frozen:
        jobs = sorted({(row["request"], row["replicate"]) for row in frozen["cases"]})
        snapshots = frozen["requests"]
    else:
        snapshots = {row["id"]: row for row in frozen["inputs"]}
        jobs = sorted((key, 0) for key in snapshots)
    random.Random(20261205).shuffle(jobs)
    names = args.profile or PROFILE_NAMES
    batch_sizes = {
        **BATCH_SIZE,
        "gigachat": args.gigachat_workers,
        QWEN: args.qwen_workers,
    }
    gates = {family: asyncio.Semaphore(count) for family, count in batch_sizes.items()}
    failures: dict[str, str] = {}
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(args.timeout, connect=8),
        limits=httpx.Limits(max_keepalive_connections=64, keepalive_expiry=120),
        trust_env=False,
    ) as http:

        async def profile(name: str) -> None:
            family = name.split("-", 1)[0]
            key_name = FAMILIES[family][2]
            api_key = os.getenv(key_name)
            if not api_key:
                failures[name] = f"missing {key_name}"
                return
            candidate = Candidate(name, args.max_tokens, args.qwen_route, api_key)
            # Hold the profile lock before touching the marker or the answers: a
            # competing launch with different limits must not overwrite the
            # checkpoint we are about to validate against.
            with (args.out / f".{name}.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise SystemExit(
                        f"{name}: another launch already holds {args.out}"
                    ) from None
                configuration = {
                    "request": candidate.configuration(),
                    "inputs_sha256": inputs_sha,
                    "timeout_s": args.timeout,
                }
                marker = args.out / f"{name}-configuration.json"
                answer_path = args.out / f"{name}-answers.jsonl"
                if marker.exists():
                    previous = read_json(marker)["configuration"]
                    if any(
                        previous.get(key) != value
                        for key, value in configuration.items()
                    ):
                        raise SystemExit(f"{name}: checkpoint configuration changed")
                elif answer_path.exists():
                    raise SystemExit(
                        f"{name}: answers exist without a configuration manifest; "
                        "use a fresh output directory"
                    )
                else:
                    async with gates[family]:
                        proof = await preflight(candidate, http)
                    if (
                        not proof.get("reported_model")
                        or proof.get("finish_reason") != "stop"
                    ):
                        failures[name] = proof.get("error", "incomplete probe")
                        write_json(args.out / f"{name}-preflight-error.json", proof)
                        return
                    write_json(
                        marker, {"configuration": configuration, "preflight": proof}
                    )
                    print(
                        name,
                        "preflight OK",
                        proof["reported_model"],
                        proof.get("reported_provider"),
                        "reasoning observed",
                        proof["reasoning_observed"],
                        flush=True,
                    )

                async def worker(job: tuple[str, int]) -> dict:
                    request_id, replicate = job
                    async with gates[family]:
                        row = await generate(
                            frozen["system"],
                            snapshots[request_id],
                            candidate,
                            http,
                            args.timeout,
                        )
                    return {
                        **row,
                        "replicate": replicate,
                        "family_workers": batch_sizes[family],
                    }

                planned = jobs
                if args.replay:
                    with answer_path.open("r+b") as handle:
                        prior = read_checkpoint(handle)
                    base = {
                        (row["id"], row["replicate"]): row for row in prior
                    }
                    if len(base) != len(prior) or base.keys() != set(jobs):
                        raise ValueError(
                            f"{name}: complete initial run before retry"
                        )
                    for row in prior:
                        expected = digest(
                            [frozen["system"], snapshots[row["id"]]["payload"]]
                        )
                        if row.get("request_sha256") != expected:
                            raise ValueError(
                                f"{name}: initial request changed since freeze"
                            )
                    planned = [
                        key
                        for key, row in base.items()
                        if replayable(row, args.replay)
                    ]
                    answer_path = args.out / f"{name}-{args.replay}-retries.jsonl"
                    if not planned:
                        return
                await run_batches(
                    planned,
                    worker,
                    answer_path,
                    lambda row: (row["id"], row["replicate"]),
                    batch_sizes[family],
                )

        async def watch(name: str) -> None:
            try:
                await profile(name)
            except (Exception, SystemExit) as exc:
                failures[name] = (
                    str(exc) if isinstance(exc, SystemExit) else type(exc).__name__
                )
                frame = traceback.extract_tb(exc.__traceback__)[-1]
                print(
                    name,
                    failures[name],
                    f"{Path(frame.filename).name}:{frame.lineno}",
                    flush=True,
                )

        await asyncio.gather(*(watch(name) for name in names))
    if failures:
        print(json.dumps({"failed_profiles": failures}), flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", action="append", choices=PROFILE_NAMES)
    parser.add_argument("--qwen-route", default="alibaba")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--gigachat-workers", type=int, default=BATCH_SIZE["gigachat"])
    parser.add_argument("--qwen-workers", type=int, default=BATCH_SIZE[QWEN])
    replays = parser.add_mutually_exclusive_group()
    replays.add_argument(
        "--retry-connect",
        action="store_const",
        const="connection",
        dest="replay",
        help="Replay only completed rows that never established a connection",
    )
    replays.add_argument(
        "--retry-rate-limit",
        action="store_const",
        const="rate",
        dest="replay",
        help="Replay only completed rows rejected with HTTP 429",
    )
    args = parser.parse_args()
    if min(args.max_tokens, args.timeout, args.gigachat_workers, args.qwen_workers) < 1:
        parser.error("limits must be positive")
    load_env()
    asyncio.run(run(args))
