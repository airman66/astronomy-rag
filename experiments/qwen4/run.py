"""Replay frozen RAG requests against each model and thinking configuration."""

import argparse
import asyncio
import fcntl
import json
import os
import random
import traceback
from collections.abc import Mapping
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from app.evaluation import recover_rows
from app.evaluation.checkpoint import run_batches
from app.infra.config import load_env
from app.infra.files import checksum, write_json
from app.llm.protocols import LLMResponseError, build_payload, decode_response
from app.llm.transport import LLMSSLError, LLMTransport, LLMTransportError
from experiments.gigachat4.providers import KEYS, MODELS, URLS
from experiments.gigachat4.run import (
    PROBE_PAYLOAD,
    PROBE_SYSTEM,
    digest,
    generate,
    read_json,
)

QWEN = "qwen"
FAMILIES = {
    **{name: (model, URLS[name], KEYS[name]) for name, model in MODELS.items()},
    QWEN: (
        "qwen/qwen4-35b-a3b",
        "https://openrouter.ai/api/v1/chat/completions",
        "OPENROUTER_API_KEY",
    ),
}
PROVIDERS = {"deepseek": "deepseek", "gigachat": "cloud_ru", QWEN: "openrouter"}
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


def transport_for(
    family: str,
    *,
    read_timeout: float = 60.0,
    connect_timeout: float = 5.0,
    limits: httpx.Limits | None = None,
    async_client: httpx.AsyncClient | None = None,
) -> LLMTransport:
    """Return the transport for for the current run operation."""
    return LLMTransport(
        provider=PROVIDERS[family],
        api_type="openai_chat",
        read_timeout=read_timeout,
        connect_timeout=connect_timeout,
        trust_env=False,
        limits=limits,
        async_client=async_client,
    )


@dataclass(frozen=True)
class Candidate:
    """Configuration and state for the candidate."""
    name: str
    max_tokens: int
    qwen_route: str
    api_key: str = field(repr=False)

    @property
    def family(self) -> str:
        """Return the family for the current candidate operation."""
        return self.name.split("-", 1)[0]

    def configuration(self) -> dict[str, Any]:
        """Return the configuration for the current candidate operation."""
        family, mode = self.name.split("-", 1)
        options = PROFILES[family][mode]
        request: dict[str, Any] = {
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

    async def call(
        self,
        http: httpx.AsyncClient | LLMTransport,
        system: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Call the configured candidate and preserve its reported diagnostics."""
        if isinstance(http, LLMTransport):
            transport = http
            timeout = None
        else:
            transport = transport_for(self.family, async_client=http)
            timeout = http.timeout
        request = build_payload(
            "openai_chat",
            FAMILIES[self.family][0],
            system,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            self.max_tokens,
            params=self.configuration(),
        )
        endpoint = FAMILIES[self.family][1]
        history: list[str] = []
        for attempt in range(3):
            try:
                response = await transport.post(
                    endpoint,
                    json=request,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    timeout=timeout,
                )
            except LLMSSLError:
                return {"error": "SSLError", "attempts": history}
            except LLMTransportError as exc:
                history.append(exc.error_class)
                if attempt == 2 or exc.error_class not in CONNECT_ERRORS:
                    return {"error": history[-1], "attempts": history}
                await asyncio.sleep(2 ** (attempt + 1))
                continue
            if not response.is_success:
                status = response.status_code
                history.append(f"HTTP {status}")
                if status not in RETRY_STATUS or attempt == 2:
                    return {
                        "error": history[-1],
                        "http_status": status,
                        "attempts": history,
                    }
                retry_after = response.headers.get("Retry-After", "")
                delay = (
                    min(int(retry_after), 60)
                    if retry_after.isdecimal()
                    else 2 ** (attempt + 1)
                )
                await asyncio.sleep(delay)
                continue
            return self.unpack(response, history)
        raise AssertionError("request loop exhausted")

    def unpack(
        self, response: httpx.Response, history: list[str]
    ) -> dict[str, Any]:
        """Return the unpack for the current candidate operation."""
        try:
            body: dict[str, Any] = response.json()
            result = decode_response("openai_chat", body, FAMILIES[self.family][0])
            message = body["choices"][0]["message"]
            return {
                "reported_model": body.get("model"),
                "reported_provider": result.reported_provider,
                "finish_reason": result.finish_reason,
                "usage": {key: result.usage[key] for key in USAGE_FIELDS if key in result.usage},
                "reasoning_observed": result.reasoning_observed,
                "reasoning_chars": result.reasoning_chars,
                "content": message.get("content"),
                "attempts": history,
            }
        except (LLMResponseError, AttributeError, IndexError, KeyError, TypeError, ValueError):
            return {"error": "completion envelope", "attempts": history}


async def preflight(
    candidate: Candidate, http: httpx.AsyncClient | LLMTransport
) -> dict[str, Any]:
    """Return the preflight for the current run operation."""
    result = await candidate.call(http, PROBE_SYSTEM, PROBE_PAYLOAD)
    content = result.pop("content", None)
    try:
        result["probe_answer_correct"] = (
            float(json.loads(content or "")["answer"]) == 27000
        )
    except (ValueError, KeyError, TypeError):
        result["probe_answer_correct"] = False
    return result


def replayable(row: Mapping[str, Any], policy: str) -> bool:
    """Replay rows rejected for the given reason, never ones the provider answered."""
    errors = REPLAY_ERRORS[policy]
    if policy == "connection":
        history: list[Any] = list(row.get("attempts") or [])
        return row.get("error") in errors and all(
            attempt in CONNECT_ERRORS for attempt in history
        )
    return row.get("error") in errors


async def run(args: argparse.Namespace) -> None:
    """Return the run for the current run operation."""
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
    async with AsyncExitStack() as stack:
        transports = {
            family: await stack.enter_async_context(
                transport_for(
                    family,
                    read_timeout=args.timeout,
                    connect_timeout=8,
                    limits=httpx.Limits(
                        max_keepalive_connections=64, keepalive_expiry=120
                    ),
                )
            )
            for family in dict.fromkeys(name.split("-", 1)[0] for name in names)
        }

        async def profile(name: str) -> None:
            family = name.split("-", 1)[0]
            http = transports[family]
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

                async def worker(job: tuple[str, int]) -> dict[str, Any]:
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
                        prior = recover_rows(handle)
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
