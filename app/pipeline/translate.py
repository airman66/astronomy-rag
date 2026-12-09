"""Resumable EN→RU translation for normalized Astro4Edu records.

Every record is edited in a copy: missing RU containers are created, cached
translations and model answers are applied, the copy is validated, and only a
valid copy is planned for a canonical commit. The HTTP calls happen outside the
commit lock; the lock is taken once for the planned writes and re-checks that
the records did not change meanwhile, so an interrupted or conflicting batch
leaves the bytes on disk untouched.

The LLM layer is :mod:`app.llm`: a profile selects the endpoint, and this
module owns the translation prompt, budget, JSON contract and retry policy.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, cast

from app.infra.config import ROOT, data_directory, load_env
from app.infra.files import write_json
from app.llm.client import (
    CallSpec,
    Completion,
    CompletionClient,
    LLMClient,
    RetryPolicy,
)
from app.llm.errors import ResponseFormatError
from app.llm.profiles import profile_from_env, with_profile
from app.llm.transport import LLMTransport
from app.pipeline.transactions import Replacement, canonical_commit
from app.pipeline.translation_fields import (
    apply_translation,
    ensure_translation_fields,
    fields,
)

DATA = data_directory(ROOT / "data")
TERMS = DATA / "processed/terms"
TRANSLATION_CACHE = DATA / "processed/.translation-cache.json"
MODEL = "deepseek-flash"
API_URL = "https://api.deepseek.com/chat/completions"
NUMBER_RE = re.compile(r"(?<!\d)\d+(?:[.,]\d+)*(?!\d)")
UNIT_RE = re.compile(r"(?<=\d)(?:\s*(?:%|°[CFK]|km|cm|mm|AU|ly|pc|kg|M☉|R☉)|\s+(?:s|min|h|yr|g|m)\b)")
NUMBER_SPAN_RE = re.compile(
    r"(?<!\d)\d+(?:[.,\u00a0\u202f ]\d+)*(?:\s*(?:%|°[CFK]|km|cm|mm|AU|ly|pc|kg|M☉|R☉)"
    r"|\s+(?:s|min|h|yr|g|m)\b)?"
)
MARKER_RE = re.compile(r"⟦Q\d+⟧")
ROMAN_RE = re.compile(r"(?<!\w)(?:IV|IX|VI{0,3}|V|I{2,3}|X|L|C|D|M)(?!\w)")
LAYOUT_RE = re.compile(r"https?://[^\s<>]+|\n+|" + NUMBER_SPAN_RE.pattern + "|" + ROMAN_RE.pattern)
CACHE: dict[str, str] = {}
CACHE_LOCK = threading.Lock()

DEFAULT_PARAMS: dict[str, Any] = {
    "temperature": 0.1,
    "thinking": {"type": "disabled"},
    "response_format": {"type": "json_object"},
}
PROMPT = (
    "Translate every provided English astronomy/education string into natural, accurate Russian. "
    "Return ONLY a JSON object mapping each id to its translation. The context is metadata for "
    "disambiguating terminology, not text to translate; never include it in the answer. "
    "Preserve IDs, all numbers, symbols, units, URLs, markup-like tokens, and meaning. "
    "Keep every ⟦Q0⟧-style protected token unchanged; it represents a source number, unit, URL "
    "or line break. Translate labels, alt text, and captions. Do not omit, summarize, "
    "or leave English words untranslated unless they are proper names/acronyms."
)


class _PayloadVisitor:
    """Validate one raw answer; the retry loop turns a ``ValueError`` into a retry."""

    def __init__(self) -> None:
        self.raw: dict[str, str] | None = None

    def __call__(self, data: Any) -> dict[str, str]:
        if not isinstance(data, dict):
            raise ValueError("Model response must map ids to non-empty strings")
        items = cast(dict[Any, Any], data)
        if not all(
            isinstance(key, str) and isinstance(value, str) and value.strip() for key, value in items.items()
        ):
            raise ValueError("Model response must map ids to non-empty strings")
        mapping = cast(dict[str, str], items)
        self.raw = mapping
        return mapping


class TranslationSettings:
    """Scenario settings for translation, layered on the selected profile.

    The profile owns the endpoint, protocol, authorization and connection; this
    object owns the model, budget, JSON retry, attempts and the fields the
    translation prompt and its protected tokens expect. ``reload`` may replace
    the environment mapping, so a CLI call outside a pytest patch keeps working.
    """

    def __init__(
        self,
        *,
        provider: str = "deepseek",
        model: str = MODEL,
        max_tokens: int = 8192,
        attempts: int = 5,
        base_delay: float = 1.0,
        max_delay: float = 16.0,
        read_timeout: float = 300.0,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize the translation settings with its configured dependencies."""
        self.provider = provider
        self.model = model
        self.max_tokens = max_tokens
        self.params: dict[str, Any] = dict(DEFAULT_PARAMS if params is None else params)
        self.read_timeout = read_timeout
        self.retry = RetryPolicy(max(attempts, 1), base_delay, max_delay)

    @classmethod
    def from_env(cls, provider: str = "deepseek", environ: Mapping[str, str] | None = None) -> Any:
        """Translation settings for ``provider`` from ``ASSISTANT_PROVIDER`` and its keys."""
        env = dict(os.environ if environ is None else environ)
        env.setdefault("ASSISTANT_PROVIDER", provider)
        profile = profile_from_env(env)
        model = MODEL if provider == "deepseek" and profile.model == "deepseek-flash" else profile.model
        return cls(provider=provider, model=model, read_timeout=max(300.0, profile.read_timeout))

    def spec(self) -> CallSpec:
        """Scenario layer: budget, JSON retry and the answer validator."""
        return CallSpec(max_tokens=self.max_tokens, params=self.params, retry=self.retry)


TRANSLATION_SPEC = TranslationSettings()


def _profile(settings: TranslationSettings | None, environ: Mapping[str, str] | None = None) -> Any:
    """Resolve the endpoint profile for a translation run.

    An explicit provider or environment asks the registry; a bare default keeps
    the historical DeepSeek chat endpoint, then reads the key lazily so the CLI
    fails with a message instead of at import time.
    """
    env = dict(os.environ if environ is None else environ)
    asked = env.get("ASSISTANT_PROVIDER")
    if (settings is None or settings.provider == "deepseek") and not asked:
        key = env.get("DEEPSEEK_API_KEY", "").strip()
        base = profile_from_env({**env, "ASSISTANT_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": key or "unset"})
        return with_profile(base, endpoint=API_URL, api_type="openai_chat")
    provider = settings.provider if settings is not None else "deepseek"
    return profile_from_env({**env, "ASSISTANT_PROVIDER": asked or provider})


def translation_cache_key(text: str, context: str) -> str:
    """A translation is scoped to its source record and field, not just its words."""
    digest = hashlib.sha256(json.dumps([context, text], ensure_ascii=False).encode()).hexdigest()
    return f"v2:{digest}"


def protected_tokens(text: str) -> list[str]:
    """Numbers and units that survive translation unchanged."""
    # Grouping separators may change to spaces; decimal comma and point are equivalent.
    normalized = re.sub(r"(?<=\d)[\u00a0\u202f ](?=\d{3}(?:\D|$))", "", text)
    normalized = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", normalized)
    numbers = [value.replace(",", ".") for value in NUMBER_RE.findall(normalized)]
    units = [value.strip() for value in UNIT_RE.findall(normalized)]
    return [f"N:{value}" for value in numbers] + [f"U:{value}" for value in units]


def string_slots(record: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return missing Russian translations in the order used for batch requests."""
    slots: list[tuple[str, str, str]] = []
    categories: list[tuple[str, str, str]] = []
    for field in fields(record):
        if field["ru"].strip() or field.get("media_reviewed"):
            continue
        slot = field["en_path"], field["en"], field["ru_path"]
        if field["kind"] == "category":
            categories.append(slot)
        else:
            slots.append(slot)
    return slots + categories


def validate_parity(record: dict[str, Any], *, complete: bool = False) -> None:
    """EN and RU copies must address the same blocks and fields."""
    en = record.get("locales", {}).get("en", {})
    ru = record.get("locales", {}).get("ru", {})
    en_blocks, ru_blocks = en.get("blocks", {}), ru.get("blocks", {})
    if set(en_blocks) != set(ru_blocks):
        raise ValueError(f"Locale block ID mismatch: en={sorted(en_blocks)}, ru={sorted(ru_blocks)}")
    for block_id, source in en_blocks.items():
        if set(source) != set(ru_blocks[block_id]):
            raise ValueError(f"Locale field mismatch in block {block_id}")
    if complete and len(en.get("aliases", [])) != len(ru.get("aliases", [])):
        raise ValueError("Locale alias count mismatch")
    if complete:
        metadata = record.get("metadata", {})
        if len(metadata.get("categories", [])) != len(metadata.get("categories_ru", [])):
            raise ValueError("Category translation count mismatch")


def translate_batch(
    items: list[dict[str, str]],
    key: str | None = None,
    client: CompletionClient | None = None,
    *,
    settings: TranslationSettings | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Translate one batch of ``{"id", "text", "context"}`` items.

    ``key`` is kept for callers that pass a legacy API key explicitly; the
    profile reads it from the environment when given. Protected numbers, units,
    URLs and line breaks are masked in every mode and verified after the reply.
    """
    resolved: dict[str, str] = {}
    unique: dict[tuple[str, str], str] = {}
    for item in items:
        source = item["text"]
        context = item.get("context", "")
        cached = CACHE.get(translation_cache_key(source, context))
        if cached is not None:
            resolved[item["id"]] = cached
        else:
            unique.setdefault((source, context), f"u{len(unique)}")
    if not unique:
        return resolved
    source_by_id = {identifier: pair for pair, identifier in unique.items()}
    request_items: list[dict[str, str]] = []
    markers: dict[str, dict[str, str]] = {}
    for (source, context), identifier in unique.items():
        masked, markers[identifier] = _mask_layout(source)
        request_items.append({"id": identifier, "text": masked, "context": context})
    settings = settings or TRANSLATION_SPEC
    visitor = _PayloadVisitor()
    spec = CallSpec(
        max_tokens=settings.max_tokens,
        params=settings.params,
        visitor=visitor,
        retry=settings.retry,
        model=settings.model,
    )
    payload: dict[str, Any] = {"items": request_items}
    if client is not None:
        completion = _call_client(client, payload, spec)
    else:
        env = dict(os.environ if environ is None else environ)
        if key is not None:
            env_key = "RUNPOD_API_KEY" if settings.provider == "runpod" else "DEEPSEEK_API_KEY"
            env[env_key] = key
        profile = with_profile(_profile(settings, env), model=settings.model)
        completion = LLMClient(profile, transport=build_transport(profile)).complete_sync(
            PROMPT,
            payload,
            spec=spec,
        )
    return _finish_batch(items, completion, request_items, markers, source_by_id, unique)


def build_transport(profile: Any) -> LLMTransport:
    """The shared transport for a translation profile; the seam for local providers."""
    explicit = profile.proxy_mode is not None
    return LLMTransport(
        provider=profile.provider,
        api_type=profile.api_type,
        proxy=profile.proxy if explicit else None,
        verify=profile.ssl_context or True,
        read_timeout=profile.read_timeout,
        connect_timeout=profile.read_timeout,
    )


def _call_client(client: CompletionClient, payload: dict[str, Any], spec: CallSpec) -> Completion:
    """Use the client's synchronous call; a sync-only stand-in is accepted too."""
    sync_call = getattr(client, "complete_sync", None)
    if callable(sync_call):
        completion = sync_call(PROMPT, payload, spec=spec)
        return cast(Completion, completion)
    result: object = client.complete(PROMPT, payload)
    if hasattr(result, "__await__"):
        raise TypeError("translate_batch needs a synchronous completion client")
    return cast(Completion, result)


def _mask_layout(source: str) -> tuple[str, dict[str, str]]:
    """Replace numbers, units, URLs and line breaks with stable ``⟦Qn⟧`` markers."""
    replacements: dict[str, str] = {}

    def mask(match: re.Match[str]) -> str:
        marker = f"⟦Q{len(replacements)}⟧"
        replacements[marker] = match.group(0)
        return marker

    return LAYOUT_RE.sub(mask, source), replacements


def _finish_batch(
    items: list[dict[str, str]],
    completion: Completion,
    request_items: list[dict[str, str]],
    markers: dict[str, dict[str, str]],
    source_by_id: dict[str, tuple[str, str]],
    unique: dict[tuple[str, str], str],
) -> dict[str, str]:
    """Unmask and verify one answered batch, then cache it."""
    raw: object = completion.data
    if not isinstance(raw, dict):
        raise ResponseFormatError("Model response keys/values do not match request", completion.usage)
    data = cast(dict[str, Any], raw)
    if set(data) != {item["id"] for item in request_items} or not all(
        isinstance(value, str) and value.strip() for value in data.values()
    ):
        raise ResponseFormatError("Model response keys/values do not match request", completion.usage)
    checked: dict[str, str] = {}
    for item in request_items:
        identifier = item["id"]
        expected = markers[identifier]
        value = cast(str, data[identifier])
        # The same failure class as the client's format errors, so callers see one contract.
        if sorted(MARKER_RE.findall(value)) != sorted(expected):
            raise ResponseFormatError(
                f"Protected number/unit markers changed for {identifier}",
                usage=completion.usage,
            )
        for marker, original in expected.items():
            value = value.replace(marker, original)
        source, _context = source_by_id[identifier]
        before = protected_tokens(source)
        after = protected_tokens(value)
        if before != after:
            raise ResponseFormatError(
                f"Numeric/unit token mismatch for {identifier}: {before!r} != {after!r}",
                completion.usage,
            )
        checked[identifier] = value
    with CACHE_LOCK:
        for (source, context), identifier in unique.items():
            CACHE[translation_cache_key(source, context)] = checked[identifier]
        write_json(TRANSLATION_CACHE, CACHE)
    resolved: dict[str, str] = {}
    for item in items:
        cached = CACHE.get(translation_cache_key(item["text"], item.get("context", "")))
        if cached is None:
            raise ResponseFormatError(f"missing translation for {item['id']}", completion.usage)
        resolved[item["id"]] = cached
    return resolved


def _writable_copy(record: dict[str, Any]) -> dict[str, Any]:
    """Edit a copy: create the RU containers, validate, and hand it back only if valid."""
    candidate = copy.deepcopy(record)
    ensure_translation_fields(candidate)
    validate_parity(candidate)
    return candidate


def _destinations(record: dict[str, Any]) -> dict[tuple[str, str], str]:
    """Every missing translation slot as ``(source, context) -> ru path`` of this record."""
    locale_en = record.get("locales", {}).get("en", {})
    destinations: dict[tuple[str, str], str] = {}
    for source_path, source, target in string_slots(record):
        context = f"{record['id']} | {locale_en.get('title', '')} | {source_path}"
        destinations[(source, context)] = target
    return destinations


class TranslationRun:
    """Edits one record in a copy and remembers the RU paths it owns."""

    def __init__(self, path: Path, original: dict[str, Any]) -> None:
        """Initialize the translation run with its configured dependencies."""
        self.path = path
        self.original = original
        self.record_id = str(original.get("id") or path.stem)
        self.record = _writable_copy(original)
        self.targets = _destinations(self.record)
        self.reviewed = self.record.get("review", {}).get("status") == "reviewed"

    def apply_cached(self) -> int:
        """Fill every slot whose source is already cached; return the count."""
        written = 0
        for (text, context), target in self.targets.items():
            cached = CACHE.get(translation_cache_key(text, context))
            if cached is not None:
                apply_translation(self.record, target, cached)
                written += 1
        return written

    def apply(self, translations: Mapping[tuple[str, str], str]) -> None:
        """Write the answers for the given source keys."""
        for pair in translations:
            target = self.targets.get(pair)
            if target is not None:
                apply_translation(self.record, target, translations[pair])

    def validate(self) -> None:
        """Ask the common client to validate the translation profile without calling the model."""
        remaining = len(string_slots(self.record))
        validate_parity(self.record, complete=remaining == 0)

    def replacement(self) -> Replacement | None:
        """Build the canonical replacement from the original and copied record."""
        return (
            None
            if self.record == self.original
            else Replacement(
                path=self.path,
                record_id=self.record_id,
                old=self.original,
                new=self.record,
            )
        )


def commit_records(runs: list[TranslationRun]) -> None:
    """Validate every prepared copy, then publish the changed ones in one lock."""
    replacements: list[Replacement] = []
    for run in runs:
        if run.reviewed:
            continue
        run.validate()
        replacement = run.replacement()
        if replacement is not None:
            replacements.append(replacement)
    if replacements:
        with canonical_commit(DATA) as commit:
            commit.write(replacements)


def _record_paths(directory: Path, pattern: str) -> list[Path]:
    return sorted(
        directory.glob(pattern),
        key=lambda p: (
            (0, int(p.stem))
            if p.stem.isdigit()
            else (
                1 + p.stem.startswith("oae-document-"),
                p.stem,
            )
        ),
    )


def main(argv: list[str] | None = None) -> None:
    """Translate every non-reviewed record in a directory, resuming from the cache."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=None)
    parser.add_argument("--glob", default="*.json", help="record filenames to translate")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-chars", type=int, default=10_000)
    parser.add_argument("--provider", choices=("deepseek", "runpod"), default="deepseek")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    load_env()
    directory = args.dir or data_directory(TERMS)
    cache_path = data_directory(TRANSLATION_CACHE)
    if cache_path.exists():
        CACHE.update(json.loads(cache_path.read_text()))
    settings = TranslationSettings.from_env(args.provider)
    key = os.environ.get("DEEPSEEK_API_KEY", "")
    if args.provider == "deepseek" and not key:
        raise SystemExit("DEEPSEEK_API_KEY is missing from environment/.env")
    total = [0, 0, 0]
    paths = _record_paths(directory, args.glob)
    runs: dict[Path, TranslationRun] = {}
    pending: dict[tuple[str, str], list[Path]] = {}
    cache_hits: list[TranslationRun] = []
    for path in paths:
        try:
            run = TranslationRun(path, json.loads(path.read_text()))
            if run.reviewed:
                continue
            hits = run.apply_cached()
            runs[path] = run
            if hits:
                total[0] += hits
                cache_hits.append(run)
            for pair in run.targets:
                if translation_cache_key(*pair) not in CACHE:
                    pending.setdefault(pair, []).append(path)
        except Exception as exc:
            total[2] += 1
            print(f"{path.name}: {exc}", flush=True)
    # Cache-assisted updates are published before any network call.
    _commit(cache_hits, runs, total)
    packages: list[list[tuple[str, str]]] = []
    size = 0
    for pair in pending:
        source, context = pair
        if (
            not packages
            or len(packages[-1]) >= args.batch_size
            or size + len(source) + len(context) > args.max_chars
        ):
            packages.append([])
            size = 0
        packages[-1].append(pair)
        size += len(source) + len(context)

    def send(number: int, pairs: list[tuple[str, str]]) -> tuple[int, list[tuple[str, str]], Any]:
        request = [
            {"id": str(index), "text": source, "context": context}
            for index, (source, context) in enumerate(pairs)
        ]
        try:
            return number, pairs, translate_batch(request, key, settings=settings)
        except Exception as exc:
            return number, pairs, exc

    completed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(send, number, pairs) for number, pairs in enumerate(packages, 1)]
        for future in as_completed(futures):
            package_number, pairs, result = future.result()
            completed += 1
            if isinstance(result, Exception):
                total[2] += sum(len(pending[pair]) for pair in pairs)
                print(f"package {package_number}: {result}", flush=True)
                continue
            touched: dict[Path, TranslationRun] = {}
            for pair in pairs:
                for path in pending[pair]:
                    touched[path] = runs[path]
                    total[0] += 1
            _commit(list(touched.values()), runs, total)
            print(f"packages={completed}/{len(packages)} translated={total[0]} errors={total[2]}", flush=True)
    for path in paths:
        run = runs.get(path)
        if run is None:
            continue
        try:
            remaining = len(string_slots(run.record))
            validate_parity(run.record, complete=remaining == 0)
        except Exception as exc:
            total[2] += 1
            print(f"{path.name}: parity check: {exc}", flush=True)
            continue
        total[1] += remaining
    print(
        f"files={len(paths)} translated_fields={total[0]} untranslated_fields={total[1]} errors={total[2]}",
        flush=True,
    )
    if total[1] or total[2]:
        raise SystemExit(1)


def _commit(changed: list[TranslationRun], runs: dict[Path, TranslationRun], total: list[int]) -> None:
    """Commit prepared records; a validation or conflict failure is counted, not raised."""
    replacements: list[Replacement] = []
    for run in changed:
        try:
            run.validate()
        except Exception as exc:
            total[2] += 1
            print(f"{run.path.name}: parity check: {exc}", flush=True)
            continue
        replacement = run.replacement()
        if replacement is not None:
            replacements.append(replacement)
    if not replacements:
        return
    with canonical_commit(DATA) as commit:
        commit.write(replacements)


__all__ = [
    "CACHE",
    "PROMPT",
    "TRANSLATION_SPEC",
    "TranslationRun",
    "TranslationSettings",
    "commit_records",
    "main",
    "protected_tokens",
    "string_slots",
    "translate_batch",
    "translation_cache_key",
    "validate_parity",
]
