"""Resumable EN→RU translation for normalized Astro4Edu records.

Every record is edited in a copy: missing RU containers are created, cached
translations and model answers are applied, the copy is validated, and only a
valid copy is planned for a canonical commit. The command recovers pending
writes before taking its first snapshot. HTTP calls happen outside the lock,
and each batch re-checks its snapshots before writing.

The LLM layer is :mod:`app.llm`: a profile selects the endpoint, and this
module owns the translation prompt, budget, JSON contract and retry policy.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import re
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from app.infra.config import ROOT, load_env
from app.infra.files import write_json
from app.llm.client import (
    CallSpec,
    LLMClient,
    RetryPolicy,
)
from app.llm.profiles import (
    PROFILE_FACTORIES,
    LLMProfile,
    ProviderSettingsError,
    profile_from_env,
    with_profile,
)
from app.llm.transport import LLMTransport
from app.llm.wire import build_transport as build_profile_transport
from app.pipeline.transactions import CanonicalCommit, Replacement, canonical_commit
from app.pipeline.translation_fields import (
    apply_translation,
    ensure_field,
    ensure_translation_fields,
    fields,
)

DEFAULT_DATA = ROOT / "data"
TRANSLATION_CACHE = Path("processed/.translation-cache.json")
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


class TranslationSettings:
    """Scenario settings for translation, layered on the selected profile.

    The profile owns the endpoint, protocol, authorization and connection; this
    object owns the model, budget and retries for the translation request.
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
        read_timeout: float = 120.0,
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
    def from_env(
        cls, provider: str = "deepseek", environ: Mapping[str, str] | None = None
    ) -> TranslationSettings:
        """Translation settings for ``provider`` from ``ASSISTANT_PROVIDER`` and its keys."""
        env = dict(os.environ if environ is None else environ)
        env["ASSISTANT_PROVIDER"] = provider
        profile = profile_from_env(env)
        return cls(
            provider=provider,
            model=profile.model,
            read_timeout=300.0 if provider == "runpod" else max(120.0, profile.read_timeout),
            params=None if provider == "deepseek" else profile.params,
        )


TRANSLATION_SPEC = TranslationSettings()


def _profile(settings: TranslationSettings | None, environ: Mapping[str, str] | None = None) -> LLMProfile:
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
    client: LLMClient | None = None,
    *,
    settings: TranslationSettings | None = None,
    environ: Mapping[str, str] | None = None,
    cache: dict[str, str] | None = None,
    cache_path: Path | None = None,
) -> dict[str, str]:
    """Translate one batch of ``{"id", "text", "context"}`` items.

    ``key`` is kept for callers that pass a legacy API key explicitly; the
    profile reads it from the environment when given. Protected numbers, units,
    URLs and line breaks are masked in every mode and verified after the reply.
    """
    cache = CACHE if cache is None else cache
    cache_path = cache_path or DEFAULT_DATA / TRANSLATION_CACHE
    resolved: dict[str, str] = {}
    unique: dict[tuple[str, str], str] = {}
    for item in items:
        source = item["text"]
        context = item.get("context", "")
        cached = cache.get(translation_cache_key(source, context))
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

    def validate(data: object) -> dict[str, str]:
        return _validated_translations(data, markers, source_by_id)

    spec = CallSpec(
        max_tokens=settings.max_tokens,
        params=settings.params,
        visitor=validate,
        retry=settings.retry,
        model=settings.model,
    )
    payload = request_items if settings.provider == "deepseek" else {"items": request_items}
    if client is not None:
        completion = client.complete_sync(PROMPT, payload, spec=spec)
    else:
        env = dict(os.environ if environ is None else environ)
        if key is not None:
            env_key = "RUNPOD_API_KEY" if settings.provider == "runpod" else "DEEPSEEK_API_KEY"
            env[env_key] = key
        profile = replace(_profile(settings, env), model=settings.model, read_timeout=settings.read_timeout)
        transport = build_transport(profile)
        try:
            completion = LLMClient(profile, transport=transport).complete_sync(PROMPT, payload, spec=spec)
        finally:
            transport.close()
    checked = cast(dict[str, str], completion.data)
    new_entries = {
        translation_cache_key(source, context): checked[identifier]
        for (source, context), identifier in unique.items()
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_LOCK, cache_path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        on_disk = load_cache(cache_path)
        # Keep the first published answer if two processes translate the same field.
        merged = {**cache, **new_entries, **on_disk}
        write_json(cache_path, merged)
        cache.update(merged)
        return {
            item["id"]: merged[translation_cache_key(item["text"], item.get("context", ""))] for item in items
        }


def load_cache(path: Path) -> dict[str, str]:
    """Read the published translation cache snapshot."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def build_transport(profile: LLMProfile) -> LLMTransport:
    """The shared transport for a translation profile; the seam for local providers."""
    return build_profile_transport(profile, connect_timeout=profile.read_timeout)


def _mask_layout(source: str) -> tuple[str, dict[str, str]]:
    """Replace numbers, units, URLs and line breaks with stable ``⟦Qn⟧`` markers."""
    replacements: dict[str, str] = {}

    def mask(match: re.Match[str]) -> str:
        marker = f"⟦Q{len(replacements)}⟧"
        replacements[marker] = match.group(0)
        return marker

    return LAYOUT_RE.sub(mask, source), replacements


def _validated_translations(
    raw: object,
    markers: dict[str, dict[str, str]],
    source_by_id: dict[str, tuple[str, str]],
) -> dict[str, str]:
    """Unmask and validate translations before accepting the model response."""
    if not isinstance(raw, dict):
        raise ValueError("Model response keys/values do not match request")
    data = cast(dict[str, object], raw)
    if set(data) != set(markers) or not all(
        isinstance(value, str) and value.strip() for value in data.values()
    ):
        raise ValueError("Model response keys/values do not match request")
    checked: dict[str, str] = {}
    for identifier, expected in markers.items():
        value = cast(str, data[identifier])
        if sorted(MARKER_RE.findall(value)) != sorted(expected):
            raise ValueError(f"Protected number/unit markers changed for {identifier}")
        for marker, original in expected.items():
            value = value.replace(marker, original)
        source, _context = source_by_id[identifier]
        before = protected_tokens(source)
        after = protected_tokens(value)
        if before != after:
            raise ValueError(f"Numeric/unit token mismatch for {identifier}: {before!r} != {after!r}")
        checked[identifier] = value
    return checked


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
        self.reviewed = original.get("review", {}).get("status") == "reviewed"
        self.record = original if self.reviewed else _writable_copy(original)
        self.targets = {} if self.reviewed else _destinations(self.record)

    def apply_cached(self, cache: Mapping[str, str]) -> int:
        """Fill every slot whose source is already cached; return the count."""
        written = 0
        for text, context in self.targets:
            cached = cache.get(translation_cache_key(text, context))
            if cached is not None:
                self.apply({(text, context): cached})
                written += 1
        return written

    def apply(self, translations: Mapping[tuple[str, str], str]) -> None:
        """Write the answers for the given source keys."""
        for pair in translations:
            target = self.targets.get(pair)
            if target is not None:
                ensure_field(self.record, target)
                apply_translation(self.record, target, translations[pair])

    def validate(self) -> None:
        """Check parity against the source before planning a canonical write."""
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
    parser.add_argument("--data-dir", type=Path, help="Workspace containing canonical data and the cache")
    parser.add_argument("--env-file", type=Path, help="Load settings from an alternate .env file")
    parser.add_argument("--dir", type=Path, default=None)
    parser.add_argument("--glob", default="*.json", help="record filenames to translate")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-chars", type=int, default=10_000)
    parser.add_argument("--provider", choices=tuple(PROFILE_FACTORIES))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    load_env(args.env_file)
    data = (args.data_dir or Path(os.getenv("DATA_DIR", str(DEFAULT_DATA)))).resolve()
    directory = (args.dir or data / "processed/terms").resolve()
    write_root = data if directory.is_relative_to(data) else directory
    cache_path = data / TRANSLATION_CACHE
    cache = load_cache(cache_path)
    env = dict(os.environ)
    provider = args.provider or env.get("ASSISTANT_PROVIDER") or "deepseek"
    env["ASSISTANT_PROVIDER"] = provider
    if provider == "deepseek":
        env["DEEPSEEK_API_TYPE"] = "openai_chat"
    if provider == "runpod":
        env.update(RUNPOD_THINKING="disabled", RUNPOD_REASONING_EFFORT="none")
    try:
        settings = TranslationSettings.from_env(provider, env)
        profile = replace(_profile(settings, env), read_timeout=settings.read_timeout)
    except ProviderSettingsError as exc:
        parser.error(str(exc))
    transport = build_transport(profile)
    client = LLMClient(profile, transport=transport)
    client.validate()
    try:
        _translate_records(args, directory, write_root, cache, cache_path, settings, client)
    finally:
        transport.close()


def _translate_records(
    args: argparse.Namespace,
    directory: Path,
    write_root: Path,
    cache: dict[str, str],
    cache_path: Path,
    settings: TranslationSettings,
    client: LLMClient,
) -> None:
    total = [0, 0, 0]
    runs: dict[Path, TranslationRun] = {}
    pending: dict[tuple[str, str], list[Path]] = {}
    cache_hits: list[TranslationRun] = []
    with canonical_commit(write_root) as transaction:
        paths = _record_paths(directory, args.glob)
        for path in paths:
            try:
                run = TranslationRun(path, json.loads(path.read_text()))
                if run.reviewed:
                    continue
                hits = run.apply_cached(cache)
                runs[path] = run
                total[0] += hits
                cache_hits.append(run)
                for pair in run.targets:
                    if translation_cache_key(*pair) not in cache:
                        pending.setdefault(pair, []).append(path)
            except Exception as exc:
                total[2] += 1
                print(f"{path.name}: {exc}", flush=True)
        # Cache-assisted updates are published before any network call.
        _commit(cache_hits, transaction, total)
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

    def send(
        number: int, pairs: list[tuple[str, str]]
    ) -> tuple[int, list[tuple[str, str]], dict[str, str] | Exception]:
        request = [
            {"id": str(index), "text": source, "context": context}
            for index, (source, context) in enumerate(pairs)
        ]
        try:
            return (
                number,
                pairs,
                translate_batch(
                    request, client=client, settings=settings, cache=cache, cache_path=cache_path
                ),
            )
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
            for index, pair in enumerate(pairs):
                for path in pending[pair]:
                    run = runs[path]
                    run.apply({pair: result[str(index)]})
                    touched[path] = run
                    total[0] += 1
            with canonical_commit(write_root) as transaction:
                _commit(list(touched.values()), transaction, total)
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


def _commit(changed: list[TranslationRun], transaction: CanonicalCommit, total: list[int]) -> None:
    """Commit valid records and retain the saved snapshots for subsequent packages."""
    replacements: list[Replacement] = []
    saved: list[TranslationRun] = []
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
            saved.append(run)
    transaction.write(replacements)
    for run in saved:
        run.original = copy.deepcopy(run.record)


__all__ = [
    "CACHE",
    "PROMPT",
    "TRANSLATION_SPEC",
    "TranslationRun",
    "TranslationSettings",
    "main",
    "protected_tokens",
    "string_slots",
    "translate_batch",
    "translation_cache_key",
    "validate_parity",
]
