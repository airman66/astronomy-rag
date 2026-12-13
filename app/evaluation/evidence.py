"""Evidence snapshot and source checks shared by evaluation and benchmarks.

Everything here reads a *snapshot*: the evidence rows packed for one question
before the model is called, together with the answer the model rendered. The
functions only report what the answer cites and covers; how much a missing
citation costs stays in the experiment's rubric and denominators.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast


class SnapshotError(ValueError):
    """The frozen evidence or suite is malformed, so metrics would be meaningless."""


def _required_text(row: Mapping[str, Any], key: str, *, where: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise SnapshotError(f"{where}: {key!r} must be a non-empty string")
    return value


def _source_key(row: Mapping[str, Any], *, where: str) -> tuple[str, str, str | None]:
    record = _required_text(row, "record_id", where=where)
    section = _required_text(row, "section_id", where=where)
    chunk = row.get("chunk_id")
    if chunk is not None and not isinstance(chunk, str):
        raise SnapshotError(f"{where}: 'chunk_id' must be a string or null")
    return record, section, chunk


def evidence_rows(evidence: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Public snapshot rows for packed evidence, in packing order.

    Each row is the assistant's reference plus the exact text the model saw;
    the result is JSON-serializable for a report or a resumed run.
    """
    rows: list[dict[str, Any]] = []
    for key, item in evidence.items():
        rows.append({"id": key, **item.reference(), "url": item.url, "text": item.text})
    return rows


def matches_source(item: Mapping[str, Any], selector: str) -> bool:
    """Whether an evidence row satisfies ``record_id`` or ``record_id#section``.

    A bare record selector accepts any section of that record; a selector with
    a section requires exactly that section.
    """
    record, _, section = selector.partition("#")
    if item.get("record_id") != record:
        return False
    return not section or item.get("section_id") == section


def covers(groups: Sequence[Sequence[str]], sources: Sequence[Mapping[str, Any]]) -> bool:
    """Whether every alternative group is satisfied by at least one source.

    An empty group list is trivially covered; a group needs one matching
    selector among its alternatives.
    """
    return all(
        any(matches_source(item, selector) for item in sources for selector in group) for group in groups
    )


def _sequence(value: object) -> list[object]:
    """A JSON list or an empty list; anything else is a malformed suite."""
    return cast(list[object], value) if isinstance(value, list) else []


def source_groups(case: Mapping[str, Any]) -> list[list[str]]:
    """Alternative selector groups of a case, top-level and per fact.

    Duplicate groups are dropped while their order is kept, so a fact that
    repeats the case's evidence does not double the denominator.
    """
    evidence = _sequence(case.get("evidence"))
    groups: list[list[str]] = [list(cast(Iterable[str], group)) for group in evidence]
    for fact in _sequence(case.get("facts")):
        if not isinstance(fact, Mapping):
            continue
        entries = _sequence(cast(Mapping[str, Any], fact).get("evidence"))
        groups.extend(list(cast(Iterable[str], group)) for group in entries)
    return [list(group) for group in dict.fromkeys(map(tuple, groups))]


def passage_rank(passage: Mapping[str, Any], sources: Sequence[Mapping[str, Any]]) -> int | None:
    """One-based rank of the first source that contains the passage quote.

    Whitespace is normalized on both sides so line wrapping in a source page
    never hides an exact quote. An empty quote is a malformed case.
    """
    quote = " ".join(str(passage["quote"]).split())
    if not quote:
        raise SnapshotError("Passage quote must not be empty")
    selector = str(passage["source"])
    for index, source in enumerate(sources, 1):
        if matches_source(source, selector) and quote in " ".join(str(source.get("text", "")).split()):
            return index
    return None


def valid_sources(result: Mapping[str, Any], evidence: Iterable[Mapping[str, Any]]) -> bool:
    """Whether the rendered answer cites exactly the packed evidence it used.

    The answer must have the source shape its mode implies, link every cited
    source from at least one block, report the grounding of that mode, and cite
    only packed ``(record, section, chunk)`` keys with the same URL.
    """
    mode = str(result["mode"])
    sources = list(cast(Sequence[Mapping[str, Any]], result["sources"]))
    blocks = list(cast(Sequence[Mapping[str, Any]], result["blocks"]))
    indices = [index for block in blocks for index in block["source_indices"]]
    if any(type(index) is not int for index in indices):
        return False
    linked = set(indices)
    cited = {_source_key(source, where="answer source") for source in sources}
    if len(cited) != len(sources):
        return False
    known: dict[tuple[str, str, str | None], Mapping[str, Any]] = {}
    for row in evidence:
        key = _source_key(row, where="evidence")
        if key not in cited:
            continue
        previous = known.get(key)
        if previous is not None and (previous.get("text"), previous["url"]) != (row.get("text"), row["url"]):
            return False
        known[key] = row
    expected_grounding = {"out_of_scope": "policy", "general": "model"}.get(mode, "knowledge_base")
    if mode == "out_of_scope" or result["coverage"] == "insufficient":
        source_shape = not (sources or result["primary_url"] or result["images"] or blocks)
    elif mode == "general":
        source_shape = bool(blocks) and not (sources or result["primary_url"] or result["images"])
    else:
        source_shape = result["primary_url"] in {source["url"] for source in sources} and all(
            block["source_indices"] for block in blocks
        )
        if mode == "article":
            source_shape = source_shape and any(
                str(source["record_id"]).startswith("article:") and source["url"] == result["primary_url"]
                for source in sources
            )
    if not source_shape or linked != set(range(len(sources))) or result["grounding"] != expected_grounding:
        return False
    for source in sources:
        key = _source_key(source, where="answer source")
        if key not in known or source["url"] != known[key]["url"]:
            return False
    return True
