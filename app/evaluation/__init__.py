"""Repeatable evaluation mechanics shared by the evaluation CLI and benchmarks.

The package holds only operations whose meaning is fixed across experiments:
content-identity hashes, the frozen evidence snapshot, source and citation
checks, passage ranks, aggregates and checkpoint files. A rubric, a scoring
policy, the profile order, the denominators chosen by a suite and the
blind-review rules stay with the experiment that owns them.
"""

from app.evaluation.artifacts import (
    default_suite_root,
    digest,
    env_path,
    index_manifest_sha256,
    read_json_object,
    suite_sha256,
)
from app.evaluation.checkpoint import append_row, recover_rows
from app.evaluation.evidence import (
    SnapshotError,
    covers,
    evidence_rows,
    matches_source,
    passage_rank,
    source_groups,
    valid_sources,
)
from app.evaluation.metrics import percentile

__all__ = [
    "SnapshotError",
    "append_row",
    "covers",
    "default_suite_root",
    "digest",
    "env_path",
    "evidence_rows",
    "index_manifest_sha256",
    "matches_source",
    "passage_rank",
    "percentile",
    "read_json_object",
    "recover_rows",
    "source_groups",
    "suite_sha256",
    "valid_sources",
]
