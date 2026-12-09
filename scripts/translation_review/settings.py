"""Resolve a translation audit's paths, models and backends at command entry."""

import os
from dataclasses import dataclass
from pathlib import Path

from app.infra.config import ROOT


@dataclass(frozen=True)
class AuditSettings:
    """One audit corpus and its process-independent journal paths."""

    data: Path
    review_corpus: bool = False
    review_model: str = "deepseek-v4-pro"
    verify_model: str = "deepseek-flash"
    review_backend: str = "deepseek"
    verify_backend: str = "deepseek"

    @classmethod
    def from_env(
        cls,
        data: Path | None = None,
        *,
        corpus: str | None = None,
        review_model: str | None = None,
        verify_model: str | None = None,
    ) -> "AuditSettings":
        """Resolve settings after the caller has loaded its environment file."""
        selected = corpus or os.getenv("AUDIT_CORPUS") or "terms"
        if selected not in {"terms", "reviews"}:
            raise ValueError("AUDIT_CORPUS must be terms or reviews")
        return cls(
            (data if data is not None else Path(os.getenv("DATA_DIR") or ROOT / "data")).resolve(),
            selected == "reviews",
            review_model or os.getenv("AUDIT_REVIEW_MODEL") or "deepseek-v4-pro",
            verify_model or os.getenv("AUDIT_VERIFY_MODEL") or "deepseek-flash",
            os.getenv("AUDIT_REVIEW_BACKEND") or "deepseek",
            os.getenv("AUDIT_VERIFY_BACKEND") or "deepseek",
        )

    @property
    def output(self) -> Path:
        """Directory of journals for the selected corpus."""
        return (
            self.data / "eval" / ("review_translation_audit" if self.review_corpus else "translation_audit")
        )

    @property
    def terms(self) -> Path:
        """Canonical term records."""
        return self.data / "processed/terms"

    @property
    def articles(self) -> Path:
        """Canonical article records."""
        return self.data / "processed/articles"

    def journal(self, name: str) -> Path:
        """Return a journal or report path inside the selected corpus."""
        return self.output / name

    def review_ledger(self, name: str) -> Path:
        """Return a manual OAE ledger shared by report and application."""
        return self.data / "eval/review_translation_audit" / name
