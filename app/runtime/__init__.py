"""Service runtime: instance-scoped clients and background lifecycle tasks."""

from app.runtime.readiness import SemanticReadiness

__all__ = ["SemanticReadiness"]
