"""Environment configuration shared by the service and data tools."""

import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CALL_LEASE_SECONDS = 150


def release_directory() -> Path | None:
    """Resolve the configured release symlink at the caller's startup boundary."""
    release = os.getenv("DATA_RELEASE")
    return Path(release).resolve(strict=True) if release else None


def data_directory(default: Path = Path("data")) -> Path:
    """Return the pinned release or the configured working data directory."""
    release = os.getenv("DATA_RELEASE")
    return Path(release) if release else Path(os.getenv("DATA_DIR", str(default)))


def cors_origins() -> list[str]:
    """Parse the configured origin allowlist."""
    return [origin.strip() for origin in os.getenv("CORS_ORIGINS", "").split(",") if origin.strip()]


def assistant_deadline() -> float:
    """Read and validate the assistant deadline against the lease duration."""
    deadline = float(os.getenv("ASSISTANT_DEADLINE") or "100")
    if not math.isfinite(deadline) or not 0 < deadline < CALL_LEASE_SECONDS:
        raise ValueError(f"ASSISTANT_DEADLINE must be greater than 0 and less than {CALL_LEASE_SECONDS}")
    return deadline


def redis_url() -> str:
    """Return the configured Redis endpoint."""
    return os.getenv("REDIS_URL", "redis://localhost:6379/0")


def load_env(env_file: Path | None = None) -> None:
    """Load the local CLI environment, preserving variables already set.

    ``env_file`` selects another file than ``.env`` at the repository root,
    which lets a command run with an explicit environment from any ``cwd``.
    """
    env_path = env_file or ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
