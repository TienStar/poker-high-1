from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    import joblib
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("joblib is required to load model artifacts") from exc


class ModelArtifactNotFound(FileNotFoundError):
    """Raised when no model artifact is available locally."""


def _default_candidates() -> list[Path]:
    here = Path(__file__).resolve()
    candidates: list[Path] = []
    # Top-level package layout (poker44_model_base/ at repo root).
    candidates.append(here.parents[1] / "artifacts" / "current.joblib")
    # src/ layout (src/poker44_model_base/) for parity with upstream.
    if len(here.parents) > 2:
        candidates.append(here.parents[2] / "artifacts" / "current.joblib")
    # Current working directory (miner is launched from the repo root).
    candidates.append(Path.cwd() / "artifacts" / "current.joblib")
    return candidates


def resolve_artifact_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the model artifact path from arg, env, or known locations."""
    candidates: list[Path] = []
    if path:
        candidates.append(Path(path).expanduser())
    env_path = os.getenv("POKER44_MODEL_ARTIFACT") or os.getenv("POKER44_MODEL_PATH")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.extend(_default_candidates())

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists():
            return candidate

    checked = ", ".join(sorted(seen))
    raise ModelArtifactNotFound(f"No model artifact found. Checked: {checked}")


def load_model(path: str | os.PathLike[str] | None = None) -> Any:
    """Load a model artifact."""
    return joblib.load(resolve_artifact_path(path))
