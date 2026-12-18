"""Common path, numeric, and filename validation helpers."""

from __future__ import annotations

import math
from pathlib import Path

from werkzeug.utils import secure_filename


class PathTraversalError(ValueError):
    """Raised when a file path attempts to escape its permitted root directory."""


class MediaValidationError(ValueError):
    """Raised when an uploaded file fails extension, signature, size, or decode checks."""


class UploadSizeError(MediaValidationError):
    """Raised when an uploaded file exceeds configured byte limits."""


def resolve_contained_path(base_dir: Path, filename: str) -> Path:
    """Resolve a single filename inside base_dir, rejecting any traversal attempt.

    Args:
        base_dir: Trusted root upload directory.
        filename: Untrusted filename string.

    Returns:
        Canonical resolved Path inside base_dir.

    Raises:
        PathTraversalError: If filename is empty, contains separators, or escapes base_dir.
    """
    if not filename or not isinstance(filename, str):
        raise PathTraversalError("Empty or invalid filename.")
    if "\x00" in filename:
        raise PathTraversalError("Null byte in filename.")
    if "/" in filename or "\\" in filename or filename in {".", ".."}:
        raise PathTraversalError(f"Invalid path characters in filename: {filename!r}")

    base_resolved = base_dir.resolve()
    candidate = (base_resolved / filename).resolve()

    if not candidate.is_relative_to(base_resolved) or candidate == base_resolved:
        raise PathTraversalError(
            f"Resolved path escapes upload directory: {filename!r}"
        )
    return candidate


def extract_allowed_extension(
    filename: str, allowed_extensions: frozenset[str]
) -> str:
    """Validate and return the lowercase file extension against the allowlist."""
    cleaned = secure_filename(filename)
    if "." not in cleaned:
        raise MediaValidationError("Uploaded file must include a valid extension.")
    ext = cleaned.rsplit(".", 1)[1].lower()
    if ext not in allowed_extensions:
        raise MediaValidationError(
            f"Unsupported file extension '.{ext}'. Allowed: {sorted(allowed_extensions)}"
        )
    return ext


def validate_finite_float(
    name: str,
    value: float,
    *,
    min_value: float = 0.0,
    max_value: float | None = None,
    exclusive_min: bool = False,
) -> float:
    """Validate that a numeric value is finite and within configured bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if exclusive_min and val <= min_value:
        raise ValueError(f"{name} must be > {min_value}, got {value}")
    if not exclusive_min and val < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and val > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return val


def validate_int_bounds(
    name: str, value: int, *, min_value: int = 0, max_value: int | None = None
) -> int:
    """Validate that an integer is within [min_value, max_value]."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value
