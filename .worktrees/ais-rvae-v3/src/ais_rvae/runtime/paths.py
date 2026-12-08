from __future__ import annotations

from pathlib import Path

from ais_rvae.config import sha256_file


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def require_repository_root() -> Path:
    root = repository_root()
    if Path.cwd().resolve() != root:
        raise ValueError(f"unsupported working directory: {Path.cwd()}")
    return root


def repository_file(root: Path, value: str | Path) -> Path:
    path = Path(value)
    resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"repository path escapes implementation checkout: {value}")
    return resolved


def resolve_tensor_cache(
    data: dict,
    root: Path,
    requested: Path | None = None,
) -> tuple[Path, str]:
    declared = repository_file(root, data["cache"])
    canonical = Path(data["canonical_cache"]).resolve()
    cache = requested.resolve() if requested is not None else declared
    if requested is None and not cache.is_file():
        cache = canonical
    digest = sha256_file(cache)
    if digest != data["cache_sha256"]:
        raise ValueError(f"cache hash mismatch: {cache}")
    return cache, digest
