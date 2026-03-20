"""
io.py  –  File I/O helpers shared across RAMTL modules.

Provides:
  • read_jsonl / write_jsonl / append_jsonl – streaming JSONL helpers
  • atomic_save / atomic_load               – safe file writes via temp+rename
  • ensure_dir                              – mkdir -p wrapper
  • glob_files                              – pattern-matched file listing
  • load_yaml / save_yaml                   – OmegaConf YAML helpers
  • hash_file / hash_dict                   – MD5 checksums
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Generator, Iterable, Iterator, List, Union

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Directory utilities
# ---------------------------------------------------------------------------


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create directory (and parents) if it does not exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------------------
# JSONL helpers
# ---------------------------------------------------------------------------


def read_jsonl(
    path: Union[str, Path],
    *,
    skip_errors: bool = False,
) -> Generator[dict, None, None]:
    """
    Lazily yield parsed JSON objects from a JSONL file.

    Parameters
    ----------
    path : str | Path
    skip_errors : bool
        If True, malformed lines are skipped with a warning instead of raising.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                yield json.loads(raw)
            except json.JSONDecodeError as exc:
                if skip_errors:
                    logger.warning(f"{path}:{lineno}: skipping malformed JSON: {exc}")
                else:
                    raise


def write_jsonl(
    records: Union[List[dict], Iterable[Any]],
    path: Union[str, Path],
    *,
    append: bool = False,
    ensure_parent: bool = True,
) -> int:
    """
    Write an iterable of JSON-serialisable objects to a JSONL file.

    Returns the number of records written.
    """
    path = Path(path)
    if ensure_parent:
        ensure_dir(path.parent)
    mode = "a" if append else "w"
    count = 0
    with path.open(mode, encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def append_jsonl(record: Union[dict, Any], path: Union[str, Path]) -> None:
    """Append a single JSON-serialisable record to a JSONL file."""
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Atomic file I/O
# ---------------------------------------------------------------------------


def atomic_save(data: Any, path: Union[str, Path], *, indent: int = 2) -> None:
    """
    Write JSON data atomically by writing to a temp file and then renaming.

    Prevents partial writes from corrupting output files.
    """
    path = Path(path)
    ensure_dir(path.parent)
    tmp_fd, tmp_path = tempfile.mkstemp(
        dir=path.parent, prefix=".tmp_", suffix=path.suffix
    )
    try:
        with os.fdopen(tmp_fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=indent)
        shutil.move(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_load(path: Union[str, Path]) -> Any:
    """Load a JSON file, raising FileNotFoundError with a clear message if missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Expected file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Glob helpers
# ---------------------------------------------------------------------------


def glob_files(
    root: Union[str, Path],
    pattern: str,
    *,
    recursive: bool = True,
) -> List[Path]:
    """
    Return sorted list of files matching *pattern* under *root*.

    Parameters
    ----------
    root : str | Path
    pattern : str
        Glob pattern, e.g. ``"**/*.json"``.
    recursive : bool
        If True (default) uses rglob; otherwise plain glob.
    """
    root = Path(root)
    if recursive:
        paths = sorted(root.rglob(pattern))
    else:
        paths = sorted(root.glob(pattern))
    return [p for p in paths if p.is_file()]


# ---------------------------------------------------------------------------
# YAML helpers (OmegaConf-backed)
# ---------------------------------------------------------------------------


def load_yaml(path: Union[str, Path]) -> Any:
    """Load a YAML file using OmegaConf and return a DictConfig."""
    try:
        from omegaconf import OmegaConf
    except ImportError as exc:
        raise ImportError("omegaconf is required for load_yaml()") from exc
    return OmegaConf.load(str(path))


def save_yaml(cfg: Any, path: Union[str, Path]) -> None:
    """Save an OmegaConf DictConfig (or plain dict) to YAML."""
    try:
        from omegaconf import OmegaConf, DictConfig
    except ImportError as exc:
        raise ImportError("omegaconf is required for save_yaml()") from exc
    path = Path(path)
    ensure_dir(path.parent)
    if not isinstance(cfg, DictConfig):
        cfg = OmegaConf.create(cfg)
    with path.open("w", encoding="utf-8") as fh:
        fh.write(OmegaConf.to_yaml(cfg))


# ---------------------------------------------------------------------------
# Checksum utilities
# ---------------------------------------------------------------------------


def hash_file(
    path: Union[str, Path],
    *,
    algorithm: str = "md5",
    chunk_size: int = 65536,
) -> str:
    """Return hex digest of *path* using *algorithm* (default: md5)."""
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def hash_dict(d: dict, *, algorithm: str = "md5") -> str:
    """Return hex digest of a JSON-serialised dict (useful as cache keys)."""
    raw = json.dumps(d, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.new(algorithm, raw).hexdigest()
