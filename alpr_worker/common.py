"""Portable, bounded, content-addressed transport primitives (no application imports)."""
from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
import time

CHUNK = 1024 * 1024
MAX_JSON = 32 * CHUNK
TERMINAL = {"completed", "failed", "cancelled", "interrupted", "paused"}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path, default=None):
    try:
        with Path(path).open(encoding="utf-8-sig") as stream:
            data = stream.read()
        # Windows readers must release the handle before parsing: an open
        # handle can temporarily prevent another process's atomic replace.
        return json.loads(data)
    except FileNotFoundError:
        return default


def atomic_json(path, value):
    atomic_bytes(path, canonical(value))


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".writing-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        deadline = time.monotonic() + .5
        delay = .02
        while True:
            try:
                os.replace(temp, path)
                break
            except OSError as exc:
                remaining = deadline - time.monotonic()
                if getattr(exc, "winerror", None) not in (5, 32, 33) or remaining <= 0:
                    raise
                # Retry only temporary Windows sharing/access failures. A real
                # ACL failure still propagates; never delete the old file.
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, .2)
    finally:
        Path(temp).unlink(missing_ok=True)


def valid_sha(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Nieprawidłowa suma SHA zasobu.")
    return value


def valid_id(value):
    if not isinstance(value, str) or not re.fullmatch("[a-zA-Z0-9_-]{1,80}", value):
        raise ValueError("Nieprawidłowy identyfikator zadania.")
    return value


def relative_name(value):
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError("Wymagana względna ścieżka zasobu.")
    parts = PurePosixPath(value).parts
    if PurePosixPath(value).is_absolute() or any(p in ("..", ".") or p.endswith((" ", ".")) for p in parts):
        raise ValueError("Ścieżka wychodzi poza magazyn Workera.")
    if any(p.split(".")[0].upper() in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(10)), *(f"LPT{i}" for i in range(10))} for p in parts):
        raise ValueError("Niedozwolona nazwa zasobu.")
    return value


def inside(root, relative):
    root = Path(root).resolve()
    path = root / relative_name(relative)
    if not path.resolve().is_relative_to(root):
        raise ValueError("Dowiązanie wychodzi poza magazyn Workera.")
    return path


@contextlib.contextmanager
def file_lock(path, timeout=15):
    """Interprocess lock, also used to enforce a single daemon per store."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0, 2)
        if not stream.tell():
            stream.write(b"0"); stream.flush()
        deadline = time.monotonic() + timeout
        while True:
            try:
                stream.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Magazyn jest używany przez inny proces.")
                time.sleep(.05)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def local_root():
    return Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local/share")) / "ALPR_Worker"


def versions():
    import platform
    result = {"python": platform.python_version()}
    for package in ("torch", "torchvision", "ultralytics", "numpy", "opencv-python", "Pillow", "PyYAML",
                    "albumentations", "albucore", "scipy", "matplotlib", "pandas", "pydantic", "stringzilla", "simsimd"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "missing"
    return result


def runtime_signature():
    """Exact shared runtime source; GUI edits do not invalidate a pairing."""
    root = Path(__file__).resolve().parents[1]
    files = sorted((root / "auto_annotation_tool/training").glob("*.py"))
    # Typed procedural ancestry is validated at dataset admission on both
    # hosts. Its rules/assets belong to the same runtime compatibility hash.
    files += sorted((root / "auto_annotation_tool/synthetic_plates").glob("*.py"))
    files += sorted((root / "auto_annotation_tool/synthetic_plates/assets").glob("*.json"))
    files += [root / "auto_annotation_tool" / name for name in ("config.py", "utils.py", "validators.py")]
    files += [root / "auto_annotation_tool" / name for name in (
        "ranking/mz_whole_plate_evaluation.py", "ranking/mobile_human_review.py",
        "character_recognition/reading_order.py", "registration_text.py",
        "rectification/plate_rectifier.py")]
    files += sorted((root / "alpr_worker").glob("*.py"))
    # Git's Windows checkout policy may change BOM/CRLF without changing
    # Python source semantics. Compare canonical UTF-8 source, not that policy.
    return digest([(p.relative_to(root).as_posix(), hashlib.sha256(p.read_text(encoding="utf-8-sig").encode("utf-8")).hexdigest()) for p in files])

