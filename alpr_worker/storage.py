"""Verified content store, restartable uploads and reusable immutable dataset views."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sqlite3

from .common import atomic_json, read_json, sha256, inside, valid_sha, CHUNK


class Store:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.objects = self.root / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "resources.sqlite3"
        with sqlite3.connect(self.db) as c:
            c.execute("CREATE TABLE IF NOT EXISTS objects(sha TEXT PRIMARY KEY, path TEXT NOT NULL, size INTEGER NOT NULL, external INTEGER NOT NULL)")

    def register(self, path, *, external=False):
        path = Path(path).resolve()
        if not path.is_file() or path.is_symlink():
            raise ValueError("Źródło zasobu musi być zwykłym plikiem.")
        before = path.stat()
        h = sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Plik zmienił się podczas kontroli SHA.")
        with sqlite3.connect(self.db) as c:
            c.execute("INSERT OR REPLACE INTO objects VALUES(?,?,?,?)", (h, str(path), after.st_size, int(external)))
        return {"sha256": h, "size": after.st_size}

    def path(self, h, *, verify=True):
        valid_sha(h)
        with sqlite3.connect(self.db) as c:
            row = c.execute("SELECT path,size FROM objects WHERE sha=?", (h,)).fetchone()
        if row:
            p = Path(row[0])
            if p.is_file() and p.stat().st_size == row[1] and (not verify or sha256(p) == h):
                return p
        return None

    def availability(self, wanted):
        result = []
        for h, size in wanted.items():
            valid_sha(h)
            if type(size) is not int or not 0 <= size < 20 * 1024**3:
                raise ValueError("Nieprawidłowy rozmiar zasobu.")
            p = self.path(h)
            part = self.objects / (h + ".part")
            offset = part.stat().st_size if part.exists() else 0
            result.append(dict(sha256=h, size=size, present=bool(p and p.stat().st_size == size), offset=offset if offset <= size else 0))
        return result

    def upload(self, h, size, offset, data):
        valid_sha(h)
        if not 0 <= offset <= size < 20 * 1024**3 or offset + len(data) > size or len(data) > CHUNK:
            raise ValueError("Nieprawidłowy fragment transferu.")
        part = self.objects / (h + ".part")
        actual = part.stat().st_size if part.exists() else 0
        if offset != actual:
            raise ValueError(f"Transfer wymaga wznowienia od bajtu {actual}.")
        if shutil.disk_usage(self.root).free < max(len(data), size - offset) + 128 * CHUNK:
            raise ValueError("Brakuje miejsca na brakującą część zasobu i bezpieczny zapis.")
        with part.open("ab") as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        offset += len(data)
        if offset == size:
            if sha256(part) != h:
                part.unlink()
                raise ValueError("Suma SHA odebranego zasobu nie zgadza się. Transfer odrzucono.")
            dest = self.objects / h
            os.replace(part, dest)
            self.register(dest)
        return dict(offset=offset, complete=offset == size)

    def materialize(self, manifest):
        """One independent native layout per content manifest, reused by later jobs.

        Blobs moved into the first view are indexed there: no second complete
        copy of the initial dataset. A changed label/manifest requires a new
        view because the native loader needs matching image/label basenames.
        Never hardlink source data; external files are verified then copied.
        """
        root = self.root / "datasets" / valid_sha(manifest["sha256"])
        marker = root / ".verified.json"
        if marker.is_file():
            for row in manifest["files"]:
                p = inside(root, row["path"])
                if not p.is_file() or sha256(p) != row["sha256"]:
                    raise ValueError("Zamrożony dataset Workera został zmieniony: " + row["path"])
            return root
        for row in manifest["files"]:
            dest = inside(root, row["path"])
            if dest.is_file() and sha256(dest) == row["sha256"]:
                continue
            source = self.path(row["sha256"])
            if source is None:
                raise ValueError("Brak zweryfikowanego zasobu " + row["sha256"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            if source.parent == self.objects:
                os.replace(source, dest)
            else:
                if shutil.disk_usage(self.root).free < row["size"] + 128 * CHUNK:
                    raise ValueError("Brakuje miejsca na niezależny widok datasetu.")
                shutil.copyfile(source, dest)
            if sha256(dest) != row["sha256"]:
                raise ValueError("Źródło zmieniło się podczas przygotowania datasetu.")
            self.register(dest)
        atomic_json(marker, manifest)
        return root

