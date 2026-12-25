"""The vectors of past queries, in `cache/query_vectors.db`.

One vector per (vector space, query) under a hash of the two, so a second page or a
repeated query does not call the endpoint again. It stores no query text.
"""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import numpy as np


class QueryVectorCache:
    def __init__(self, cache_dir: Path) -> None:
        self.path = cache_dir / "query_vectors.db"

    @staticmethod
    def _key(space: str, query: str) -> str:
        return hashlib.sha256(f"{space}\0{query}".encode()).hexdigest()

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5)
        db.execute("CREATE TABLE IF NOT EXISTS q (key TEXT PRIMARY KEY, vector BLOB NOT NULL)")
        return db

    def get(self, space: str, query: str) -> np.ndarray | None:
        if not self.path.is_file():
            return None
        try:
            db = self._connect()
            try:
                row = db.execute("SELECT vector FROM q WHERE key = ?",
                                 (self._key(space, query),)).fetchone()
            finally:
                db.close()
        except sqlite3.Error:
            return None
        return None if row is None else np.frombuffer(row[0], dtype=np.float32)

    def put(self, space: str, query: str, vector: np.ndarray) -> None:
        try:
            self.path.parent.mkdir(mode=0o700, exist_ok=True)
            db = self._connect()
            try:
                with db:
                    db.execute("INSERT OR REPLACE INTO q (key, vector) VALUES (?, ?)",
                               (self._key(space, query),
                                np.asarray(vector, dtype=np.float32).tobytes()))
            finally:
                db.close()
            self.path.chmod(0o600)
        except (sqlite3.Error, OSError):
            pass
