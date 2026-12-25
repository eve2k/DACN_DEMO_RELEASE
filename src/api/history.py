"""Opt-in local SQLite history. No user content is saved until enabled."""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = ROOT / "outputs/demo/history.sqlite3"


class HistoryStore:
    def __init__(self, path=None):
        self.path = Path(path) if path else DEFAULT_DB
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS history ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, "
                "kind TEXT NOT NULL, text TEXT NOT NULL, model TEXT, label INTEGER, "
                "label_name TEXT, probability_fake REAL, probability_real REAL, "
                "truncated INTEGER NOT NULL DEFAULT 0, payload TEXT NOT NULL)"
            )

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def enabled(self):
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = 'enabled'").fetchone()
        return bool(row and row[0] == "1")

    def set_enabled(self, enabled):
        value = "1" if enabled else "0"
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO settings(key, value) VALUES ('enabled', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (value,),
            )
        return bool(enabled)

    def add(self, kind, text, result):
        if not self.enabled():
            return None
        probabilities = result.get("probabilities") or {}
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO history(created_at, kind, text, model, label, label_name, "
                "probability_fake, probability_real, truncated, payload) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    created_at, kind, text, result.get("model"), result.get("label"),
                    result.get("label_name"), probabilities.get("fake"),
                    probabilities.get("real"), int(bool(result.get("truncated", False))),
                    json.dumps(result, ensure_ascii=False),
                ),
            )
            return cursor.lastrowid

    def list(self, limit=100):
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, kind, text, model, label, label_name, "
                "probability_fake, probability_real, truncated, payload "
                "FROM history ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        items = []
        for row in rows:
            try:
                payload = json.loads(row[10])
            except (TypeError, ValueError):
                payload = {}
            items.append({
                "id": row[0],
                "created_at": row[1],
                "kind": row[2],
                "text": row[3],
                "model": row[4],
                "label": row[5],
                "label_name": row[6],
                "probabilities": {"fake": row[7], "real": row[8]},
                "truncated": bool(row[9]),
                "payload": payload,
            })
        return items

    def clear(self):
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM history")
            return cursor.rowcount
