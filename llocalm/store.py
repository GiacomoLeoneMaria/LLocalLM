"""Chats, messages and personalities in a single SQLite file."""

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS personalities (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, prompt TEXT NOT NULL,
    roleplay INTEGER DEFAULT 0, created REAL
);
CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY, title TEXT DEFAULT '', personality_id TEXT, settings TEXT DEFAULT '{}',
    created REAL, updated REAL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role TEXT NOT NULL, content TEXT NOT NULL, reasoning TEXT DEFAULT '', model TEXT DEFAULT '',
    created REAL
);
CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat_id, id);
"""


class Store:
    def __init__(self, path: Path):
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()

    def _all(self, sql: str, *args) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args).fetchall()]

    def _one(self, sql: str, *args) -> dict | None:
        rows = self._all(sql, *args)
        return rows[0] if rows else None

    def _run(self, sql: str, *args) -> int:
        with self._lock:
            return self._db.execute(sql, args).lastrowid or 0

    # --- chats ---------------------------------------------------------------------
    def chats(self) -> list[dict]:
        return self._all("SELECT id, title, personality_id, updated FROM chats ORDER BY updated DESC")

    def chat(self, chat_id: str) -> dict | None:
        chat = self._one("SELECT * FROM chats WHERE id = ?", chat_id)
        if chat:
            chat["settings"] = json.loads(chat["settings"] or "{}")
            chat["messages"] = self.messages(chat_id)
        return chat

    def create_chat(self, personality_id: str | None = None, settings: dict | None = None) -> dict:
        chat_id, now = uuid.uuid4().hex, time.time()
        self._run("INSERT INTO chats VALUES (?, '', ?, ?, ?, ?)",
                  chat_id, personality_id, json.dumps(settings or {}), now, now)
        return self.chat(chat_id)  # type: ignore[return-value]

    def update_chat(self, chat_id: str, **fields) -> None:
        if "settings" in fields:
            fields["settings"] = json.dumps(fields["settings"])
        fields["updated"] = time.time()
        sets = ", ".join(f"{k} = ?" for k in fields)
        self._run(f"UPDATE chats SET {sets} WHERE id = ?", *fields.values(), chat_id)

    def delete_chat(self, chat_id: str) -> None:
        self._run("DELETE FROM chats WHERE id = ?", chat_id)

    # --- messages ------------------------------------------------------------------
    def messages(self, chat_id: str) -> list[dict]:
        return self._all("SELECT * FROM messages WHERE chat_id = ? ORDER BY id", chat_id)

    def add_message(self, chat_id: str, role: str, content: str, reasoning: str = "", model: str = "") -> dict:
        msg_id = self._run("INSERT INTO messages (chat_id, role, content, reasoning, model, created) "
                           "VALUES (?, ?, ?, ?, ?, ?)", chat_id, role, content, reasoning, model, time.time())
        self.update_chat(chat_id)
        return self._one("SELECT * FROM messages WHERE id = ?", msg_id)  # type: ignore[return-value]

    def truncate(self, chat_id: str, from_message_id: int) -> None:
        """Delete a message and everything after it (edit / regenerate)."""
        self._run("DELETE FROM messages WHERE chat_id = ? AND id >= ?", chat_id, from_message_id)

    # --- personalities -------------------------------------------------------------
    def personalities(self) -> list[dict]:
        return self._all("SELECT * FROM personalities ORDER BY name")

    def personality(self, pid: str | None) -> dict | None:
        return self._one("SELECT * FROM personalities WHERE id = ?", pid) if pid else None

    def save_personality(self, data: dict, pid: str | None = None) -> dict:
        pid = pid or uuid.uuid4().hex
        self._run("INSERT INTO personalities (id, name, prompt, roleplay, created) "
                  "VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO UPDATE SET "
                  "name = excluded.name, prompt = excluded.prompt, roleplay = excluded.roleplay",
                  pid, data["name"], data["prompt"], int(data.get("roleplay", False)),
                  time.time())
        return self.personality(pid)  # type: ignore[return-value]

    def delete_personality(self, pid: str) -> None:
        self._run("UPDATE chats SET personality_id = NULL WHERE personality_id = ?", pid)
        self._run("DELETE FROM personalities WHERE id = ?", pid)
