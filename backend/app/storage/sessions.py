"""SQLite persistence for chat sessions, messages, cards, traces, and multi-turn context."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class SessionStore:
    """Thread-safe lightweight SQLite session & conversation store."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    named INTEGER NOT NULL DEFAULT 0,
                    context_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    card_json TEXT,
                    traces_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session_created
                    ON messages(session_id, created_at);
                """
            )

    def create_session(self, title: str = "新对话", named: bool = False) -> dict[str, Any]:
        sid = f"s_{uuid.uuid4().hex[:12]}"
        now = _utc_now_iso()
        clean_title = (title or "新对话").strip()[:60] or "新对话"
        is_named = 1 if (named or clean_title != "新对话") else 0
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (id, title, named, context_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (sid, clean_title, is_named, "{}", now, now),
            )
        return {
            "id": sid,
            "title": clean_title,
            "created_at": now,
            "updated_at": now,
            "context": {},
            "messages": [],
        }

    def list_sessions(self, q: str = "", scope: str = "all") -> list[dict[str, Any]]:
        query = (q or "").strip()
        like = f"%{query}%"
        scope_norm = scope if scope in ("all", "title", "content") else "all"

        with self._connect() as conn:
            if not query:
                rows = conn.execute(
                    """
                    SELECT s.id, s.title, s.created_at, s.updated_at,
                           COUNT(m.id) AS message_count,
                           COALESCE(
                             (SELECT content FROM messages m2
                              WHERE m2.session_id = s.id AND m2.role = 'user'
                              ORDER BY m2.created_at DESC LIMIT 1),
                             ''
                           ) AS preview
                    FROM sessions s
                    LEFT JOIN messages m ON m.session_id = s.id
                    GROUP BY s.id
                    ORDER BY s.updated_at DESC
                    """
                ).fetchall()
            elif scope_norm == "title":
                rows = conn.execute(
                    """
                    SELECT s.id, s.title, s.created_at, s.updated_at,
                           COUNT(m.id) AS message_count,
                           COALESCE(
                             (SELECT content FROM messages m2
                              WHERE m2.session_id = s.id AND m2.role = 'user'
                              ORDER BY m2.created_at DESC LIMIT 1),
                             ''
                           ) AS preview
                    FROM sessions s
                    LEFT JOIN messages m ON m.session_id = s.id
                    WHERE s.title LIKE ?
                    GROUP BY s.id
                    ORDER BY s.updated_at DESC
                    """,
                    (like,),
                ).fetchall()
            elif scope_norm == "content":
                rows = conn.execute(
                    """
                    SELECT s.id, s.title, s.created_at, s.updated_at,
                           COUNT(m.id) AS message_count,
                           COALESCE(
                             (SELECT content FROM messages m2
                              WHERE m2.session_id = s.id AND m2.content LIKE ?
                              ORDER BY m2.created_at DESC LIMIT 1),
                             ''
                           ) AS preview
                    FROM sessions s
                    LEFT JOIN messages m ON m.session_id = s.id
                    WHERE EXISTS (
                        SELECT 1 FROM messages m3
                        WHERE m3.session_id = s.id AND m3.content LIKE ?
                    )
                    GROUP BY s.id
                    ORDER BY s.updated_at DESC
                    """,
                    (like, like),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT s.id, s.title, s.created_at, s.updated_at,
                           COUNT(m.id) AS message_count,
                           COALESCE(
                             (SELECT content FROM messages m2
                              WHERE m2.session_id = s.id AND m2.content LIKE ?
                              ORDER BY m2.created_at DESC LIMIT 1),
                             (SELECT content FROM messages m4
                              WHERE m4.session_id = s.id AND m4.role = 'user'
                              ORDER BY m4.created_at DESC LIMIT 1),
                             ''
                           ) AS preview
                    FROM sessions s
                    LEFT JOIN messages m ON m.session_id = s.id
                    WHERE s.title LIKE ?
                       OR EXISTS (
                           SELECT 1 FROM messages m3
                           WHERE m3.session_id = s.id AND m3.content LIKE ?
                       )
                    GROUP BY s.id
                    ORDER BY s.updated_at DESC
                    """,
                    (like, like, like),
                ).fetchall()

        return [
            {
                "id": r["id"],
                "title": r["title"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "message_count": int(r["message_count"]),
                "preview": str(r["preview"] or "")[:120],
            }
            for r in rows
        ]

    def get_session(self, session_id: str, include_traces: bool = True) -> dict[str, Any] | None:
        with self._connect() as conn:
            s_row = conn.execute(
                "SELECT id, title, named, context_json, created_at, updated_at FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if s_row is None:
                return None

            m_rows = conn.execute(
                """
                SELECT id, role, content, card_json, traces_json, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY rowid ASC
                """,
                (session_id,),
            ).fetchall()

        messages: list[dict[str, Any]] = []
        for m in m_rows:
            card = json.loads(m["card_json"]) if m["card_json"] else None
            traces = None
            if include_traces and m["traces_json"]:
                traces = json.loads(m["traces_json"])
            messages.append(
                {
                    "id": m["id"],
                    "role": m["role"],
                    "content": m["content"],
                    "card": card,
                    "traces": traces,
                    "created_at": m["created_at"],
                }
            )

        return {
            "id": s_row["id"],
            "title": s_row["title"],
            "created_at": s_row["created_at"],
            "updated_at": s_row["updated_at"],
            "context": json.loads(s_row["context_json"] or "{}"),
            "messages": messages,
        }

    def rename_session(self, session_id: str, title: str) -> dict[str, Any] | None:
        clean_title = title.strip()[:60]
        now = _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE sessions SET title = ?, named = 1, updated_at = ? WHERE id = ?",
                (clean_title, now, session_id),
            )
            if cur.rowcount == 0:
                return None
        return self.get_session(session_id, include_traces=False)

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            return cur.rowcount > 0

    def batch_delete_sessions(self, ids: list[str]) -> int:
        unique_ids = [i for i in dict.fromkeys(ids) if i]
        if not unique_ids:
            return 0
        placeholders = ",".join("?" for _ in unique_ids)
        with self._connect() as conn:
            cur = conn.execute(f"DELETE FROM sessions WHERE id IN ({placeholders})", unique_ids)
            return int(cur.rowcount)

    def get_recent_turns(self, session_id: str, limit: int = 3) -> list[dict[str, str]]:
        """Return up to last `limit` user questions + assistant summaries for context."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content FROM messages
                WHERE session_id = ?
                ORDER BY rowid DESC
                LIMIT ?
                """,
                (session_id, limit * 2),
            ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def append_turn(
        self,
        session_id: str,
        user_question: str,
        assistant_text: str,
        card: dict[str, Any] | None,
        traces: list[dict[str, Any]] | None,
        context: dict[str, Any],
        assistant_message_id: str | None = None,
    ) -> tuple[str, str]:
        """Persist user & assistant messages, update context, and auto-title on first turn."""
        now = _utc_now_iso()
        user_msg_id = f"m_{uuid.uuid4().hex[:12]}"
        asst_msg_id = assistant_message_id or f"m_{uuid.uuid4().hex[:12]}"

        with self._connect() as conn:
            s_row = conn.execute(
                "SELECT title, named FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if s_row is None:
                raise KeyError(f"Session not found: {session_id}")

            new_title = s_row["title"]
            new_named = int(s_row["named"])
            if new_named == 0:
                new_title = user_question.strip()[:60] or new_title
                new_named = 1

            conn.execute(
                """
                INSERT INTO messages (id, session_id, role, content, card_json, traces_json, created_at)
                VALUES (?, ?, 'user', ?, NULL, NULL, ?)
                """,
                (user_msg_id, session_id, user_question, now),
            )
            conn.execute(
                """
                INSERT INTO messages (id, session_id, role, content, card_json, traces_json, created_at)
                VALUES (?, ?, 'assistant', ?, ?, ?, ?)
                """,
                (
                    asst_msg_id,
                    session_id,
                    assistant_text,
                    json.dumps(card, ensure_ascii=False) if card is not None else None,
                    json.dumps(traces, ensure_ascii=False) if traces is not None else None,
                    now,
                ),
            )
            conn.execute(
                """
                UPDATE sessions
                SET title = ?, named = ?, context_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_title, new_named, json.dumps(context, ensure_ascii=False), now, session_id),
            )
        return asst_msg_id, new_title
