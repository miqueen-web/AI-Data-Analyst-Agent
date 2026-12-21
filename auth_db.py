"""
auth_db.py
SQLite backend for user authentication (Sign Up / Login), per-user uploaded file
persistence, and per-user chat history storage (including serialized Plotly charts).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import plotly.graph_objects as go
import plotly.io as pio

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "app_backend.db"
USER_UPLOADS_ROOT = BASE_DIR / "uploads"

_PBKDF2_ITERATIONS = 120_000


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


@contextmanager
def _get_connection() -> Iterator[sqlite3.Connection]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Initialize backend SQLite tables if they do not already exist."""
    with _get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                file_size_bytes INTEGER NOT NULL,
                rows_count INTEGER NOT NULL DEFAULT 0,
                cols_count INTEGER NOT NULL DEFAULT 0,
                uploaded_at TEXT NOT NULL,
                last_opened_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_user_files_user_opened
                ON user_files (user_id, last_opened_at DESC);

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                dataset_name TEXT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                charts_json TEXT NOT NULL DEFAULT '[]',
                tool_trace_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_chat_messages_user_id
                ON chat_messages (user_id, id ASC);
            """
        )


def _hash_password(password: str, salt_hex: Optional[str] = None) -> Tuple[str, str]:
    salt_bytes = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_bytes,
        _PBKDF2_ITERATIONS,
    )
    return digest.hex(), salt_bytes.hex()


def _verify_password(password: str, expected_hash: str, salt_hex: str) -> bool:
    computed_hash, _ = _hash_password(password, salt_hex=salt_hex)
    return hmac.compare_digest(computed_hash, expected_hash)


def register_user(
    username: str,
    email: str,
    full_name: str,
    password: str,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Create a new user account in SQLite.
    Returns (success, message, user_dict).
    """
    init_db()
    clean_user = (username or "").strip()
    clean_email = (email or "").strip().lower()
    clean_name = (full_name or "").strip() or clean_user

    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", clean_user):
        return (
            False,
            "Username must be 3–32 characters using letters, numbers, `.`, `_`, or `-`.",
            None,
        )
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", clean_email):
        return False, "Please enter a valid email address.", None
    if len(password or "") < 6:
        return False, "Password must be at least 6 characters long.", None

    pw_hash, salt_hex = _hash_password(password)
    now = _utc_now_iso()

    try:
        with _get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO users (username, email, full_name, password_hash, salt, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (clean_user, clean_email, clean_name, pw_hash, salt_hex, now),
            )
            user_id = cur.lastrowid
    except sqlite3.IntegrityError as exc:
        err_msg = str(exc).lower()
        if "username" in err_msg:
            return False, f"Username '{clean_user}' is already taken.", None
        if "email" in err_msg:
            return False, f"Email '{clean_email}' is already registered.", None
        return False, "An account with those credentials already exists.", None

    user_dict = {
        "id": int(user_id),
        "username": clean_user,
        "email": clean_email,
        "full_name": clean_name,
        "created_at": now,
    }
    return True, "Account created successfully!", user_dict


def authenticate_user(
    identifier: str,
    password: str,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Authenticate a user by username or email + password.
    Returns (success, message, user_dict).
    """
    init_db()
    clean_id = (identifier or "").strip()
    if not clean_id or not password:
        return False, "Please enter both username/email and password.", None

    with _get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, username, email, full_name, password_hash, salt, created_at
            FROM users
            WHERE username = ? OR email = ?
            LIMIT 1
            """,
            (clean_id, clean_id.lower()),
        ).fetchone()

    if row is None or not _verify_password(password, row["password_hash"], row["salt"]):
        return False, "Invalid username/email or password.", None

    return (
        True,
        "Signed in successfully.",
        {
            "id": int(row["id"]),
            "username": row["username"],
            "email": row["email"],
            "full_name": row["full_name"],
            "created_at": row["created_at"],
        },
    )


def get_or_create_default_workspace_user() -> Dict[str, Any]:
    """Return the active default local workspace profile (creating one if empty)."""
    init_db()
    with _get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, username, email, full_name, created_at
            FROM users
            ORDER BY id ASC
            LIMIT 1
            """
        ).fetchone()
    if row is not None:
        return {
            "id": int(row["id"]),
            "username": row["username"],
            "email": row["email"],
            "full_name": row["full_name"],
            "created_at": row["created_at"],
        }

    _, _, created = register_user(
        username="workspace",
        email="workspace@local.app",
        full_name="Local Workspace",
        password=os.urandom(16).hex(),
    )
    assert created is not None
    return created


def save_user_file(
    user_id: int,
    filename: str,
    file_bytes: bytes,
    rows_count: int,
    cols_count: int,
) -> Dict[str, Any]:
    """
    Persist an uploaded dataset file to per-user storage and record metadata in SQLite.
    If the same filename was already uploaded by this user, updates the file & timestamps.
    """
    init_db()
    safe_name = Path(filename).name
    user_dir = USER_UPLOADS_ROOT / f"user_{int(user_id)}"
    user_dir.mkdir(parents=True, exist_ok=True)
    target_path = user_dir / safe_name
    target_path.write_bytes(file_bytes)

    now = _utc_now_iso()
    rel_path = str(target_path.relative_to(USER_UPLOADS_ROOT))

    with _get_connection() as conn:
        existing = conn.execute(
            """
            SELECT id FROM user_files
            WHERE user_id = ? AND filename = ?
            LIMIT 1
            """,
            (int(user_id), safe_name),
        ).fetchone()

        if existing is not None:
            file_id = int(existing["id"])
            conn.execute(
                """
                UPDATE user_files
                SET file_path = ?, file_size_bytes = ?, rows_count = ?, cols_count = ?,
                    uploaded_at = ?, last_opened_at = ?
                WHERE id = ?
                """,
                (rel_path, len(file_bytes), int(rows_count), int(cols_count), now, now, file_id),
            )
        else:
            cur = conn.execute(
                """
                INSERT INTO user_files
                    (user_id, filename, file_path, file_size_bytes, rows_count, cols_count, uploaded_at, last_opened_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (int(user_id), safe_name, rel_path, len(file_bytes), int(rows_count), int(cols_count), now, now),
            )
            file_id = int(cur.lastrowid)

    return {
        "id": file_id,
        "user_id": int(user_id),
        "filename": safe_name,
        "file_path": rel_path,
        "file_size_bytes": len(file_bytes),
        "rows_count": int(rows_count),
        "cols_count": int(cols_count),
        "uploaded_at": now,
        "last_opened_at": now,
    }


def list_user_files(user_id: int, limit: int = 20) -> List[Dict[str, Any]]:
    """Return the user's recent uploaded files ordered by most recently opened."""
    init_db()
    with _get_connection() as conn:
        rows = conn.execute(
            """
            SELECT id, user_id, filename, file_path, file_size_bytes, rows_count, cols_count,
                   uploaded_at, last_opened_at
            FROM user_files
            WHERE user_id = ?
            ORDER BY last_opened_at DESC, id DESC
            LIMIT ?
            """,
            (int(user_id), int(limit)),
        ).fetchall()
    return [dict(r) for r in rows]


def touch_user_file(user_id: int, file_id: int) -> None:
    """Update last_opened_at timestamp when a user re-opens a previous file."""
    init_db()
    now = _utc_now_iso()
    with _get_connection() as conn:
        conn.execute(
            "UPDATE user_files SET last_opened_at = ? WHERE id = ? AND user_id = ?",
            (now, int(file_id), int(user_id)),
        )


def read_user_file_bytes(user_id: int, file_id: int) -> Optional[Tuple[str, bytes]]:
    """Load file bytes for a stored user file if owned by user_id and present on disk."""
    init_db()
    with _get_connection() as conn:
        row = conn.execute(
            "SELECT filename, file_path FROM user_files WHERE id = ? AND user_id = ? LIMIT 1",
            (int(file_id), int(user_id)),
        ).fetchone()
    if row is None:
        return None
    full_path = (USER_UPLOADS_ROOT / row["file_path"]).resolve()
    if not full_path.exists() or not full_path.is_file():
        return None
    # Guard against path traversal outside USER_UPLOADS_ROOT
    try:
        full_path.relative_to(USER_UPLOADS_ROOT.resolve())
    except ValueError:
        return None
    touch_user_file(user_id, file_id)
    return str(row["filename"]), full_path.read_bytes()


def delete_user_file(user_id: int, file_id: int) -> bool:
    """Delete a stored file record and remove its file from disk."""
    init_db()
    with _get_connection() as conn:
        row = conn.execute(
            "SELECT file_path FROM user_files WHERE id = ? AND user_id = ? LIMIT 1",
            (int(file_id), int(user_id)),
        ).fetchone()
        if row is None:
            return False
        conn.execute(
            "DELETE FROM user_files WHERE id = ? AND user_id = ?",
            (int(file_id), int(user_id)),
        )
    full_path = (USER_UPLOADS_ROOT / row["file_path"]).resolve()
    try:
        full_path.relative_to(USER_UPLOADS_ROOT.resolve())
        if full_path.exists():
            full_path.unlink()
    except ValueError:
        pass
    return True


def _serialize_charts(charts: Optional[List[go.Figure]]) -> str:
    if not charts:
        return "[]"
    serialized: List[str] = []
    for fig in charts:
        try:
            serialized.append(fig.to_json())
        except Exception:
            continue
    return json.dumps(serialized)


def _deserialize_charts(charts_json: str) -> List[go.Figure]:
    if not charts_json:
        return []
    try:
        raw_list = json.loads(charts_json)
    except Exception:
        return []
    figs: List[go.Figure] = []
    for item in raw_list:
        try:
            figs.append(pio.from_json(item))
        except Exception:
            continue
    return figs


def save_chat_message(
    user_id: int,
    role: str,
    content: str,
    dataset_name: Optional[str] = None,
    charts: Optional[List[go.Figure]] = None,
    tool_trace: Optional[List[Dict[str, Any]]] = None,
) -> int:
    """Persist a chat message (including charts and tool trace) for a user."""
    init_db()
    now = _utc_now_iso()
    charts_str = _serialize_charts(charts)
    trace_str = json.dumps(tool_trace or [], default=str)

    with _get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO chat_messages (user_id, dataset_name, role, content, charts_json, tool_trace_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (int(user_id), dataset_name, role, content, charts_str, trace_str, now),
        )
        return int(cur.lastrowid)


def load_user_chat_history(
    user_id: int,
    dataset_name: Optional[str] = None,
    limit: int = 80,
) -> List[Dict[str, Any]]:
    """
    Load persisted chat history for a user (optionally filtered by dataset_name).
    Returns messages in chronological order with reconstructed Plotly figures.
    """
    init_db()
    with _get_connection() as conn:
        if dataset_name:
            rows = conn.execute(
                """
                SELECT id, dataset_name, role, content, charts_json, tool_trace_json, created_at
                FROM chat_messages
                WHERE user_id = ? AND dataset_name = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(user_id), dataset_name, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, dataset_name, role, content, charts_json, tool_trace_json, created_at
                FROM chat_messages
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(user_id), int(limit)),
            ).fetchall()

    messages: List[Dict[str, Any]] = []
    for r in reversed(rows):
        try:
            trace = json.loads(r["tool_trace_json"] or "[]")
        except Exception:
            trace = []
        messages.append(
            {
                "id": int(r["id"]),
                "dataset_name": r["dataset_name"],
                "role": r["role"],
                "content": r["content"],
                "charts": _deserialize_charts(r["charts_json"]),
                "tool_trace": trace,
                "created_at": r["created_at"],
            }
        )
    return messages


def clear_user_chat_history(user_id: int, dataset_name: Optional[str] = None) -> None:
    """Delete persisted chat history for a user (all or for a specific dataset)."""
    init_db()
    with _get_connection() as conn:
        if dataset_name:
            conn.execute(
                "DELETE FROM chat_messages WHERE user_id = ? AND dataset_name = ?",
                (int(user_id), dataset_name),
            )
        else:
            conn.execute(
                "DELETE FROM chat_messages WHERE user_id = ?",
                (int(user_id),),
            )
