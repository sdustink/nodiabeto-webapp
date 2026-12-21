"""Accounts and login sessions."""
import re
import sqlite3
from datetime import datetime, timedelta, timezone

from . import config, security
from .errors import ApiError

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def normalize_email(email: str) -> str:
    return email.strip().lower()


def is_valid_email(email: str) -> bool:
    return len(email) <= 254 and bool(_EMAIL_RE.match(email))


def _user_dict(row) -> dict:
    return {"id": row["id"], "name": row["name"], "email": row["email"]}


def create_user(conn: sqlite3.Connection, name: str, email: str, password: str) -> dict:
    name = " ".join(name.split())
    email = normalize_email(email)
    if not name:
        raise ApiError(422, "Please enter a name.")
    if not is_valid_email(email):
        raise ApiError(422, "Enter a valid email address.")
    try:
        cursor = conn.execute(
            "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (name, email, security.hash_password(password), _now().isoformat()),
        )
        conn.commit()
    except sqlite3.IntegrityError:
        raise ApiError(409, "An account with this email already exists. Try logging in instead.")
    return {"id": cursor.lastrowid, "name": name, "email": email}


def authenticate(conn: sqlite3.Connection, email: str, password: str) -> dict:
    row = conn.execute("SELECT * FROM users WHERE email = ?", (normalize_email(email),)).fetchone()
    if row is None:
        security.verify_password(password, security.DUMMY_HASH)
        raise ApiError(401, "Email or password is incorrect.")
    if not security.verify_password(password, row["password_hash"]):
        raise ApiError(401, "Email or password is incorrect.")
    return _user_dict(row)


def create_session(conn: sqlite3.Connection, user_id: int) -> str:
    """Stores a new session and returns the token to put in the cookie."""
    now = _now()
    conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now.isoformat(),))
    token = security.new_session_token()
    conn.execute(
        "INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
        (security.hash_token(token), user_id, now.isoformat(),
         (now + timedelta(days=config.SESSION_DAYS)).isoformat()),
    )
    conn.commit()
    return token


def get_user_by_token(conn: sqlite3.Connection, token: str):
    """Returns the user dict, or None when the token is unknown or expired."""
    if not token:
        return None
    row = conn.execute(
        """SELECT u.id, u.name, u.email, s.expires_at
           FROM sessions s JOIN users u ON u.id = s.user_id
           WHERE s.token_hash = ?""",
        (security.hash_token(token),),
    ).fetchone()
    if row is None or row["expires_at"] < _now().isoformat():
        return None
    return _user_dict(row)


def delete_session(conn: sqlite3.Connection, token: str) -> None:
    if token:
        conn.execute("DELETE FROM sessions WHERE token_hash = ?", (security.hash_token(token),))
        conn.commit()
