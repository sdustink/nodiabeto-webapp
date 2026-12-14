"""Saving and reading prediction results."""
import json
import sqlite3
from datetime import datetime, timezone

from .errors import ApiError

TREND_POINTS = 10   # how many recent checks the dashboard chart shows


def save(conn: sqlite3.Connection, user_id: int, inputs: dict, result: dict) -> dict:
    """Stores a result and returns it with its id and createdAt."""
    created_at = datetime.now(timezone.utc).isoformat()
    cursor = conn.execute(
        """INSERT INTO predictions
           (user_id, created_at, risk_score, confidence, risk_level, inputs_json, result_json)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (user_id, created_at, result["riskScore"], result["confidence"], result["riskLevel"],
         json.dumps(inputs), json.dumps(result)),
    )
    conn.commit()
    return {"id": cursor.lastrowid, "createdAt": created_at, **result}


def _full(row) -> dict:
    return {"id": row["id"], "createdAt": row["created_at"], **json.loads(row["result_json"])}


def get(conn: sqlite3.Connection, user_id: int, prediction_id: int) -> dict:
    row = conn.execute(
        "SELECT * FROM predictions WHERE id = ? AND user_id = ?", (prediction_id, user_id)
    ).fetchone()
    if row is None:
        # Same answer whether it does not exist or belongs to someone else.
        raise ApiError(404, "We couldn't find that result.")
    return _full(row)


def list_history(conn: sqlite3.Connection, user_id: int, limit: int, offset: int = 0) -> dict:
    total = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE user_id = ?", (user_id,)
    ).fetchone()[0]
    rows = conn.execute(
        """SELECT id, created_at, risk_score, confidence, risk_level FROM predictions
           WHERE user_id = ? ORDER BY id DESC LIMIT ? OFFSET ?""",
        (user_id, limit, offset),
    ).fetchall()
    items = [
        {"id": r["id"], "createdAt": r["created_at"], "riskScore": r["risk_score"],
         "confidence": r["confidence"], "riskLevel": r["risk_level"]}
        for r in rows
    ]
    return {"items": items, "total": total}


def dashboard(conn: sqlite3.Connection, user_id: int) -> dict:
    total = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE user_id = ?", (user_id,)
    ).fetchone()[0]
    if total == 0:
        return {"hasResult": False, "latest": None, "changeSincePrevious": None,
                "trend": [], "total": 0}

    recent = conn.execute(
        "SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT ?",
        (user_id, TREND_POINTS),
    ).fetchall()
    latest = _full(recent[0])
    change = round(recent[0]["risk_score"] - recent[1]["risk_score"], 1) if len(recent) > 1 else None
    trend = [{"riskScore": r["risk_score"], "createdAt": r["created_at"]} for r in reversed(recent)]
    return {"hasResult": True, "latest": latest, "changeSincePrevious": change,
            "trend": trend, "total": total}
