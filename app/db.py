import sqlite3
from pathlib import Path
from typing import Any, Dict, List

DB_PATH = Path(__file__).resolve().parent / "app.db"

def _connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    con = _connect()
    cur = con.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        model_version TEXT,
        latency_ms REAL,
        input_json TEXT NOT NULL,
        predicted_id INTEGER,
        predicted_label TEXT,
        confidence REAL
    );
    """)
    con.commit()
    con.close()

def insert_prediction(*, created_at: str, model_version: str, latency_ms: float,
                      input_json: str, predicted_id: int, predicted_label: str, confidence: float) -> int:
    con = _connect()
    cur = con.cursor()
    cur.execute("""
        INSERT INTO predictions (created_at, model_version, latency_ms, input_json, predicted_id, predicted_label, confidence)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (created_at, model_version, latency_ms, input_json, predicted_id, predicted_label, confidence))
    con.commit()
    rid = cur.lastrowid
    con.close()
    return rid

def list_predictions(limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    con = _connect()
    cur = con.cursor()
    cur.execute("""
        SELECT id, created_at, model_version, latency_ms, predicted_id, predicted_label, confidence, input_json
        FROM predictions
        ORDER BY id DESC
        LIMIT ? OFFSET ?
    """, (limit, offset))
    rows = [dict(r) for r in cur.fetchall()]
    con.close()
    return rows

def count_predictions() -> int:
    con = _connect()
    cur = con.cursor()
    cur.execute("SELECT COUNT(*) AS c FROM predictions")
    c = cur.fetchone()["c"]
    con.close()
    return int(c)

def clear_predictions():
    con = _connect()
    cur = con.cursor()
    cur.execute("DELETE FROM predictions")
    con.commit()
    con.close()
