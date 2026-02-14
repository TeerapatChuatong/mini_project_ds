import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional
import json

DB_PATH = Path(__file__).resolve().parent / "app.db"

def _connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    con = _connect()
    cur = con.cursor()

    # CHANGED: create table if not exists, ensure we add 'confidence' column via migration
    cur.execute("""
    CREATE TABLE IF NOT EXISTS prediction_runs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        model_version TEXT,
        selected_track TEXT,
        job_detail_text TEXT,
        predicted_id INTEGER,
        predicted_label TEXT,
        topk_json TEXT,
        confidence REAL
    );
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS prediction_answers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id INTEGER NOT NULL,
        question_key TEXT,
        question_text TEXT,
        answer_value TEXT,
        FOREIGN KEY(run_id) REFERENCES prediction_runs(id) ON DELETE CASCADE
    );
    """)

    con.commit()
    # Migration: ensure 'confidence' column exists (safe for older SQLite versions)
    cur.execute("PRAGMA table_info(prediction_runs)")
    cols = [r[1] for r in cur.fetchall()]
    if 'confidence' not in cols:
        try:
            cur.execute("ALTER TABLE prediction_runs ADD COLUMN confidence REAL")
        except Exception:
            # If ALTER fails, ignore (best-effort). Older rows will have no confidence and code will fallback.
            pass
        con.commit()
    con.close()


def insert_run(*, created_at: str, model_version: str, selected_track: str, job_detail_text: str,
               predicted_id: int, predicted_label: str, topk_json: str, confidence: Optional[float] = None) -> int:
    con = _connect()
    cur = con.cursor()
    cur.execute(
        """
        INSERT INTO prediction_runs (created_at, model_version, selected_track, job_detail_text, predicted_id, predicted_label, topk_json, confidence)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (created_at, model_version, selected_track, job_detail_text, predicted_id, predicted_label, topk_json, confidence)
    )
    con.commit()
    rid = cur.lastrowid
    con.close()
    return rid


def insert_answers(run_id: int, answers: List[Dict[str, Any]]):
    con = _connect()
    cur = con.cursor()
    for a in answers:
        cur.execute(
            """
            INSERT INTO prediction_answers (run_id, question_key, question_text, answer_value)
            VALUES (?, ?, ?, ?)
            """,
            (run_id, a.get("question_key"), a.get("question_text"), a.get("answer_value"))
        )
    con.commit()
    con.close()


def list_predictions(limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    con = _connect()
    cur = con.cursor()
    cur.execute(
        """
        SELECT id, created_at, model_version, selected_track, job_detail_text, predicted_id, predicted_label, topk_json, confidence
        FROM prediction_runs
        ORDER BY id DESC
        LIMIT ? OFFSET ?
        """,
        (limit, offset)
    )
    rows = [dict(r) for r in cur.fetchall()]
    con.close()
    return rows


def get_run_detail(run_id: int) -> Optional[Dict[str, Any]]:
    con = _connect()
    cur = con.cursor()
    cur.execute("SELECT * FROM prediction_runs WHERE id = ?", (run_id,))
    run = cur.fetchone()
    if not run:
        con.close()
        return None
    rund = dict(run)
    cur.execute("SELECT question_key, question_text, answer_value FROM prediction_answers WHERE run_id = ? ORDER BY id ASC", (run_id,))
    answers = [dict(r) for r in cur.fetchall()]
    con.close()
    rund["answers"] = answers
    # parse topk_json if exists
    try:
        rund["topk"] = json.loads(rund.get("topk_json") or "[]")
    except Exception:
        rund["topk"] = []
    # CHANGED: ensure confidence field present and fallback to topk[0] if missing
    try:
        conf = rund.get("confidence")
        if conf is None:
            # fallback: try to read from topk[0].prob; handle both 0..1 and 0..100 stored values
            if rund.get("topk") and len(rund.get("topk")) > 0:
                p = rund.get("topk")[0].get("prob") or 0
                try:
                    pf = float(p)
                except Exception:
                    pf = 0.0
                if pf <= 1.0:
                    conf = pf * 100.0
                else:
                    conf = pf
            else:
                conf = 0.0
        rund["confidence"] = float(conf)
    except Exception:
        rund["confidence"] = 0.0
    return rund


def count_predictions() -> int:
    con = _connect()
    cur = con.cursor()
    cur.execute("SELECT COUNT(*) AS c FROM prediction_runs")
    c = cur.fetchone()["c"]
    con.close()
    return int(c)


def clear_predictions():
    con = _connect()
    cur = con.cursor()
    cur.execute("DELETE FROM prediction_answers")
    cur.execute("DELETE FROM prediction_runs")
    con.commit()
    con.close()


def delete_prediction(run_id: int):
    """Delete a single run and its answers by run_id."""
    con = _connect()
    cur = con.cursor()
    try:
        cur.execute("DELETE FROM prediction_answers WHERE run_id = ?", (run_id,))
        cur.execute("DELETE FROM prediction_runs WHERE id = ?", (run_id,))
        con.commit()
    finally:
        con.close()
