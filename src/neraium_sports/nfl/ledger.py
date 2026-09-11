"""Append-only SQLite ledger. Recommendations and later settlement are distinct events."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from .markets import decimal_odds, settlement


def connect(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS events (
      sequence INTEGER PRIMARY KEY AUTOINCREMENT,
      event_id TEXT NOT NULL UNIQUE,
      bet_id TEXT NOT NULL,
      kind TEXT NOT NULL CHECK(kind IN ('recommendation','settlement')),
      recorded_at TEXT NOT NULL,
      payload TEXT NOT NULL,
      previous_hash TEXT NOT NULL,
      event_hash TEXT NOT NULL UNIQUE,
      UNIQUE(bet_id, kind)
    );
    CREATE TRIGGER IF NOT EXISTS no_update BEFORE UPDATE ON events
      BEGIN SELECT RAISE(ABORT, 'Ledger is append-only'); END;
    CREATE TRIGGER IF NOT EXISTS no_delete BEFORE DELETE ON events
      BEGIN SELECT RAISE(ABORT, 'Ledger is append-only'); END;
    """)
    return db


def append(db, bet_id, kind, payload):
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False, default=str)
    event_id = hashlib.sha256(f"{bet_id}:{kind}".encode()).hexdigest()
    with db:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute(
            "SELECT payload FROM events WHERE event_id=?", (event_id,)
        ).fetchone()
        if existing:
            if existing[0] != encoded:
                raise ValueError("Cannot overwrite an existing ledger event")
            return bet_id
        last = db.execute(
            "SELECT event_hash FROM events ORDER BY sequence DESC LIMIT 1"
        ).fetchone()
        previous = last[0] if last else "GENESIS"
        now = pd.Timestamp.now(tz="UTC").isoformat()
        event_hash = hashlib.sha256(
            f"{previous}|{event_id}|{now}|{encoded}".encode()
        ).hexdigest()
        db.execute(
            "INSERT INTO events(event_id,bet_id,kind,recorded_at,payload,previous_hash,event_hash) VALUES(?,?,?,?,?,?,?)",
            (event_id, bet_id, kind, now, encoded, previous, event_hash),
        )
    return bet_id


def record(path, recommendation, paper=False):
    required = {
        "game_id",
        "kickoff",
        "decision_at",
        "market",
        "side",
        "line",
        "price",
        "book",
        "source",
        "model_probability",
        "research_edge",
        "validated_edge",
        "grade",
        "model_spec",
        "run_id",
        "units",
        "observed_at",
    }
    if required - recommendation.keys():
        raise ValueError(
            f"Missing recommendation fields: {sorted(required - recommendation.keys())}"
        )
    r = {key: recommendation[key] for key in sorted(required)}
    r["paper"] = bool(paper)
    if r["grade"] not in ["A", "B", "C", "PASS"] or (
        r["grade"] == "PASS" and not paper
    ):
        raise ValueError("PASS can only be recorded as a paper observation")
    if r["grade"] != "PASS" and r["validated_edge"] is None:
        raise ValueError("Graded recommendations require validated edge")
    if float(r["units"]) != 1.0:
        raise ValueError("Research ledger uses one flat unit")
    decision, kickoff, observed = map(
        pd.Timestamp, [r["decision_at"], r["kickoff"], r["observed_at"]]
    )
    if (
        any(v.tzinfo is None for v in [decision, kickoff, observed])
        or not observed <= decision < kickoff
    ):
        raise ValueError("Invalid quote/decision/kickoff chronology")
    if not 0 <= float(r["model_probability"]) <= 1:
        raise ValueError("Invalid probability")
    decimal_odds(r["price"])
    # Validates market, side and numeric line without creating an outcome.
    settlement(r["market"], r["side"], float(r["line"]), r["price"], 0, 0)
    bet_id = hashlib.sha256(
        f"{r['run_id']}|{r['game_id']}|{decision.isoformat()}|{r['market']}|{r['book']}".encode()
    ).hexdigest()[:24]
    with closing(connect(path)) as db:
        return append(db, bet_id, "recommendation", r)


def settle(
    path,
    bet_id,
    home_score,
    away_score,
    settled_at,
    source,
    closing_values=None,
    void=False,
):
    if not source.strip():
        raise ValueError("Settlement source is required")
    with closing(connect(path)) as db:
        row = db.execute(
            "SELECT payload FROM events WHERE bet_id=? AND kind='recommendation'",
            (bet_id,),
        ).fetchone()
        if not row:
            raise ValueError("Unknown bet ID")
        rec = json.loads(row[0])
        stamp = pd.Timestamp(settled_at)
        if stamp.tzinfo is None or stamp <= pd.Timestamp(rec["kickoff"]):
            raise ValueError("Settlement must follow kickoff with explicit timezone")
        result = (
            {"result": "VOID", "net_units": 0.0}
            if void
            else settlement(
                rec["market"],
                rec["side"],
                rec["line"],
                rec["price"],
                home_score,
                away_score,
            )
        )
        payload = result | {
            "home_score": home_score,
            "away_score": away_score,
            "settled_at": stamp.isoformat(),
            "source": source,
            "clv_points": None,
            "clv_implied": None,
        }
        if closing_values:
            payload.update(
                {k: closing_values[k] for k in ["clv_points", "clv_implied"]}
            )
        append(db, bet_id, "settlement", payload)
        return payload


def export(path):
    with closing(connect(path)) as db:
        events = db.execute(
            "SELECT event_id,bet_id,kind,recorded_at,payload,previous_hash,event_hash FROM events ORDER BY sequence"
        ).fetchall()
    previous, bets = "GENESIS", {}
    for event_id, bet_id, kind, now, payload, parent, checksum in events:
        expected = hashlib.sha256(
            f"{previous}|{event_id}|{now}|{payload}".encode()
        ).hexdigest()
        if parent != previous or expected != checksum:
            raise ValueError("Ledger hash chain integrity failure")
        previous = checksum
        value = json.loads(payload)
        bets.setdefault(bet_id, {"bet_id": bet_id}).update(value)
        bets[bet_id][f"{kind}_recorded_at"] = now
    return list(bets.values())
