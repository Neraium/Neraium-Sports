"""The Odds API v4 adapter. Preserve actual snapshot observation times, never backdate.

Historical access requires the user's provider subscription. Raw responses are
immutable and API keys are never written into provenance or error messages.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from .data import read_frame, write_json
from .markets import QUOTE_COLUMNS, quotes

TEAM_NAMES = dict(
    zip(
        [
            "Arizona Cardinals",
            "Atlanta Falcons",
            "Baltimore Ravens",
            "Buffalo Bills",
            "Carolina Panthers",
            "Chicago Bears",
            "Cincinnati Bengals",
            "Cleveland Browns",
            "Dallas Cowboys",
            "Denver Broncos",
            "Detroit Lions",
            "Green Bay Packers",
            "Houston Texans",
            "Indianapolis Colts",
            "Jacksonville Jaguars",
            "Kansas City Chiefs",
            "Las Vegas Raiders",
            "Los Angeles Chargers",
            "Los Angeles Rams",
            "Miami Dolphins",
            "Minnesota Vikings",
            "New England Patriots",
            "New Orleans Saints",
            "New York Giants",
            "New York Jets",
            "Philadelphia Eagles",
            "Pittsburgh Steelers",
            "San Francisco 49ers",
            "Seattle Seahawks",
            "Tampa Bay Buccaneers",
            "Tennessee Titans",
            "Washington Commanders",
        ],
        [
            "ARI",
            "ATL",
            "BAL",
            "BUF",
            "CAR",
            "CHI",
            "CIN",
            "CLE",
            "DAL",
            "DEN",
            "DET",
            "GB",
            "HOU",
            "IND",
            "JAX",
            "KC",
            "LV",
            "LAC",
            "LA",
            "MIA",
            "MIN",
            "NE",
            "NO",
            "NYG",
            "NYJ",
            "PHI",
            "PIT",
            "SF",
            "SEA",
            "TB",
            "TEN",
            "WAS",
        ],
    )
)
TEAM_NAMES.update(
    {
        "Washington Football Team": "WAS",
        "Washington Redskins": "WAS",
        "Oakland Raiders": "LV",
        "San Diego Chargers": "LAC",
        "St. Louis Rams": "LA",
    }
)


def normalize(envelope, games):
    payload = envelope["payload"]
    historical = isinstance(payload, dict) and "timestamp" in payload
    observed = pd.Timestamp(
        payload["timestamp"] if historical else envelope["retrieved_at"]
    )
    if observed.tzinfo is None:
        raise ValueError("Snapshot observation requires an explicit timezone")
    if (
        historical
        and envelope.get("requested_at")
        and observed > pd.Timestamp(envelope["requested_at"])
    ):
        raise ValueError(
            "Historical provider returned a snapshot after the requested time"
        )
    events = payload["data"] if historical else payload
    rows, rejected = [], []
    for event in events:
        kickoff = pd.Timestamp(event["commence_time"])
        if kickoff <= observed:
            rejected.append({"event": event["id"], "reason": "started before snapshot"})
            continue
        home, away = (
            TEAM_NAMES.get(event["home_team"]),
            TEAM_NAMES.get(event["away_team"]),
        )
        matches = games[
            (games.home_team == home)
            & (games.away_team == away)
            & ((games.kickoff - kickoff).abs() <= pd.Timedelta(hours=6))
        ]
        if len(matches) != 1:
            rejected.append(
                {"event": event["id"], "reason": "no unique team/kickoff match"}
            )
            continue
        for book in event["bookmakers"]:
            for market in book["markets"]:
                kind = {"h2h": "moneyline", "spreads": "spread", "totals": "total"}.get(
                    market["key"]
                )
                if kind is None:
                    continue
                updated = pd.Timestamp(
                    market.get("last_update", book.get("last_update"))
                )
                if pd.isna(updated) or updated.tzinfo is None or updated > observed:
                    raise ValueError("Invalid bookmaker update time in snapshot")
                for outcome in market["outcomes"]:
                    name = outcome["name"]
                    side = {
                        event["home_team"]: "home",
                        event["away_team"]: "away",
                        "Over": "over",
                        "Under": "under",
                    }.get(name)
                    if side is None:
                        raise ValueError("Unsupported outcome (three-way/tie market)")
                    rows.append(
                        {
                            "game_id": matches.game_id.iloc[0],
                            "market": kind,
                            "side": side,
                            "line": 0.0 if kind == "moneyline" else outcome["point"],
                            "price": outcome["price"],
                            "observed_at": observed,
                            "quote_updated_at": updated,
                            "book": book["key"],
                            "source": f"the-odds-api:v4:{event['id']}",
                            "is_closing": False,
                        }
                    )
    frame = pd.DataFrame(rows, columns=QUOTE_COLUMNS + ["quote_updated_at"])
    return quotes(frame, games), rejected


def fetch_snapshot(out, book, at=None):
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        raise ValueError(
            "Set ODDS_API_KEY for provider access, or import an existing raw snapshot"
        )
    historical = at is not None
    endpoint = (
        "https://api.the-odds-api.com/v4/"
        + ("historical/" if historical else "")
        + "sports/americanfootball_nfl/odds"
    )
    params = {
        "apiKey": key,
        "bookmakers": book,
        "markets": "h2h,spreads,totals",
        "oddsFormat": "american",
        "dateFormat": "iso",
    }
    if historical:
        stamp = pd.Timestamp(at)
        if stamp.tzinfo is None:
            raise ValueError("Historical request needs a timezone")
        params["date"] = stamp.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        with urlopen(endpoint + "?" + urlencode(params), timeout=60) as response:
            payload = json.load(response)
            quota = {
                k: response.headers.get(k)
                for k in ["x-requests-remaining", "x-requests-used", "x-requests-last"]
            }
    except HTTPError as error:
        raise ValueError(
            f"Odds provider HTTP {error.code}; check subscription/quota. Credentials omitted."
        ) from None
    except URLError:
        raise ValueError("Odds provider network failure; credentials omitted") from None
    value = {
        "endpoint": endpoint,
        "book": book,
        "requested_at": at,
        "retrieved_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "quota": quota,
        "payload": payload,
    }
    write_json(out, value)
    return value


def collect(games_path, out_dir, book, dates=None, snapshot_paths=None):
    from .pipeline import fresh, manifest

    out = fresh(out_dir)
    games = read_frame(games_path)
    frames, issues = [], []
    inputs = [Path(games_path)]
    if snapshot_paths:
        envelopes = []
        for path in snapshot_paths:
            inputs.append(Path(path))
            envelopes.append(json.loads(Path(path).read_text()))
    else:
        envelopes = []
        for i, stamp in enumerate(dates or [None]):
            path = out / f"snapshot-{i:04d}.json"
            envelopes.append(fetch_snapshot(path, book, stamp))
    for envelope in envelopes:
        frame, rejected = normalize(envelope, games)
        frames.append(frame[frame.book.eq(book)])
        issues.extend(rejected)
    combined = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=QUOTE_COLUMNS)
    )
    # Repeated exact observations are harmless; conflicting observations fail validation.
    combined = quotes(combined.drop_duplicates(), games)
    combined.to_parquet(out / "quotes.parquet", index=False)
    write_json(
        out / "coverage.json",
        {
            "quotes": len(combined),
            "rejected_events": issues,
            "closing_policy": "Not inferred. is_closing remains false unless certified externally.",
        },
    )
    return manifest(
        out,
        inputs,
        {"book": book, "requested_dates": dates, "provider": "the-odds-api-v4"},
    )
