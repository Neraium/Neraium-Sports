"""Immutable source snapshots and conservative availability contracts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

SCHEDULE_URL = (
    "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
)
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
ALIASES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, path: Path) -> dict:
    """A run directory is a source snapshot; never silently refresh it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = path.with_suffix(path.suffix + ".json")
    if path.exists():
        if not meta.exists():
            raise ValueError(f"Missing provenance for {path}")
        result = json.loads(meta.read_text())
        if digest(path) != result["sha256"] or result["url"] != url:
            raise ValueError(f"Snapshot integrity failure: {path}")
        return result
    temporary = path.with_suffix(path.suffix + ".part")
    try:
        with urlopen(url, timeout=180) as response, temporary.open("wb") as output:
            while block := response.read(1024 * 1024):
                output.write(block)
        os.replace(temporary, path)
        result = {
            "url": url,
            "sha256": digest(path),
            "retrieved_at": pd.Timestamp.now(tz="UTC").isoformat(),
        }
        meta.write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        temporary.unlink(missing_ok=True)


def utc(values):
    for value in values:
        if pd.notna(value) and pd.Timestamp(value).tzinfo is None:
            raise ValueError(
                "Timestamps require an explicit timezone; naive dates are not executable observations"
            )
    return pd.to_datetime(values, utc=True, format="mixed", errors="raise")


def schedule(raw: pd.DataFrame, seasons: list[int]) -> pd.DataFrame:
    df = raw[
        raw.season.isin(seasons)
        & raw.game_type.isin(["REG", "POST", "WC", "DIV", "CON", "SB"])
    ].copy()
    if df.game_id.duplicated().any():
        raise ValueError("Duplicate schedule game IDs")
    # nflverse gametime is US Eastern, including international games.
    local = pd.to_datetime(df.gameday + " " + df.gametime.fillna(""), errors="coerce")
    df["kickoff"] = local.dt.tz_localize(
        "America/New_York", ambiguous="raise", nonexistent="raise"
    ).dt.tz_convert("UTC")
    df.loc[df.gametime.isna(), "kickoff"] = pd.NaT
    if df.kickoff.isna().any():
        raise ValueError(
            "Schedule has unknown kickoff times; supply a verified schedule snapshot"
        )
    for col in ["home_team", "away_team"]:
        df[col] = df[col].replace(ALIASES)
    # Publication lag proxy, not an assertion of actual historical vintage.
    df["available_at"] = df.kickoff + pd.Timedelta(hours=48)
    df["neutral"] = df.location.eq("Neutral").astype(int)
    return df.sort_values(["kickoff", "game_id"]).reset_index(drop=True)


def read_frame(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    for col in [
        "kickoff",
        "available_at",
        "decision_at",
        "observed_at",
        "quote_updated_at",
        "settled_at",
    ]:
        if col in df:
            df[col] = utc(df[col])
    return df


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False, default=str) + "\n"
    )
