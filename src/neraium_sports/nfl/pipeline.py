"""Reproducible artifacts and end-to-end orchestration."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import VERSION
from .backtest import report, walk_forward
from .data import (
    PBP_URL,
    SCHEDULE_URL,
    digest,
    download,
    read_frame,
    schedule,
    write_json,
)
from .ep import PriorSeasonEP, prepare
from .features import team_games
from .markets import QUOTE_COLUMNS, quotes, references
from .matchups import build_matchups
from .model import MODEL_SPEC, chronological_train, fit_models, market_dataset, predict

PBP_COLUMNS = [
    "game_id",
    "season",
    "week",
    "play_id",
    "posteam",
    "defteam",
    "play_type",
    "down",
    "qtr",
    "ydstogo",
    "yardline_100",
    "half_seconds_remaining",
    "touchdown",
    "td_team",
    "field_goal_result",
    "safety",
    "yards_gained",
    "interception",
    "fumble_lost",
    "qb_dropback",
    "third_down_converted",
    "sack",
    "qb_hit",
    "qb_kneel",
    "qb_spike",
]


def fresh(path):
    path = Path(path)
    if path.exists():
        raise ValueError(f"Refusing to overwrite {path}; use a fresh output directory")
    path.mkdir(parents=True)
    return path


def manifest(out, inputs, config):
    source_files = sorted(Path(__file__).parent.glob("*.py"))
    source_sha = hashlib.sha256(
        b"".join(p.name.encode() + p.read_bytes() for p in source_files)
    ).hexdigest()
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], text=True, capture_output=True, check=False
    ).stdout.strip()
    contents = {
        "version": VERSION,
        "source_sha256": source_sha,
        "git_revision": revision,
        "dependencies": {
            name: importlib.metadata.version(name)
            for name in ["numpy", "pandas", "scipy", "scikit-learn", "pyarrow"]
        },
        "config": config,
        "inputs": {str(p): digest(Path(p)) for p in inputs},
        "outputs": {
            p.name: digest(p)
            for p in sorted(out.iterdir())
            if p.is_file() and p.name != "manifest.json"
        },
    }
    contents["run_id"] = hashlib.sha256(
        json.dumps(contents, sort_keys=True).encode()
    ).hexdigest()
    write_json(out / "manifest.json", contents)
    return contents


def verify(directory):
    root = Path(directory)
    saved = json.loads((root / "manifest.json").read_text())
    for name, checksum in saved["outputs"].items():
        if digest(root / name) != checksum:
            raise ValueError(f"Artifact integrity failure: {name}")
    return saved


def build(seasons, raw_dir, out_dir):
    seasons = sorted(set(seasons))
    if not seasons or min(seasons) < 2000:
        raise ValueError(
            "Use seasons >=2000 with verified kickoff times; first requested season is EP warmup"
        )
    root, out = Path(raw_dir), fresh(out_dir)
    source_paths = []
    schedule_path = root / "games.csv"
    download(SCHEDULE_URL, schedule_path)
    source_paths.append(schedule_path)
    games = schedule(pd.read_csv(schedule_path), seasons)
    games.to_parquet(out / "games.parquet", index=False)
    references(games).to_csv(out / "market_references.csv", index=False)
    training, frames = [], []
    for season in seasons:
        print(f"Building NFL {season} (EP trained on seasons < {season})", flush=True)
        path = root / f"pbp_{season}.parquet"
        download(PBP_URL.format(season=season), path)
        source_paths.append(path)
        columns = pq.ParquetFile(path).schema.names
        required = {
            "game_id",
            "season",
            "play_id",
            "posteam",
            "defteam",
            "play_type",
            "down",
            "qtr",
            "ydstogo",
            "yardline_100",
            "half_seconds_remaining",
            "touchdown",
            "td_team",
            "field_goal_result",
            "safety",
        }
        if required - set(columns):
            raise ValueError(f"Missing PBP fields: {required - set(columns)}")
        raw = pd.read_parquet(path, columns=[c for c in PBP_COLUMNS if c in columns])
        raw = raw[raw.game_id.isin(games.game_id)].reset_index(drop=True)
        if raw.empty:
            print(f"No completed PBP for {season}; schedule retained", flush=True)
            continue
        if raw.duplicated(["game_id", "play_id"]).any():
            raise ValueError("Duplicate plays")
        prepared = prepare(raw)
        prior = (
            pd.concat(training, ignore_index=True) if training else prepared.iloc[:0]
        )
        scored = PriorSeasonEP().fit(prior).transform(prepared)
        frames.append(team_games(scored, games[games.season == season]))
        completed = games[
            games.season.eq(season)
            & games.home_score.notna()
            & games.away_score.notna()
        ].game_id
        training.append(
            prepared.loc[
                prepared.game_id.isin(completed),
                ["state_key", "ep_target", "season", "down", "posteam"],
            ]
        )
    if not frames:
        raise ValueError("No completed team games")
    teams = pd.concat(frames, ignore_index=True)
    teams.to_parquet(out / "team_games.parquet", index=False)
    write_json(
        out / "quality.json",
        {
            "team_games": len(teams),
            "seasons": seasons,
            "missing_fraction": {
                c: float(teams[c].isna().mean()) for c in teams.select_dtypes("number")
            },
            "temporal_contract": "kickoff+48h availability proxy; frozen prior-season EP; latest corrected PBP and schedule, NOT historical source vintages",
        },
    )
    return manifest(
        out,
        source_paths,
        {
            "seasons": seasons,
            "availability_lag_hours": 48,
            "ep": "prior-season-next-score-binned-shrink50-v1",
        },
    )


def analyze(build_dir, out_dir, decision_hours):
    verify(build_dir)
    root, out = Path(build_dir), fresh(out_dir)
    games, teams = (
        read_frame(root / "games.parquet"),
        read_frame(root / "team_games.parquet"),
    )
    matchups = build_matchups(games, teams, decision_hours)
    matchups.to_parquet(out / "matchups.parquet", index=False)
    return manifest(
        out,
        [root / "games.parquet", root / "team_games.parquet"],
        {"decision_hours": decision_hours},
    )


def load_quotes(path, games):
    if path:
        return quotes(read_frame(path), games)
    empty = pd.DataFrame(columns=QUOTE_COLUMNS)
    empty["observed_at"] = pd.Series(dtype="datetime64[ns, UTC]")
    empty["is_closing"] = pd.Series(dtype=bool)
    return empty


def run_backtest(analysis_dir, quotes_path, book, out_dir, max_age=24):
    verify(analysis_dir)
    root, out = Path(analysis_dir), fresh(out_dir)
    matchups = read_frame(root / "matchups.parquet")
    q = load_quotes(quotes_path, matchups)
    data = market_dataset(matchups, q, book, max_age)
    predictions = walk_forward(data, q)
    predictions.to_parquet(out / "predictions.parquet", index=False)
    summary = report(predictions, len(matchups), len(data))
    write_json(out / "report.json", summary)
    inputs = [root / "matchups.parquet"] + ([Path(quotes_path)] if quotes_path else [])
    manifest(
        out, inputs, {"book": book, "max_quote_age_hours": max_age, "model": MODEL_SPEC}
    )
    return summary


def board(
    build_dir, analysis_dir, quotes_path, book, out_dir, as_of, days=7, max_age=24
):
    verify(build_dir)
    analysis_manifest = verify(analysis_dir)
    root, out = Path(build_dir), fresh(out_dir)
    # Prevent mixing historical matchup artifacts with a different team/schedule build.
    for name in ["games.parquet", "team_games.parquet"]:
        if digest(root / name) not in analysis_manifest["inputs"].values():
            raise ValueError("Analysis and board build snapshots differ")
    games, teams = (
        read_frame(root / "games.parquet"),
        read_frame(root / "team_games.parquet"),
    )
    now = pd.Timestamp(as_of)
    if now.tzinfo is None:
        raise ValueError("as-of must include timezone")
    upcoming = games[
        (games.kickoff > now) & (games.kickoff <= now + pd.Timedelta(days=days))
    ]
    current = build_matchups(upcoming, teams, as_of=now)
    q = load_quotes(quotes_path, games)
    historical = read_frame(Path(analysis_dir) / "matchups.parquet")
    historical = historical[historical.decision_at < now]
    historical_data = market_dataset(historical, q, book, max_age)
    oos = walk_forward(historical_data, q)
    current_data = (
        market_dataset(current, q, book, max_age) if len(current) else pd.DataFrame()
    )
    candidates, display = [], []
    models = {}
    if not historical_data.empty:
        for market in ["spread", "total", "moneyline"]:
            train = chronological_train(historical_data, now, market)
            eligible = historical_data[
                (historical_data.available_at < now) & historical_data.market.eq(market)
            ]
            push = (eligible.primary_result.eq("PUSH").sum() + 0.5) / (
                len(eligible) + 1
            )
            models[market] = (fit_models(train), len(train), push)
    reference_lines = references(upcoming)
    for row in current.to_dict("records"):
        record = {
            "game_id": row["game_id"],
            "matchup": f"{row['away_team']} @ {row['home_team']}",
            "kickoff": row["kickoff"],
            "home_state": row["home_state"],
            "away_state": row["away_state"],
            "history_min": row["history_min"],
            "structural_evidence": f"home/away shift {row['home_shift']:.2f}/{row['away_shift']:.2f}; attack EPA {row['home_attack']:.3f}/{row['away_attack']:.3f}; persistence {row['home_persistence']:.2f}/{row['away_persistence']:.2f}",
            "grade": "PASS",
            "estimated_edge": None,
            "evidence_n": 0,
            "reason": "No fresh timestamped two-sided market",
        }
        found = (
            current_data[current_data.game_id == row["game_id"]]
            if not current_data.empty
            else pd.DataFrame()
        )
        if row["history_min"] < 9:
            record["structural_evidence"] = (
                "Insufficient in-season structural history (minimum 9 completed, available games per team)"
            )
        if found.empty:
            refs = (
                reference_lines[reference_lines.game_id.eq(row["game_id"])]
                if not reference_lines.empty
                else pd.DataFrame()
            )
            refs = refs[refs.side.isin(["home", "over"])] if not refs.empty else refs
            if refs.empty:
                display.append(
                    record
                    | {
                        "market": "unavailable",
                        "line": None,
                        "price": None,
                        "line_status": "MISSING",
                    }
                )
            for ref in refs.to_dict("records"):
                display.append(
                    record
                    | {k: ref[k] for k in ["market", "side", "line", "price"]}
                    | {"line_status": "REFERENCE_ONLY_UNTIMED"}
                )
        for entry in found.to_dict("records"):
            model, n, push = models.get(entry["market"], (None, 0, 0.03))
            candidate = predict(model, entry, oos, n, now, push)
            shown = record | {
                "market": entry["market"],
                "side": entry["side"],
                "line": entry["line"],
                "price": entry["price"],
                "reason": "Insufficient model training history",
                "line_status": "TIMESTAMPED",
            }
            if candidate:
                # Never publish historical outcome fields as part of a recommendation.
                for col in [
                    "home_score",
                    "away_score",
                    "primary_won",
                    "primary_result",
                    "result",
                    "net_units",
                ]:
                    candidate.pop(col, None)
                candidates.append(candidate)
                shown.update(
                    {
                        k: candidate[k]
                        for k in [
                            "side",
                            "line",
                            "price",
                            "grade",
                            "reason",
                            "evidence_n",
                        ]
                    }
                )
                shown["estimated_edge"] = candidate["validated_edge"]
            display.append(shown)
    pd.DataFrame(display).to_csv(out / "board.csv", index=False)
    input_paths = [
        root / "games.parquet",
        root / "team_games.parquet",
        Path(analysis_dir) / "matchups.parquet",
    ] + ([Path(quotes_path)] if quotes_path else [])
    # Stable recommendation identity depends on inputs, timestamp, config and code.
    identity = hashlib.sha256(
        json.dumps(
            {
                "inputs": [digest(p) for p in input_paths],
                "as_of": str(now),
                "book": book,
                "model": MODEL_SPEC,
                "source": hashlib.sha256(
                    b"".join(
                        p.read_bytes()
                        for p in sorted(Path(__file__).parent.glob("*.py"))
                    )
                ).hexdigest(),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    clean = pd.DataFrame(candidates).replace([np.inf, -np.inf], np.nan)
    recommendations = json.loads(clean.to_json(orient="records", date_format="iso"))
    for item in recommendations:
        item["run_id"] = identity
    write_json(out / "recommendations.json", recommendations)
    manifest(
        out,
        input_paths,
        {
            "as_of": str(now),
            "days": days,
            "book": book,
            "max_quote_age_hours": max_age,
            "model": MODEL_SPEC,
        },
    )
    return display
