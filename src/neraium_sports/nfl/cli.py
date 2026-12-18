"""NFL research CLI. All artifact-producing commands refuse to overwrite outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import ledger
from .data import read_frame
from .markets import clv, quotes
from .odds_api import collect
from .pipeline import analyze, board, build, run_backtest


def parser():
    p = argparse.ArgumentParser(
        description="Neraium NFL: chronological structural and market research"
    )
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser(
        "build", help="Download immutable nflverse snapshots and build team-game data"
    )
    b.add_argument("--seasons", nargs="+", type=int, required=True)
    b.add_argument("--raw-dir", required=True)
    b.add_argument("--out", required=True)
    a = sub.add_parser(
        "analyze", help="Construct pre-decision team states and matchup features"
    )
    a.add_argument("--build", required=True)
    a.add_argument("--decision-hours", type=float, default=24)
    a.add_argument("--out", required=True)
    for name in ["backtest", "board"]:
        cmd = sub.add_parser(name)
        cmd.add_argument("--analysis", required=True)
        cmd.add_argument(
            "--quotes", help="CSV/parquet with verified quote observation timestamps"
        )
        cmd.add_argument(
            "--book",
            required=True,
            help="One fixed sportsbook; no ex-post line shopping",
        )
        cmd.add_argument("--max-quote-age-hours", type=float, default=24)
        cmd.add_argument("--out", required=True)
        if name == "board":
            cmd.add_argument("--build", required=True)
            cmd.add_argument(
                "--as-of",
                default=None,
                help="ISO-8601 timestamp with timezone; default now UTC",
            )
            cmd.add_argument("--days", type=int, default=7)
    odds = sub.add_parser(
        "odds", help="Fetch/import immutable live or historical The Odds API snapshots"
    )
    odds.add_argument("--games", required=True)
    odds.add_argument("--book", required=True)
    odds.add_argument("--out", required=True)
    odds_mode = odds.add_mutually_exclusive_group()
    odds_mode.add_argument(
        "--at",
        action="append",
        help="Historical ISO timestamp; repeat for multiple snapshots",
    )
    odds_mode.add_argument("--dates", help="JSON array of historical ISO timestamps")
    odds_mode.add_argument(
        "--snapshots",
        nargs="+",
        help="Import existing snapshot envelopes without network access",
    )
    rec = sub.add_parser(
        "record", help="Append one frozen recommendation to the bet ledger"
    )
    rec.add_argument("--ledger", required=True)
    rec.add_argument("--recommendations", required=True)
    rec.add_argument("--game-id", required=True)
    rec.add_argument(
        "--market", choices=["spread", "total", "moneyline"], required=True
    )
    rec.add_argument(
        "--paper",
        action="store_true",
        help="Record a diagnostic observation, including PASS",
    )
    st = sub.add_parser(
        "settle", help="Append a final result without editing the recommendation"
    )
    st.add_argument("--ledger", required=True)
    st.add_argument("--bet-id", required=True)
    st.add_argument("--home-score", type=float, required=True)
    st.add_argument("--away-score", type=float, required=True)
    st.add_argument("--at", required=True)
    st.add_argument("--source", required=True)
    st.add_argument("--void", action="store_true")
    st.add_argument("--quotes", help="Optional timestamped closing quotes for CLV")
    st.add_argument("--games", help="games.parquet, required with --quotes")
    ex = sub.add_parser(
        "ledger", help="Verify the ledger hash chain and export current records"
    )
    ex.add_argument("--ledger", required=True)
    ex.add_argument("--out", help="Optional JSON export; refuses overwrite")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.command == "build":
            value = build(args.seasons, args.raw_dir, args.out)
        elif args.command == "analyze":
            value = analyze(args.build, args.out, args.decision_hours)
        elif args.command in ["backtest", "board"]:
            if args.max_quote_age_hours <= 0:
                raise ValueError("Quote age must be positive")
            if args.command == "backtest":
                value = run_backtest(
                    args.analysis,
                    args.quotes,
                    args.book,
                    args.out,
                    args.max_quote_age_hours,
                )
            else:
                if args.days <= 0:
                    raise ValueError("days must be positive")
                value = board(
                    args.build,
                    args.analysis,
                    args.quotes,
                    args.book,
                    args.out,
                    args.as_of or pd.Timestamp.now(tz="UTC").isoformat(),
                    args.days,
                    args.max_quote_age_hours,
                )
                print(
                    pd.DataFrame(value).to_string(index=False)
                    if value
                    else "No scheduled games in the requested horizon."
                )
                return
        elif args.command == "odds":
            dates = json.loads(Path(args.dates).read_text()) if args.dates else args.at
            value = collect(args.games, args.out, args.book, dates, args.snapshots)
        elif args.command == "record":
            records = json.loads(Path(args.recommendations).read_text())
            selected = [
                r
                for r in records
                if r["game_id"] == args.game_id and r["market"] == args.market
            ]
            if len(selected) != 1:
                raise ValueError("Expected exactly one matching recommendation")
            value = {"bet_id": ledger.record(args.ledger, selected[0], args.paper)}
        elif args.command == "settle":
            closing = None
            if args.quotes:
                if not args.games:
                    raise ValueError("--games is required for closing-quote validation")
                q = quotes(read_frame(args.quotes), read_frame(args.games))
                records = [
                    r for r in ledger.export(args.ledger) if r["bet_id"] == args.bet_id
                ]
                if not records:
                    raise ValueError("Unknown bet ID")
                r = records[0] | {
                    "decision_at": pd.Timestamp(records[0]["decision_at"])
                }
                closing = clv(q, r, pd.Timestamp(r["kickoff"]))
            value = ledger.settle(
                args.ledger,
                args.bet_id,
                args.home_score,
                args.away_score,
                args.at,
                args.source,
                closing,
                args.void,
            )
        else:
            value = ledger.export(args.ledger)
            if args.out:
                with Path(args.out).open("x") as f:
                    json.dump(value, f, indent=2)
        print(json.dumps(value, indent=2, default=str, allow_nan=False))
    except (ValueError, FileNotFoundError) as error:
        print(f"NFL research error: {error}", file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
