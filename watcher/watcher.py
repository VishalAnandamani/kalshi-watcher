#!/usr/bin/env python3
"""Phase 1 watcher: compare live Kalshi cricket prices against the
win-probability model during real matches. READ-ONLY — no orders, no
keys, no accounts, no money.

The question this answers (the only test that can prove an edge): at the
moments the model says the chasing team is at <=10-15% with 60+ balls
left, what does Kalshi actually charge? If Kalshi charges ~7c when the
true win rate is ~10%, there is no edge. If it charges ~7c when the true
win rate is ~20%, there is.

Usage (from the kalshi-watcher/ directory):
    # connectivity check (Kalshi + ESPN, no match needed)
    python -m watcher check

    # discover live matches and their Kalshi markets
    python -m watcher discover --series 8661 --kalshi-series KXT20MATCH

    # watch one live match (ESPN series:event id, Kalshi event auto-matched)
    python -m watcher live --match 8661:1546705 --kalshi-series KXT20MATCH

    # watch with an explicit Kalshi event ticker
    python -m watcher live --match 8661:1546705 \\
        --kalshi-event KXT20MATCH-26NOV200600MUMVIDAR

    # dry run: replay a past Cricsheet match through the whole pipeline
    python -m watcher replay --match 1426312 --synthetic-market

Logs (data/): <slug>.jsonl (every poll), <slug>.csv (same, flat),
<slug>.flags.jsonl (flagged moments), <slug>.summary.json (per-match).
"""
import argparse
import csv
import datetime as dt
import json
import math
import os
import random
import re
import sys
import time

from .feeds import EspnFeed, CricsheetReplayFeed, MatchState
from .kalshi import KalshiClient, CRICKET_SERIES
from .matching import best_team_match, names_match
from .model import ChaseModel

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(HERE, "data")

# Flag thresholds (from 05d tuning): model <=15c (and <=10c) with 60+
# balls left is the entry zone the strategy cares about.
FLAG_MODEL = 0.15
FLAG_MODEL_TIGHT = 0.10
FLAG_MIN_BALLS = 60
FLAG_DIVERGENCE = 0.05  # 5pp model-vs-market gap (plan's edge threshold)

CSV_FIELDS = ["ts_utc", "match", "phase", "batting_team", "chasing_team",
              "balls_bowled", "balls_remaining", "runs_scored",
              "wickets_lost", "runs_required", "target",
              "model_prob", "kalshi_team", "kalshi_yes_bid",
              "kalshi_yes_ask", "kalshi_last", "kalshi_mid",
              "kalshi_spread", "kalshi_volume", "divergence_mid",
              "divergence_vs_bid", "divergence_vs_ask",
              "flag_15", "flag_10", "flag_divergence",
              "first_touch_15", "first_touch_10",
              "reduced", "dls_suspected", "status_text"]


def slugify(text):
    s = re.sub(r"[^a-z0-9]+", "-", (text or "match").lower()).strip("-")
    return s or "match"


def now_iso():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class MatchLogger:
    """JSONL + CSV poll log, flags log, and per-match summary."""

    def __init__(self, slug):
        os.makedirs(DATA_DIR, exist_ok=True)
        self.slug = slug
        self.jsonl_path = os.path.join(DATA_DIR, f"{slug}.jsonl")
        self.csv_path = os.path.join(DATA_DIR, f"{slug}.csv")
        self.flags_path = os.path.join(DATA_DIR, f"{slug}.flags.jsonl")
        self.summary_path = os.path.join(DATA_DIR, f"{slug}.summary.json")
        self._jsonl = open(self.jsonl_path, "a")
        self._flags = open(self.flags_path, "a")
        new_csv = not os.path.exists(self.csv_path) or \
            os.path.getsize(self.csv_path) == 0
        self._csv_f = open(self.csv_path, "a", newline="")
        self._csv = csv.DictWriter(self._csv_f, fieldnames=CSV_FIELDS)
        if new_csv:
            self._csv.writeheader()
        self.rows = []

    def log(self, row):
        self.rows.append(row)
        self._jsonl.write(json.dumps(row) + "\n")
        self._jsonl.flush()
        flat = {k: row.get(k) for k in CSV_FIELDS}
        self._csv.writerow(flat)
        self._csv_f.flush()
        if row.get("flag_15") or row.get("flag_10") or row.get("flag_divergence"):
            self._flags.write(json.dumps(row) + "\n")
            self._flags.flush()

    def write_summary(self, meta):
        rows = self.rows
        with_model = [r for r in rows if r.get("model_prob") is not None]
        with_both = [r for r in with_model
                     if r.get("kalshi_mid") is not None]
        flagged15 = [r for r in rows if r.get("flag_15")]
        flagged10 = [r for r in rows if r.get("flag_10")]
        flagged_both = [r for r in flagged15 if r.get("kalshi_mid") is not None]

        def stats(rs, key):
            vals = [r[key] for r in rs if r.get(key) is not None]
            if not vals:
                return {"n": 0}
            vals_sorted = sorted(vals)
            return {"n": len(vals),
                    "mean": round(sum(vals) / len(vals), 4),
                    "min": round(vals_sorted[0], 4),
                    "max": round(vals_sorted[-1], 4),
                    "median": round(vals_sorted[len(vals) // 2], 4)}

        summary = {
            "slug": self.slug, "generated_utc": now_iso(), **meta,
            "polls": len(rows),
            "polls_with_model": len(with_model),
            "polls_with_market": len(with_both),
            "flagged_15_count": len(flagged15),
            "flagged_10_count": len(flagged10),
            "flagged_with_market": len(flagged_both),
            "divergence_mid_all": stats(with_both, "divergence_mid"),
            "divergence_mid_flagged15": stats(flagged_both, "divergence_mid"),
            "spread_flagged15": stats(flagged_both, "kalshi_spread"),
            "first_touch_15": next(
                ({"ts": r["ts_utc"], "model_prob": r["model_prob"],
                  "kalshi_mid": r.get("kalshi_mid"),
                  "balls_remaining": r["balls_remaining"]}
                 for r in rows if r.get("first_touch_15")), None),
            "first_touch_10": next(
                ({"ts": r["ts_utc"], "model_prob": r["model_prob"],
                  "kalshi_mid": r.get("kalshi_mid"),
                  "balls_remaining": r["balls_remaining"]}
                 for r in rows if r.get("first_touch_10")), None),
            "chase_won": meta.get("chase_won"),
            "interpretation": _interpret(flagged_both, with_both),
        }
        with open(self.summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        return summary

    def close(self):
        self._jsonl.close()
        self._flags.close()
        self._csv_f.close()


def _interpret(flagged_both, with_both):
    if not flagged_both:
        return ("No flagged moments with a market price — the edge question "
                "could not be tested in this match.")
    divs = [r["divergence_mid"] for r in flagged_both]
    mean_div = sum(divs) / len(divs)
    over = sum(1 for d in divs if d < -0.02)
    under = sum(1 for d in divs if d > 0.02)
    return (f"At flagged moments (model <=15c, 60+ balls left), mean "
            f"model-minus-market divergence was {mean_div:+.3f} over "
            f"{len(divs)} polls: Kalshi priced the chaser ABOVE the model "
            f"in {over} polls and BELOW it in {under} polls. Positive "
            f"divergence (model > market) is the direction an edge would "
            f"need; a single match proves nothing — aggregate across "
            f"matches before concluding anything.")


class Watcher:
    """Poll loop: feed state + model prob + Kalshi quote -> logs."""

    def __init__(self, feed, kalshi=None, model=None, interval=60,
                 kalshi_event=None, kalshi_series=None,
                 synthetic_market=False, seed=7, verbose=True):
        self.feed = feed
        self.kalshi = kalshi or KalshiClient()
        self.model = model or ChaseModel()
        self.interval = interval
        self.kalshi_event = kalshi_event
        self.kalshi_series = kalshi_series
        self.synthetic_market = synthetic_market
        self.rng = random.Random(seed)
        self.verbose = verbose
        self._touched_15 = False
        self._touched_10 = False
        self._quotes = None  # {team -> Quote}, refreshed per poll

    def _resolve_kalshi_event(self, state):
        """Find the Kalshi event for this match (once, then cached)."""
        if self.kalshi_event:
            return self.kalshi_event
        if not self.kalshi_series or len(state.teams) < 2:
            return None
        today = dt.datetime.now(dt.timezone.utc).strftime("%y%b%d").upper()
        for date_code in (today, None):
            ev = self.kalshi.find_event(self.kalshi_series, state.teams[0],
                                        state.teams[1], date_code=date_code)
            if ev:
                self.kalshi_event = ev["event_ticker"]
                return self.kalshi_event
        return None

    def _market_quote(self, state):
        """Quote for the chasing team, or None if no market / no match."""
        if self.synthetic_market:
            return "synthetic"
        event = self._resolve_kalshi_event(state)
        if not event or not state.chasing_team:
            return None
        try:
            quotes = self.kalshi.quotes_by_team(event)
        except Exception as exc:  # noqa: BLE001 - keep watching on API errors
            print(f"[{now_iso()}] Kalshi error: {exc}", file=sys.stderr)
            return None
        if not quotes:
            return None
        team = best_team_match(state.chasing_team, list(quotes.keys()))
        if team is None:
            print(f"[{now_iso()}] WARNING: could not match chasing team "
                  f"'{state.chasing_team}' to Kalshi markets "
                  f"{sorted(quotes.keys())}", file=sys.stderr)
            return None
        return quotes[team]

    def _synthetic_quote(self, model_prob):
        """Plausible fake market price for dry runs (clearly labelled)."""
        mid = model_prob + self.rng.gauss(0, 0.02)
        mid = max(0.01, min(0.99, mid))
        return {"ticker": "SYNTHETIC", "team": "synthetic",
                "yes_bid": round(max(0.01, mid - 0.01), 4),
                "yes_ask": round(min(0.99, mid + 0.01), 4),
                "last_price": round(mid, 4), "mid": round(mid, 4),
                "spread": 0.02, "volume": None, "open_interest": None,
                "synthetic": True}

    def poll_once(self, match_id, logger, match_name):
        """One poll: returns (row, done)."""
        state = self.feed.get_state(match_id)
        row = {"ts_utc": now_iso(), "match": match_name, **state.as_dict()}
        model_prob = None
        ms = state.model_state()
        if ms is not None:
            model_prob = round(self.model.predict(ms), 4)
        row["model_prob"] = model_prob

        quote = None
        if state.is_live_chase:
            quote = self._market_quote(state)
        if quote == "synthetic" and model_prob is not None:
            q = self._synthetic_quote(model_prob)
            row.update({f"kalshi_{k}": v for k, v in q.items()
                        if k in ("yes_bid", "yes_ask", "last_price", "mid",
                                 "spread", "volume", "open_interest")})
            row["kalshi_team"] = "synthetic"
            row["kalshi_ticker"] = "SYNTHETIC"
            row["synthetic_market"] = True
        elif quote is not None:
            q = quote.as_dict()
            row.update({f"kalshi_{k}": v for k, v in q.items()
                        if k in ("yes_bid", "yes_ask", "last_price", "mid",
                                 "spread", "volume", "open_interest")})
            row["kalshi_team"] = q["team"]
            row["kalshi_ticker"] = q["ticker"]
        else:
            row.update({"kalshi_team": None, "kalshi_yes_bid": None,
                        "kalshi_yes_ask": None, "kalshi_last": None,
                        "kalshi_mid": None, "kalshi_spread": None,
                        "kalshi_volume": None})

        mid = row.get("kalshi_mid")
        if model_prob is not None and mid is not None:
            row["divergence_mid"] = round(model_prob - mid, 4)
            row["divergence_vs_bid"] = round(
                model_prob - row["kalshi_yes_bid"], 4) \
                if row.get("kalshi_yes_bid") else None
            row["divergence_vs_ask"] = round(
                model_prob - row["kalshi_yes_ask"], 4) \
                if row.get("kalshi_yes_ask") else None
        else:
            row["divergence_mid"] = None
            row["divergence_vs_bid"] = None
            row["divergence_vs_ask"] = None

        # flags
        in_zone = (model_prob is not None
                   and state.balls_remaining is not None
                   and state.balls_remaining >= FLAG_MIN_BALLS)
        row["flag_15"] = bool(in_zone and model_prob <= FLAG_MODEL)
        row["flag_10"] = bool(in_zone and model_prob <= FLAG_MODEL_TIGHT)
        row["flag_divergence"] = bool(
            row["divergence_mid"] is not None
            and abs(row["divergence_mid"]) >= FLAG_DIVERGENCE)
        row["first_touch_15"] = False
        row["first_touch_10"] = False
        if row["flag_15"] and not self._touched_15:
            row["first_touch_15"] = True
            self._touched_15 = True
        if row["flag_10"] and not self._touched_10:
            row["first_touch_10"] = True
            self._touched_10 = True

        logger.log(row)
        if self.verbose:
            self._print_row(row)
        done = state.phase in ("complete", "no_result")
        return row, done, state

    def _print_row(self, row):
        mp = row.get("model_prob")
        mid = row.get("kalshi_mid")
        bits = [f"{row['ts_utc'][11:19]} {row['phase']}"]
        if row.get("runs_scored") is not None:
            bits.append(f"{row['runs_scored']}/{row['wickets_lost']} "
                        f"({row['balls_bowled']} balls, "
                        f"need {row['runs_required']} off "
                        f"{row['balls_remaining']})")
        if mp is not None:
            bits.append(f"model {mp:.3f}")
        if mid is not None:
            bits.append(f"Kalshi mid {mid:.3f} "
                        f"(bid {row['kalshi_yes_bid']:.2f} / "
                        f"ask {row['kalshi_yes_ask']:.2f})")
        if row.get("divergence_mid") is not None:
            bits.append(f"div {row['divergence_mid']:+.3f}")
        flags = [f for f in ("flag_15", "flag_10", "flag_divergence")
                 if row.get(f)]
        if flags:
            bits.append("FLAGS: " + ",".join(flags))
        if row.get("reduced"):
            bits.append("REDUCED OVERS — model skipped")
        if row.get("dls_suspected"):
            bits.append("DLS suspected")
        print(" | ".join(bits))

    def run(self, match_id, match_name, logger, max_polls=None):
        """Poll until the match completes (or max_polls). Returns summary."""
        polls = 0
        errors = 0
        last_state = None
        try:
            while True:
                try:
                    _, done, last_state = self.poll_once(
                        match_id, logger, match_name)
                    errors = 0
                except Exception as exc:  # noqa: BLE001
                    errors += 1
                    print(f"[{now_iso()}] poll error ({errors}): {exc}",
                          file=sys.stderr)
                    if errors >= 10:
                        print("too many consecutive errors, stopping",
                              file=sys.stderr)
                        break
                    time.sleep(self.interval)
                    continue
                polls += 1
                if done:
                    print(f"[{now_iso()}] match complete")
                    break
                if max_polls and polls >= max_polls:
                    print(f"[{now_iso()}] max_polls={max_polls} reached")
                    break
                if self.interval > 0:
                    time.sleep(self.interval)
        except KeyboardInterrupt:
            print(f"\n[{now_iso()}] interrupted by user")
        meta = {"match": match_name, "match_id": match_id,
                "kalshi_event": self.kalshi_event,
                "kalshi_series": self.kalshi_series,
                "synthetic_market": self.synthetic_market,
                "poll_interval_s": self.interval,
                "model": self.model.trained_on,
                "chase_won": None,
                "winner": last_state.winner if last_state else None,
                "complete": bool(last_state and
                                 last_state.phase == "complete")}
        if last_state and last_state.phase == "complete" \
                and last_state.chasing_team:
            meta["chase_won"] = (last_state.winner == last_state.chasing_team)
        summary = logger.write_summary(meta)
        logger.close()
        return summary


# ---------------------------------------------------------------- CLI

def cmd_check(_args):
    """Connectivity check: Kalshi public API + ESPN site API."""
    print("Kalshi public API (no key):")
    k = KalshiClient()
    try:
        for ticker, title in CRICKET_SERIES:
            evs = k.list_events(ticker, limit=3)
            print(f"  {ticker} ({title}): {len(evs)} events "
                  f"(showing first: "
                  f"{evs[0]['event_ticker'] if evs else 'none'})")
    except Exception as exc:  # noqa: BLE001
        print(f"  ERROR: {exc}")
    print("ESPN site API (no key):")
    try:
        series = EspnFeed.discover_series()
        print(f"  active cricket series: {len(series)}")
        for s in series[:10]:
            print(f"    {s['series_id']}: {s['name']}")
        feed = EspnFeed()
        live = feed.list_live_matches()
        print(f"  live matches right now: {len(live)}")
        for m in live[:10]:
            print(f"    {m['match_id']}: {m['name']}")
    except Exception as exc:  # noqa: BLE001
        print(f"  ERROR: {exc}")


def cmd_discover(args):
    feed = EspnFeed()
    k = KalshiClient()
    live = feed.list_live_matches(series_id=args.series)
    print(f"live matches in series {args.series or 'ALL'}: {len(live)}")
    for m in live:
        line = f"  {m['match_id']}: {m['name']}"
        if args.kalshi_series and len(m["teams"]) >= 2:
            ev = k.find_event(args.kalshi_series, m["teams"][0],
                              m["teams"][1])
            line += (f"  -> Kalshi: {ev['event_ticker']}"
                     if ev else "  -> Kalshi: no matching event")
        print(line)


def cmd_live(args):
    feed = EspnFeed()
    model = ChaseModel()
    print(f"model: {model.trained_on}")
    state0 = feed.get_state(args.match)
    match_name = " vs ".join(state0.teams) if state0.teams else args.match
    slug = f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%d}_{slugify(match_name)}"
    logger = MatchLogger(slug)
    print(f"watching {match_name} (id {args.match}); logs -> data/{slug}.*")
    w = Watcher(feed, model=model, interval=args.interval,
                kalshi_event=args.kalshi_event,
                kalshi_series=args.kalshi_series)
    summary = w.run(args.match, match_name, logger,
                    max_polls=args.max_polls)
    print(json.dumps(summary, indent=2))


def cmd_replay(args):
    feed = CricsheetReplayFeed()
    model = ChaseModel()
    print(f"model: {model.trained_on}")
    state0 = feed.get_state(args.match)  # advances to state 0; rewind below
    feed._cache[args.match]["idx"] = 0
    match_name = " vs ".join(state0.teams)
    slug = f"replay_{slugify(match_name)}_{slugify(args.match)}"
    logger = MatchLogger(slug)
    print(f"replaying {match_name} (file {args.match}); "
          f"synthetic_market={args.synthetic_market}; logs -> data/{slug}.*")
    w = Watcher(feed, model=model, interval=args.interval,
                synthetic_market=args.synthetic_market)
    summary = w.run(args.match, match_name, logger,
                    max_polls=args.max_polls)
    print(json.dumps(summary, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="watcher",
        description="Phase 1 Kalshi cricket price watcher (read-only).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check", help="test Kalshi + ESPN connectivity")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("discover", help="list live matches + Kalshi events")
    p.add_argument("--series", default=None,
                   help="ESPN series id (omit to scan all active series)")
    p.add_argument("--kalshi-series", default="KXT20MATCH")
    p.set_defaults(fn=cmd_discover)

    p = sub.add_parser("live", help="watch one live match")
    p.add_argument("--match", required=True,
                   help="ESPN match id '<series_id>:<event_id>'")
    p.add_argument("--kalshi-series", default="KXT20MATCH",
                   help="Kalshi series to auto-match the event from")
    p.add_argument("--kalshi-event", default=None,
                   help="explicit Kalshi event ticker (skips auto-match)")
    p.add_argument("--interval", type=int, default=60,
                   help="poll interval in seconds (default 60)")
    p.add_argument("--max-polls", type=int, default=None)
    p.set_defaults(fn=cmd_live)

    p = sub.add_parser("replay", help="dry run on a past Cricsheet match")
    p.add_argument("--match", required=True,
                   help="Cricsheet match id (e.g. 1426312) or file path")
    p.add_argument("--synthetic-market", action="store_true",
                   help="simulate Kalshi prices around the model prob "
                        "(labelled synthetic; exercises divergence code)")
    p.add_argument("--interval", type=int, default=0,
                   help="seconds between replayed balls (default 0 = fast)")
    p.add_argument("--max-polls", type=int, default=None)
    p.set_defaults(fn=cmd_replay)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
