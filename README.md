# Kalshi Cricket Price Watcher (read-only)

A research tool that watches live T20 cricket matches and compares **live
Kalshi prices** against a **win-probability model**, logging every
divergence. It exists to answer one empirical question with real market
data instead of backtests alone.

**The question it answers:** at the moments the model says the chasing
team is at ≤10–15% win probability with 60+ balls left, what does Kalshi
actually charge? If Kalshi charges ~7¢ when the true win rate is ~10%,
there is no edge. If it charges ~7¢ when the true win rate is ~20%,
there is.

> **Disclaimer:** This is a read-only research and data-collection tool.
> It places no orders, holds no positions, and is not financial advice.
> Prediction-market trading involves risk; nothing here recommends
> trading. See "Known limits" before drawing any conclusions from its
> logs.

## What this is NOT

- **No trading.** No orders, no positions, no money. It only reads public
  market data and logs it.
- **No API keys.** Kalshi market data and the ESPN feed are both public
  and keyless. No accounts, no credentials of any kind (an optional,
  untested CricketData.org feed exists behind the same interface and
  would need your own free key).
- **No LLM calls.** The model does the math locally (numpy only).

## Quick start

```bash
cd kalshi-watcher
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # numpy, requests (pinned)

# 1. connectivity check — Kalshi + ESPN, no match needed
python -m watcher check

# 2. discover live matches and their Kalshi markets
python -m watcher discover --series 8661 --kalshi-series KXT20MATCH

# 3. watch one live match (ESPN id "<series>:<event>")
python -m watcher live --match 8661:1546701 --kalshi-series KXT20MATCH

# 4. dry run — replay a past IPL match through the whole pipeline
python -m watcher replay --match 1473441 --synthetic-market

# tests (offline; WATCHER_LIVE=1 adds live endpoint tests)
python -m unittest discover -s tests
```

Python 3.10+ (developed on 3.12.3).

## How it works

```
ESPN site API (live score) ──┐
                             ▼
Kalshi public API (prices) ──► Watcher ──► model prob vs market price
   (no key)                   (poll 60s)    → JSONL + CSV logs
                                               → flags log
                                               → per-match summary
```

Each poll (default 60s) records: timestamp, innings state (balls left,
runs needed, wickets), the model's win probability for the chasing team,
the Kalshi Yes bid/ask/last/mid for that team, and the divergence
(model − market). Flagged moments — model ≤15¢ (and ≤10¢) with 60+ balls
left, or a ≥5pp model-vs-market gap — go to a separate flags log.

### The model — retrained, current-era only

`model/retrain_2023_2024.json` is a logistic regression trained on
Cricsheet IPL **2023–2024** live states (141 matches, 16,536 ball-states),
validated on 2025–2026. It is the only model this watcher uses.

An earlier pre-2023 model was deliberately not shipped: it underprices
chasing teams by ~3x at entry levels (trained before the 2023 Impact
Player rule made chases easier) and is unusable for live decisions.

Validation (2025–2026, first touch, 60+ balls left):

| Entry level | Mean predicted | Actual win rate |
|---|---|---|
| ≤5¢ | 3.48% | 4.0% (n=25) |
| ≤10¢ | 7.66% | 10.0% (n=30) |
| ≤15¢ | 11.6% | 16.3% (n=43) |

Features: balls remaining, wickets remaining, runs required, required
run rate, runs scored, current run rate, runs required per wicket — all
standardised. **The model has no team-strength feature:** it prices the
chase purely on match state. That is fine for IPL (balanced teams) but
see "Known limits" for mismatched fixtures.

Re-train (rolls the window forward):

```bash
python train_model.py --train-years 2023 2024 2025 2026
```

### The live feed — ESPN site API (free, keyless)

Primary feed is ESPN's public site API (no key, no account):

- Series discovery: `site.web.api.espn.com/apis/personalized/v2/scoreboard/header?sport=cricket`
- Scoreboard: `site.api.espn.com/apis/site/v2/sports/cricket/{series_id}/scoreboard`
- Match summary: `.../cricket/{series_id}/summary?event={event_id}` — structured
  innings data (runs, wickets, exact legal-ball count, target, over limit)

The feed updates roughly **per over**, sometimes per ball — fine for
studying multi-over swings, not for single-ball trading.

Known feed facts:
- ESPNcricinfo's own API (`hs-consumer-api.espncricinfo.com`) is
  bot-blocked (403) — **not usable**. The ESPN site API is the working
  route.
- There is no global cricket scoreboard (404); a series id is required.
  Use `discover` or the header endpoint to find it.
- The feed is unofficial and undocumented; ESPN can change or block it.
  The watcher keeps polling through errors and logs them.

### Other feeds (behind the same interface)

- **CricketData.org** (ex-CricAPI): free tier 100 hits/day with a free
  key (`CRICKETDATA_API_KEY` env var). Implemented in `watcher/feeds.py`
  as `CricketDataFeed` but **untested** — verify before relying on it.
  100 hits/day is too low for 1-minute polling of a full match
  (~180 polls).

### Kalshi markets

Public Trade API, no key: `https://external-api.kalshi.com/trade-api/v2`.
Cricket moneyline series:

| Series | What |
|---|---|
| `KXIPLGAME` | IPL match winner |
| `KXT20MATCH` | Men's T20 (domestic T20s, e.g. Syed Mushtaq Ali) |
| `KXCRICKETT20IMATCH` | T20 internationals |
| `KXPSLGAME` | Pakistan Super League |
| `KXWPLGAME` | Women's IPL |

Event ticker: `{SERIES}-YYMMMDDHHMM{TEAMCODES}` (time in EST), e.g.
`KXIPLGAME-26MAY291000RRGT`. Each event has two markets, one per team:
`{EVENT_TICKER}-{TEAMCODE}`, titled "{Team} wins". The watcher reads
`yes_bid_dollars`, `yes_ask_dollars`, `last_price_dollars`, `volume_fp`.

Notes from live testing:
- Pre-match markets can have very wide spreads (e.g. bid 0.06 / ask
  0.93); in-play spreads on liquid matches were tight (1–2¢).
- Kalshi's `updated_time` is **not** a reliable freshness signal (live
  markets showed a days-old timestamp). The watcher does not use it.
- The watcher auto-matches ESPN matches to Kalshi events by team name
  (with an IPL/domestic alias map). Use `--kalshi-event <ticker>` to
  override.

## Logs

In `data/`, one set per match (`<slug>` = date + teams). Sample logs from
a live smoke test and a replay are included in this repo.

| File | Contents |
|---|---|
| `<slug>.jsonl` | Every poll, full fidelity (one JSON object per line) |
| `<slug>.csv` | Same polls, flat — opens in any spreadsheet |
| `<slug>.flags.jsonl` | Flagged moments only (entry zone / big divergence) |
| `<slug>.summary.json` | Per-match summary (counts, mean/max divergence at flagged moments, first-touch moments, interpretation) |

Key fields per poll: `model_prob`, `kalshi_yes_bid/ask/last/mid/spread`,
`divergence_mid` (model − market mid), `flag_15`, `flag_10`,
`flag_divergence`, `first_touch_15`, `first_touch_10`, `reduced`,
`dls_suspected`.

## Running on a VPS

The watcher is a plain Python process; run it per match (it must run for
~3 hours per match, unattended).

```bash
# on the VPS, one match at a time (run in tmux so it survives disconnects):
cd ~/kalshi-watcher
python -m watcher live --match 8661:1546701 --kalshi-series KXT20MATCH
```

Or as a systemd service (see `kalshi-watcher.service` +
`match.env.example`): copy both files, set the match in `match.env`,
then `systemctl --user start kalshi-watcher`. One service run = one
match; edit `match.env` for the next match. Logs still go to `data/`;
use `journalctl --user -u kalshi-watcher -f` to follow stdout.

## Known limits (read before drawing conclusions)

1. **No team strength.** The model prices only the match state. In the
   IPL (balanced teams) that is fine; in mismatched domestic fixtures it
   is not. Live smoke test (Delhi v Bihar, Syed Mushtaq Ali): Bihar
   needed 74 off 49 with 5 wickets left — model 0.51, Kalshi 0.22
   (+29pp divergence). The market is almost certainly pricing Bihar's
   weak batting; the model cannot see that. **A big divergence on a
   mismatched fixture is model error, not a market edge.** Clean
   inference needs IPL matches (or a team-strength feature).
2. **Non-IPL leagues are approximate.** The model was trained on IPL
   only. Applying it to Big Bash, SA20, internationals, or domestic
   T20s is unvalidated.
3. **Second innings only.** The model prices chases; first-innings
   underdog setups are not covered.
4. **Rain / DLS.** The model assumes a full 20-over chase. If the over
   limit is reduced, the watcher logs the state but **skips the model**
   (`reduced: true`). If the target ≠ 1st innings + 1, it flags
   `dls_suspected`.
5. **Feed latency.** ESPN updates roughly per over. A 1-minute poll will
   sometimes re-read the same state; it will also miss some within-over
   swings.
6. **Thin markets.** Low-price contracts can have wide spreads and
   little volume; the mid-price is an approximation of what you could
   actually get. `kalshi_spread` and `kalshi_volume` are logged for this
   reason.
7. **Model staleness.** The era keeps shifting (chases keep getting
   easier). Re-train on the most recent seasons and re-validate — see
   `train_model.py`.
8. **One match proves nothing.** The edge question needs dozens of
   flagged moments across many matches. Aggregate the
   `data/*.summary.json` files before concluding anything.

## Files

```
kalshi-watcher/
├── README.md                  this file
├── LICENSE                    MIT
├── requirements.txt           numpy, requests (pinned)
├── train_model.py             retrain the model, save the artifact
├── kalshi-watcher.service     systemd unit example (not installed)
├── match.env.example          env file for the systemd unit
├── watcher/
│   ├── __init__.py  __main__.py
│   ├── watcher.py             poll loop, logging, flags, summary, CLI
│   ├── model.py               retrained chase model (loads the artifact)
│   ├── kalshi.py              Kalshi public API client (read-only)
│   ├── feeds.py               MatchFeed interface: ESPN, replay, CricketData
│   └── matching.py            team-name matching (ESPN <-> Kalshi)
├── model/
│   └── retrain_2023_2024.json fitted model artifact + validation
├── tests/
│   └── test_watcher.py        unit + live-endpoint tests
└── data/                      sample logs (jsonl/csv/flags/summary)
```

## License

MIT — see [LICENSE](LICENSE).
