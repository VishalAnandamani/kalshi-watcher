"""Live match-state feeds, behind one small interface.

The watcher only needs, per poll: which innings is in progress, the
chasing team's runs/wickets/balls, the target, and the match status.
Any feed that can produce a MatchState can be swapped in.

Feeds shipped:
  EspnFeed        — ESPN's public site API (no key). Primary feed.
                    Scoreboard per series + per-match summary. Updates
                    roughly per over (sometimes per ball); verified live
                    2026-11-18 on Syed Mushtaq Ali Trophy matches.
                    NOTE: ESPNcricinfo's own hs-consumer-api is Akamai
                    bot-blocked (403) — not usable. The ESPN site API is
                    the working route.
  CricsheetReplayFeed — replays a past Cricsheet IPL match ball by ball
                    (dry-run / pipeline test, no network).
  CricketDataFeed — CricketData.org (ex-CricAPI), free tier 100 hits/day
                    with a free API key (CRICKETDATA_API_KEY). UNTESTED
                    during this build (no key) — implemented from the
                    documented API shape; verify before relying on it.
                    100 hits/day is too low for 1-minute polling of a
                    full match (180 polls); the $5.99/mo plan (2,000
                    hits/day) would be needed for real use.

Paid fallback if the free feeds prove unreliable: Roanuz / CricketAPI.com
(~$200/mo, WebSocket push, ~300ms latency). Not needed for Phase 1 — the
strategy trades multi-over swings, so a ~1-minute feed is fine.
"""
import json
import os
import re

import requests

UA = {"User-Agent": "Mozilla/5.0 (kalshi-watcher-phase1)"}
TIMEOUT = 20


class MatchState:
    """Normalised live state for one match at one poll instant."""

    def __init__(self):
        self.phase = "unknown"  # pre_match|innings1|innings_break|innings2|complete|no_result
        self.teams = []         # [team1, team2] display names
        self.batting_team = None
        self.chasing_team = None  # team batting 2nd (None until innings 2)
        self.innings1_total = None
        self.target = None
        self.runs_scored = None
        self.wickets_lost = None
        self.balls_bowled = None
        self.balls_limit = 120
        self.winner = None
        self.status_text = ""
        self.reduced = False    # overs reduced (rain) — model not valid
        self.dls_suspected = False  # target != 1st innings + 1
        self.raw = None

    # -- derived chase quantities (2nd innings only) --
    @property
    def balls_remaining(self):
        if self.balls_bowled is None:
            return None
        return self.balls_limit - self.balls_bowled

    @property
    def runs_required(self):
        if self.target is None or self.runs_scored is None:
            return None
        return self.target - self.runs_scored

    @property
    def wickets_remaining(self):
        if self.wickets_lost is None:
            return None
        return 10 - self.wickets_lost

    @property
    def is_live_chase(self):
        return (self.phase == "innings2" and self.balls_remaining is not None
                and self.balls_remaining > 0 and self.runs_required is not None
                and self.runs_required > 0 and self.wickets_remaining > 0)

    def model_state(self):
        """Dict for ChaseModel.predict(); None if not a live chase."""
        if not self.is_live_chase or self.reduced:
            return None
        return {"balls_remaining": self.balls_remaining,
                "wickets_remaining": self.wickets_remaining,
                "runs_required": self.runs_required,
                "runs_scored": self.runs_scored,
                "balls_bowled": self.balls_bowled}

    def as_dict(self):
        return {"phase": self.phase, "teams": self.teams,
                "batting_team": self.batting_team,
                "chasing_team": self.chasing_team,
                "innings1_total": self.innings1_total, "target": self.target,
                "runs_scored": self.runs_scored,
                "wickets_lost": self.wickets_lost,
                "balls_bowled": self.balls_bowled,
                "balls_limit": self.balls_limit,
                "balls_remaining": self.balls_remaining,
                "runs_required": self.runs_required,
                "wickets_remaining": self.wickets_remaining,
                "winner": self.winner, "status_text": self.status_text,
                "reduced": self.reduced, "dls_suspected": self.dls_suspected}


class MatchFeed:
    """Interface every feed implements."""

    def list_live_matches(self):
        """[{match_id, name, teams, status_text}] currently live."""
        raise NotImplementedError

    def get_state(self, match_id):
        """MatchState for one match (match_id from list_live_matches)."""
        raise NotImplementedError


# ---------------------------------------------------------------- ESPN

ESPN_HEADER = ("https://site.web.api.espn.com/apis/personalized/v2/"
               "scoreboard/header?sport=cricket")
ESPN_SCOREBOARD = ("https://site.api.espn.com/apis/site/v2/sports/cricket/"
                   "{series_id}/scoreboard")
ESPN_SUMMARY = ("https://site.api.espn.com/apis/site/v2/sports/cricket/"
                "{series_id}/summary?event={event_id}")

_SCORE_RE = re.compile(
    r"(\d+)(?:/(\d+))?(?:\s*\((\d+)(?:\.(\d))?/(\d+)\s*ov"
    r"(?:,\s*target\s+(\d+))?\))?")


def parse_score_string(score):
    """Parse '152/5 (16.4/20 ov, target 226)' -> dict or None."""
    if not score:
        return None
    m = _SCORE_RE.match(score.strip())
    if not m:
        return None
    runs, wkts, overs, balls, limit, target = m.groups()
    balls_bowled = None
    if overs is not None:
        balls_bowled = int(overs) * 6 + (int(balls) if balls else 0)
    return {"runs": int(runs), "wickets": int(wkts) if wkts else 0,
            "balls_bowled": balls_bowled,
            "balls_limit": (int(limit) * 6) if limit else 120,
            "target": int(target) if target else None}


def _team_name(team):
    """Team display name, robust to ESPN's inconsistent fields.

    The scoreboard endpoint populates shortDisplayName; the summary
    endpoint often does not (it has displayName/abbreviation instead).
    """
    t = team or {}
    return (t.get("shortDisplayName") or t.get("displayName")
            or t.get("abbreviation") or t.get("name") or "?")


def _overs_float_to_balls(overs):
    """ESPN overs float: 16.4 means 16 overs + 4 balls, NOT 16.4 overs."""
    whole = int(overs)
    frac = round((overs - whole) * 10)
    return whole * 6 + frac


class EspnFeed(MatchFeed):
    """ESPN public site API. match_id = '<series_id>:<event_id>'."""

    def __init__(self, session=None):
        self.session = session or requests.Session()
        self.session.headers.update(UA)

    def _get(self, url):
        r = self.session.get(url, timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

    @staticmethod
    def discover_series():
        """Active cricket series: [{series_id, name}] from the header API."""
        r = requests.get(ESPN_HEADER, headers=UA, timeout=TIMEOUT)
        r.raise_for_status()
        out = []
        for sport in r.json().get("sports", []):
            for lg in sport.get("leagues", []):
                out.append({"series_id": str(lg.get("id")),
                            "name": lg.get("name")})
        return out

    def list_live_matches(self, series_id=None):
        """Live matches. series_id required (ESPN has no global cricket
        scoreboard); use discover_series() to find it. With series_id=None,
        scans all currently active series (slower, more requests)."""
        series_ids = [series_id] if series_id else \
            [s["series_id"] for s in self.discover_series()]
        live = []
        for sid in series_ids:
            try:
                d = self._get(ESPN_SCOREBOARD.format(series_id=sid))
            except requests.RequestException:
                continue
            for e in d.get("events", []):
                if e.get("status", {}).get("type", {}).get("state") != "in":
                    continue
                comp = (e.get("competitions") or [{}])[0]
                teams = [_team_name(c.get("team"))
                         for c in comp.get("competitors", [])]
                live.append({"match_id": f"{sid}:{e.get('id')}",
                             "name": e.get("name"), "teams": teams,
                             "status_text": e.get("status", {}).get("type", {})
                             .get("detail", "")})
        return live

    def get_state(self, match_id):
        series_id, event_id = match_id.split(":", 1)
        d = self._get(ESPN_SUMMARY.format(series_id=series_id,
                                          event_id=event_id))
        st = MatchState()
        st.raw = {"event_id": event_id, "series_id": series_id}
        comp = (d.get("header", {}).get("competitions") or [{}])[0]
        status = comp.get("status", {})
        stype = status.get("type", {})
        state = stype.get("state", "")
        st.status_text = stype.get("detail", "") or status.get("summary", "")
        competitors = comp.get("competitors", [])
        st.teams = [_team_name(c.get("team")) for c in competitors]

        # winner (completed matches)
        for c in competitors:
            if c.get("winner"):
                st.winner = _team_name(c.get("team"))

        # linescores carry the structured innings data. Each competitor
        # carries a linescore for BOTH periods — the non-batting team's
        # entry is empty (runs 0) — so per period we keep the best
        # candidate (current/batting innings wins, then most runs),
        # not the last one seen.
        def _ls_score(entry):
            s = (entry.get("runs") or 0)
            if entry.get("is_current"):
                s += 1000
            if entry.get("is_batting"):
                s += 500
            return s

        innings = {}  # period -> {runs, wickets, balls, target, is_batting}
        for c in competitors:
            tname = _team_name(c.get("team"))
            for ls in c.get("linescores", []) or []:
                period = ls.get("period")
                if period not in (1, 2):
                    continue
                stats = {}
                for cat in ((ls.get("statistics") or {}).get("categories") or []):
                    for s in cat.get("stats", []) or []:
                        stats[s.get("name")] = s.get("value")
                balls = None
                if stats.get("balls") not in (None, ""):
                    try:
                        balls = int(stats["balls"])
                    except ValueError:
                        balls = None
                if balls is None and ls.get("overs") is not None:
                    balls = _overs_float_to_balls(float(ls["overs"]))
                ball_limit = 120
                if stats.get("ballLimit") not in (None, ""):
                    try:
                        ball_limit = int(stats["ballLimit"])
                    except ValueError:
                        pass
                cand = {
                    "team": tname, "runs": ls.get("runs"),
                    "wickets": ls.get("wickets"), "balls": balls,
                    "target": ls.get("target") or None,
                    "is_batting": bool(ls.get("isBatting")),
                    "is_current": bool(ls.get("isCurrent")),
                    "ball_limit": ball_limit,
                }
                cur = innings.get(period)
                if cur is None or _ls_score(cand) > _ls_score(cur):
                    innings[period] = cand

        first = innings.get(1, {})
        second = innings.get(2, {})
        if first.get("runs") is not None:
            st.innings1_total = first["runs"]
        if state == "post":
            st.phase = "complete"
        elif state == "pre":
            st.phase = "pre_match"
        elif state == "in":
            if second and (second.get("is_current") or second.get("is_batting")
                           or second.get("balls")):
                st.phase = "innings2"
                st.chasing_team = second.get("team")
                st.batting_team = second.get("team")
                st.runs_scored = second.get("runs")
                st.wickets_lost = second.get("wickets")
                st.balls_bowled = second.get("balls")
                st.balls_limit = second.get("ball_limit", 120)
                st.target = second.get("target") or (
                    st.innings1_total + 1 if st.innings1_total is not None
                    else None)
            elif status.get("period") == 2 or second.get("target"):
                # 2nd innings about to start (break)
                st.phase = "innings_break"
                st.target = (st.innings1_total + 1
                             if st.innings1_total is not None else None)
            else:
                st.phase = "innings1"
                for c in competitors:
                    for ls in c.get("linescores", []) or []:
                        if ls.get("isBatting"):
                            st.batting_team = _team_name(c.get("team"))
        if st.balls_limit and st.balls_limit < 120:
            st.reduced = True
        if (st.target is not None and st.innings1_total is not None
                and st.target != st.innings1_total + 1):
            st.dls_suspected = True
        return st


# ---------------------------------------------------------------- replay

class CricsheetReplayFeed(MatchFeed):
    """Replays one past Cricsheet IPL match ball by ball (dry-run).

    Each get_state() call advances one delivery. match_id is the path to
    a Cricsheet JSON file (or a match id resolvable under the backtest
    data dir). No network access.
    """

    DATA_DIR = os.path.expanduser(
        "~/workspace/call-learning-notes/backtest/data/ipl_json")

    def __init__(self):
        self._cache = {}  # match_id -> (match_dict, index)

    def list_live_matches(self):
        return []

    def _load(self, match_id):
        if match_id in self._cache:
            return self._cache[match_id]
        path = match_id if os.path.exists(match_id) else \
            os.path.join(self.DATA_DIR, f"{match_id}.json")
        with open(path) as f:
            raw = json.load(f)
        sys_path = os.path.expanduser(
            "~/workspace/call-learning-notes/backtest")
        import sys
        if sys_path not in sys.path:
            sys.path.insert(0, sys_path)
        from backtest import parse_match
        m = parse_match(path)
        if m is None:
            raise ValueError(f"match not parseable (super over / DLS / "
                             f"no result): {match_id}")
        chase_team = raw["innings"][1]["team"]
        first_team = raw["innings"][0]["team"]
        entry = {"match": m, "idx": 0, "chase_team": chase_team,
                 "first_team": first_team}
        self._cache[match_id] = entry
        return entry

    def get_state(self, match_id):
        entry = self._load(match_id)
        m = entry["match"]
        states = m["states"]
        idx = min(entry["idx"], len(states) - 1)
        entry["idx"] += 1
        s = states[idx]
        st = MatchState()
        st.teams = [entry["first_team"], entry["chase_team"]]
        st.chasing_team = entry["chase_team"]
        st.target = m["target"]
        st.innings1_total = m["target"] - 1
        st.runs_scored = s["runs_scored"]
        st.wickets_lost = 10 - s["wickets_remaining"]
        st.balls_bowled = s["balls_bowled"]
        st.balls_limit = 120
        st.batting_team = entry["chase_team"]
        st.status_text = (f"replay ball {s['balls_bowled']} "
                          f"(state {idx + 1}/{len(states)})")
        if s["terminal"]:
            st.phase = "complete"
            st.winner = entry["chase_team"] if m["chase_won"] \
                else entry["first_team"]
        else:
            st.phase = "innings2"
        return st


# ---------------------------------------------------------------- CricketData.org (optional, keyed)

class CricketDataFeed(MatchFeed):
    """CricketData.org (api.cricapi.com). UNTESTED — no key during build.

    Free tier: 100 hits/day (too low for 1-min polling of a full match);
    $5.99/mo Pro: 2,000 hits/day. Key via CRICKETDATA_API_KEY env var.
    Implemented from the documented API shape (v1/currentMatches,
    v1/match_info); verify against a real key before relying on it.
    """

    BASE = "https://api.cricapi.com/v1"

    def __init__(self, api_key=None):
        self.api_key = api_key or os.environ.get("CRICKETDATA_API_KEY")
        if not self.api_key:
            raise ValueError("CricketDataFeed needs CRICKETDATA_API_KEY")
        self.session = requests.Session()
        self.session.headers.update(UA)

    def _get(self, path, **params):
        params["apikey"] = self.api_key
        r = self.session.get(f"{self.BASE}{path}", params=params,
                             timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

    def list_live_matches(self):
        d = self._get("/currentMatches", offset=0)
        out = []
        for m in d.get("data", []) or []:
            out.append({"match_id": m.get("id"), "name": m.get("name"),
                        "teams": m.get("teams", []),
                        "status_text": m.get("status", "")})
        return out

    def get_state(self, match_id):
        d = self._get("/match_info", id=match_id)
        m = d.get("data", {}) or {}
        st = MatchState()
        st.teams = m.get("teams", [])
        st.status_text = m.get("status", "")
        scores = m.get("score", []) or []
        if m.get("matchEnded"):
            st.phase = "complete"
            st.winner = m.get("matchWinner")
        if len(scores) >= 2:
            second = scores[1]
            first = scores[0]
            st.phase = "innings2" if not m.get("matchEnded") else "complete"
            st.innings1_total = first.get("r")
            st.target = (first.get("r") or 0) + 1
            st.runs_scored = second.get("r")
            st.wickets_lost = second.get("w")
            o = second.get("o") or 0
            st.balls_bowled = _overs_float_to_balls(float(o))
            st.chasing_team = (second.get("inning") or "").replace(
                " innings 2", "").strip() or None
        elif len(scores) == 1:
            st.phase = "innings1"
            st.innings1_total = None
        else:
            st.phase = "pre_match"
        return st
