"""Kalshi public market-data client — READ-ONLY, no API key, no trading.

Uses only the public (unauthenticated) endpoints of the Kalshi Trade API:
market data is free to read without an account or key. No order, portfolio,
or account endpoints are touched anywhere in this package.

Relevant cricket series (verified live 2026-11-18):
    KXIPLGAME            Indian Premier League Cricket Game (moneyline)
    KXT20MATCH           Men's T20 Cricket Match (domestic T20s, e.g. Syed
                         Mushtaq Ali Trophy)
    KXCRICKETT20IMATCH   Cricket T20I Match (internationals)
    KXPSLGAME            Pakistan Super League Cricket Game
    KXWPLGAME            Women's Indian Premier League Cricket Game
    KXTESTMATCH / KXODIMATCH / KXCRICKETODIMATCH / KXCRICKETTESTMATCH ...

Event ticker format: {SERIES}-YYMMMDDHHMM{TEAMCODES}, e.g.
    KXIPLGAME-26MAY291000RRGT   (May 29, 10:00 EST, RR vs GT)
Market ticker: {EVENT_TICKER}-{TEAMCODE}, one market per team, titled
"{Team} wins", with yes_sub_title = team name.

Base URL: https://external-api.kalshi.com/trade-api/v2
"""
import requests

BASE_URL = "https://external-api.kalshi.com/trade-api/v2"
TIMEOUT = 20

# Cricket moneyline series, in the order the watcher prefers them.
CRICKET_SERIES = [
    ("KXIPLGAME", "Indian Premier League Cricket Game"),
    ("KXT20MATCH", "Men's T20 Cricket Match"),
    ("KXCRICKETT20IMATCH", "Cricket T20I Match"),
    ("KXPSLGAME", "Pakistan Super League Cricket Game"),
    ("KXWPLGAME", "Women's Indian Premier League Cricket Game"),
]


def _f(x):
    """Parse a Kalshi dollar-string ('0.1200') to float; None if blank."""
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


class Quote:
    """One team's Yes market quote (prices in dollars, 0.01-0.99)."""

    def __init__(self, market):
        self.ticker = market.get("ticker")
        self.event_ticker = market.get("event_ticker")
        self.title = market.get("title")
        self.team = market.get("yes_sub_title")
        self.yes_bid = _f(market.get("yes_bid_dollars"))
        self.yes_ask = _f(market.get("yes_ask_dollars"))
        self.last_price = _f(market.get("last_price_dollars"))
        self.no_bid = _f(market.get("no_bid_dollars"))
        self.no_ask = _f(market.get("no_ask_dollars"))
        self.volume = _f(market.get("volume_fp"))
        self.open_interest = _f(market.get("open_interest_fp"))
        self.status = market.get("status")
        self.updated_time = market.get("updated_time")

    @property
    def mid(self):
        """Mid-market Yes price; falls back to last price, then None."""
        if self.yes_bid is not None and self.yes_ask is not None \
                and self.yes_bid > 0 and self.yes_ask > 0:
            return (self.yes_bid + self.yes_ask) / 2.0
        return self.last_price

    @property
    def spread(self):
        if self.yes_bid is not None and self.yes_ask is not None \
                and self.yes_bid > 0 and self.yes_ask > 0:
            return self.yes_ask - self.yes_bid
        return None

    def as_dict(self):
        return {"ticker": self.ticker, "team": self.team,
                "yes_bid": self.yes_bid, "yes_ask": self.yes_ask,
                "last_price": self.last_price, "mid": self.mid,
                "spread": self.spread, "no_bid": self.no_bid,
                "no_ask": self.no_ask, "volume": self.volume,
                "open_interest": self.open_interest, "status": self.status,
                "updated_time": self.updated_time}


class KalshiClient:
    """Thin wrapper over Kalshi's public market-data endpoints."""

    def __init__(self, base_url=BASE_URL, session=None):
        self.base_url = base_url.rstrip("/")
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": "kalshi-watcher-phase1/1.0"})

    def _get(self, path, params=None):
        r = self.session.get(f"{self.base_url}{path}", params=params,
                             timeout=TIMEOUT)
        r.raise_for_status()
        return r.json()

    def list_events(self, series_ticker, limit=200):
        """Events for one series (most recent first)."""
        return self._get("/events", {"series_ticker": series_ticker,
                                     "limit": limit}).get("events", [])

    def find_event(self, series_ticker, team_a, team_b, date_code=None):
        """Find an event matching two team names (and optional YYMMMDD).

        Matches on the event title ('Team A vs Team B'), which is more
        reliable than the ticker's team codes. Returns the event dict or None.
        """
        from .matching import names_match
        for ev in self.list_events(series_ticker):
            title = ev.get("title", "")
            if date_code and date_code not in ev.get("event_ticker", ""):
                continue
            if names_match(team_a, title) and names_match(team_b, title):
                return ev
        return None

    def get_markets(self, event_ticker):
        """All markets for an event (normally 2: one per team)."""
        return [Quote(m) for m in
                self._get("/markets", {"event_ticker": event_ticker,
                                       "limit": 10}).get("markets", [])]

    def get_market(self, ticker):
        """Single market by ticker."""
        return Quote(self._get(f"/markets/{ticker}").get("market", {}))

    def quotes_by_team(self, event_ticker):
        """{team name -> Quote} for an event."""
        return {q.team: q for q in self.get_markets(event_ticker) if q.team}
