"""Team-name matching between the ESPN feed and Kalshi markets.

ESPN uses short codes ('MUM', 'KER', 'VIDAR') and Kalshi uses full names
('Mumbai', 'Keralam', 'Vidarbha'), so exact string equality never works.
Matching is: normalise (lowercase, alnum only), then accept if either
name contains the other (min 3 chars), or an explicit alias matches.

IPL aliases are listed because the watcher is built for IPL first; other
leagues rely on containment, which works for most domestic teams
('mum' in 'mumbai', 'vidar' in 'vidarbha', 'ker' in 'keralam').
Ambiguous matches are the caller's problem: the watcher logs a warning
and prefers an explicit --kalshi-event ticker when given.
"""
import re

ALIASES = {
    # IPL
    "mi": "mumbaiindians", "csk": "chennaisuperkings",
    "rcb": "royalchallengersbengaluru",
    "kkr": "kolkataknightriders", "dc": "delhicapitals",
    "pbks": "punjabkings", "rr": "rajasthanroyals",
    "srh": "sunrisershyderabad", "lsg": "lucknowsupergiants",
    "gt": "gujarattitans",
    # common domestic / international shorthands
    "ban": "bangladesh", "ind": "india", "aus": "australia",
    "eng": "england", "nz": "newzealand", "sa": "southafrica",
    "wi": "westindies", "pak": "pakistan", "sl": "srilanka",
    "afg": "afghanistan", "zim": "zimbabwe", "ire": "ireland",
    "ned": "netherlands", "sco": "scotland",
    "hyd": "hyderabad", "ap": "andhra", "ker": "kerala",
    "keralam": "kerala", "kerala": "kerala",
    "tn": "tamilnadu", "kar": "karnataka", "up": "uttarpradesh",
    "mp": "madhyapradesh", "hp": "himachalpradesh",
    "jhk": "jharkhand", "beng": "bengal", "chd": "chandigarh",
    "maha": "maharashtra", "rlys": "railways", "svcs": "services",
    "pnjb": "punjab", "delhi": "delhi", "guj": "gujarat",
    "raj": "rajasthan", "saurashtra": "saurashtra", "goa": "goa",
    "vidar": "vidarbha", "broda": "baroda",
    "assam": "assam", "mizoram": "mizoram", "nagaland": "nagaland",
    "sikkim": "sikkim", "arunachalpradesh": "arunachalpradesh",
    "meghalaya": "meghalaya", "manipur": "manipur", "tripura": "tripura",
    "pondicherry": "pondicherry", "bihar": "bihar", "odisha": "odisha",
    "chhattisgarh": "chhattisgarh", "jammukashmir": "jammukashmir",
    "uttarakhand": "uttarakhand",
}


def normalize(name):
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def _expand(name):
    n = normalize(name)
    return ALIASES.get(n, n)


def names_match(a, b):
    """True if team name `a` plausibly refers to the team in string `b`.

    `b` may be a full event title ('Goa vs Mumbai') or a team name.
    """
    na, nb = _expand(a), normalize(b)
    if not na or not nb:
        return False
    if na == nb:
        return True
    if len(na) >= 3 and na in nb:
        return True
    if len(nb) >= 3 and nb in na:
        return True
    return False


def best_team_match(short_name, candidates):
    """Pick the best-matching full name from `candidates` for `short_name`.

    Returns the candidate or None. Exact/alias match wins; otherwise the
    longest containment match wins; ties/ambiguity return None.
    """
    n = _expand(short_name)
    scored = []
    for c in candidates:
        nc = normalize(c)
        if n == nc:
            return c
        if len(n) >= 3 and (n in nc or nc in n):
            scored.append((min(len(n), len(nc)), c))
    if not scored:
        return None
    scored.sort(reverse=True)
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return None  # ambiguous
    return scored[0][1]
