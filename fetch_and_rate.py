"""Download this season's men's college basketball box scores, rate every team,
and write docs/ratings.json for the website."""
import json, datetime as dt
import numpy as np
import pandas as pd
from cbb_ratings import run

# Possible column names in the ESPN data (first match wins).
CANDS = {
    "game_id": ["game_id"], "date": ["game_date", "game_date_time"], "team_id": ["team_id"],
    "team": ["team_display_name", "team_location"], "home_away": ["team_home_away"],
    "pts": ["team_score"], "fga": ["field_goals_attempted"], "fta": ["free_throws_attempted"],
    "orb": ["offensive_rebounds"], "drb": ["defensive_rebounds"],
    "tov": ["total_turnovers", "turnovers"], "tpa": ["three_point_field_goals_attempted"],
}

def pick(df, key):
    for c in CANDS[key]:
        if c in df.columns:
            return c
    raise SystemExit(f"Could not find a column for '{key}'. Looked for {CANDS[key]}.\n"
                     f"Columns available: {list(df.columns)}")

def load_raw(offset=0):
    from sportsdataverse.mbb import load_mbb_team_boxscore
    t = dt.date.today()
    season = (t.year + 1 if t.month >= 10 else t.year) + offset   # 2026-27 season = 2027
    raw = load_mbb_team_boxscore(seasons=[season], return_as_pandas=True)
    return raw.to_pandas() if hasattr(raw, "to_pandas") else raw

def standardize(raw):
    cols = {k: pick(raw, k) for k in CANDS}
    d = raw[list(cols.values())].rename(columns={v: k for k, v in cols.items()}).copy()
    # Plain Python/numpy types only: the downloaded data can arrive in a special
    # "arrow" format that some pandas operations (like sum) reject.
    for c in ["pts", "fga", "fta", "orb", "drb", "tov", "tpa"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype("float64")
    for c in ["game_id", "team_id", "team", "home_away"]:
        d[c] = d[c].astype(str)
    d["date"] = pd.to_datetime(d["date"].astype(str), errors="coerce", utc=True).dt.tz_localize(None)
    d = d.dropna().drop_duplicates(["game_id", "team_id"])
    o = d[["game_id", "team_id", "team", "pts", "fga", "fta", "orb", "drb", "tov", "tpa"]]
    o = o.rename(columns={c: "opp_" + c for c in o.columns if c != "game_id"})
    m = d.merge(o, on="game_id")
    m = m[m.team_id != m.opp_team_id].rename(columns={"opp_team": "opp"})
    # keep real Division I teams only: non-D1 opponents show up in very few games
    n = m.groupby("team").size()
    ok = set(n[n >= 3].index)
    m = m[m.team.isin(ok) & m.opp.isin(ok)]
    m["loc"] = m.home_away.str.lower().map({"home": "H", "away": "A"}).fillna("N")
    return m.reset_index(drop=True)

def pct(s):
    return s.rank(pct=True)

def style_table(m, base):
    m = m.copy()
    m["poss"] = m.fga - m.orb + m.tov + 0.475 * m.fta
    g = m.groupby("team")
    s = pd.DataFrame({
        "tempo": g.poss.mean(),
        "three_rate": g.tpa.sum() / g.fga.sum(),
        "orb_pct": g.orb.sum() / (g.orb.sum() + g.opp_drb.sum()),
        "tov_pct": g.tov.sum() / g.poss.sum(),
        "ft_rate": g.fta.sum() / g.fga.sum(),
    })
    b = base.set_index("team")
    s["off_pct"] = pct(b.loc[s.index, "off"])        # high = better offense
    s["def_pct"] = pct(b.loc[s.index, "def"])        # high = better defense
    for c in ["tempo", "three_rate", "orb_pct", "tov_pct", "ft_rate"]:
        s[c + "_p"] = pct(s[c])
    return s

def describe(r):
    style, good, bad = [], [], []
    if r.tempo_p >= .75: style.append("plays fast")
    elif r.tempo_p <= .25: style.append("plays slow")
    if r.three_rate_p >= .75: style.append("launches a lot of threes")
    elif r.three_rate_p <= .25: style.append("lives inside the arc")
    if r.off_pct >= .85: good.append("elite offense")
    elif r.off_pct <= .35: bad.append("offense struggles")
    if r.def_pct >= .85: good.append("elite defense")
    elif r.def_pct <= .35: bad.append("defense leaks points")
    if r.orb_pct_p >= .75: good.append("crashes the offensive glass")
    elif r.orb_pct_p <= .2: bad.append("gives up second chances")
    if r.tov_pct_p <= .25: good.append("takes care of the ball")
    elif r.tov_pct_p >= .75: bad.append("turnover-prone")
    if r.ft_rate_p >= .8: good.append("gets to the free-throw line")
    parts = []
    if style: parts.append("Style: " + ", ".join(style) + ".")
    if good: parts.append("Strengths: " + ", ".join(good) + ".")
    if bad: parts.append("Watch: " + ", ".join(bad) + ".")
    return " ".join(parts) or "Fairly balanced, no extreme tendencies."

def build(m, prior=None):
    _, _, base, qual, _ = run(m, prior=prior)
    st = style_table(m, base)
    q = qual.set_index("team")
    games = m.groupby("team").size()
    out = []
    for _, r in base.iterrows():
        t = r.team
        out.append({
            "team": t, "rank": int(r["rank"]), "rating": round(r.rating, 1), "sd": round(r.sd, 1),
            "lo": int(r.rank_lo), "hi": int(r.rank_hi),
            "p25": round(float(r.p_top25), 2), "p68": round(float(r.p_top68), 2),
            "qrank": int(q.loc[t, "rank"]), "qrating": round(float(q.loc[t, "rating"]), 1),
            "qlo": int(q.loc[t, "rank_lo"]), "qhi": int(q.loc[t, "rank_hi"]),
            "games": int(games.get(t, 0)), "summary": describe(st.loc[t]),
        })
    return {"updated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "teams": out}

if __name__ == "__main__":
    # Starting point for each team: half of last season's final rating.
    prior = None
    try:
        last = standardize(load_raw(-1))
        _, _, b0, _, _ = run(last)
        prior = {t: 0.5 * r for t, r in zip(b0.team, b0.rating)}
        print(f"Loaded last-season starting points for {len(prior)} teams")
    except (Exception, SystemExit) as e:
        print("Could not load last season, continuing without it:", e)
    data = build(standardize(load_raw()), prior)
    with open("docs/ratings.json", "w") as f:
        json.dump(data, f)
    print(f"Wrote {len(data['teams'])} teams")
