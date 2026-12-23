"""
College basketball power ratings with uncertainty and plain-English explanations.

INPUT: a CSV (one row per team per game) with columns
    date, team, opp, loc, pts, opp_pts, fga, fta, orb, tov, opp_fga, opp_fta, opp_orb, opp_tov
where loc is H (home), A (away) or N (neutral) from the team's point of view.
Each game appears twice, once from each team's side.

OUTPUT: ratings.csv (rating, uncertainty, rank range, chance of top 25/68),
        quality_ratings.csv (same, but weighting strong opponents more).
"""
import numpy as np
import pandas as pd

# ---- settings you can tune ------------------------------------------------
HALF_LIFE_DAYS = 45      # recent games count more
MARGIN_CAP = 15          # cap per-100-possession margin so blowouts vs weak teams don't distort
RIDGE = 8.0              # shrinks ratings toward the prior (higher = more cautious)
N_DRAWS = 2000           # simulations used for uncertainty
# ---------------------------------------------------------------------------

def possessions(d):
    mine = d.fga - d.orb + d.tov + 0.475 * d.fta
    theirs = d.opp_fga - d.opp_orb + d.opp_tov + 0.475 * d.opp_fta
    return 0.5 * (mine + theirs)

def prepare(df, as_of=None):
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    if as_of is not None:
        d = d[d.date <= pd.Timestamp(as_of)]
    d["poss"] = possessions(d)
    d["eff"] = 100 * d.pts / d.poss          # points scored per 100 possessions
    d["opp_eff"] = 100 * d.opp_pts / d.poss
    mu = d.eff.mean()
    # cap blowouts: pull both sides toward the game average if margin is too big
    m = d.eff - d.opp_eff
    over = (m.abs() - MARGIN_CAP).clip(lower=0) * np.sign(m)
    d["y"] = d.eff - over / 2
    last = d.date.max()
    d["w"] = 0.5 ** ((last - d.date).dt.days / HALF_LIFE_DAYS)
    d["hca"] = d["loc"].map({"H": 1.0, "A": -1.0, "N": 0.0})
    return d, mu

def design(d, teams):
    idx = {t: i for i, t in enumerate(teams)}
    n, k = len(d), len(teams)
    X = np.zeros((n, 2 * k + 1))
    for r, (t, o, h) in enumerate(zip(d.team, d.opp, d.hca)):
        X[r, idx[t]] = 1            # team offense
        X[r, k + idx[o]] = -1       # opponent defense (higher = better defense)
        X[r, 2 * k] = h             # home court
    return X, idx

def fit(d, mu, prior=None, extra_w=None):
    teams = sorted(set(d.team) | set(d.opp))
    X, idx = design(d, teams)
    y = d.y.values - mu
    w = d.w.values if extra_w is None else d.w.values * extra_w
    k = len(teams)
    P = np.full(2 * k + 1, RIDGE)
    P[-1] = 0.01                    # barely penalize home court
    b0 = np.zeros(2 * k + 1)
    if prior is not None:           # optional preseason prior: net rating per team
        for t, v in prior.items():
            if t in idx:
                b0[idx[t]] = v / 2
                b0[k + idx[t]] = v / 2
    W = w[:, None]
    A = X.T @ (X * W) + np.diag(P)
    b = np.linalg.solve(A, X.T @ (w * y) + P * b0)
    resid = y - X @ b
    sigma2 = np.sum(w * resid**2) / max(w.sum() - 1, 1)
    cov = sigma2 * np.linalg.inv(A)
    return teams, idx, b, cov, sigma2

def summarize(teams, b, cov, mu):
    k = len(teams)
    # net rating = offense + defense, per 100 possessions vs average team
    T = np.zeros((k, 2 * k + 1))
    for i in range(k):
        T[i, i] = 1
        T[i, k + i] = 1
    net = T @ b
    net_cov = T @ cov @ T.T
    rng = np.random.default_rng(7)
    draws = rng.multivariate_normal(net, net_cov, size=N_DRAWS, method="cholesky" if False else "svd")
    ranks = (-draws).argsort(axis=1).argsort(axis=1) + 1
    out = pd.DataFrame({
        "team": teams,
        "rating": net,
        "sd": np.sqrt(np.diag(net_cov)),
        "rank": (-net).argsort().argsort() + 1,
        "rank_lo": np.percentile(ranks, 10, axis=0).round().astype(int),
        "rank_hi": np.percentile(ranks, 90, axis=0).round().astype(int),
        "p_top25": (ranks <= 25).mean(axis=0),
        "p_top68": (ranks <= 68).mean(axis=0),
        "off": b[:k], "def": b[k:2 * k],
    })
    return out.sort_values("rank").reset_index(drop=True)

def run(df, as_of=None, prior=None):
    d, mu = prepare(df, as_of)
    teams, idx, b, cov, s2 = fit(d, mu, prior)
    base = summarize(teams, b, cov, mu)
    # Quality view: second pass, games against stronger opponents count more
    r = dict(zip(base.team, base.rating))
    rank = dict(zip(base.team, base["rank"]))
    q = d.opp.map(lambda o: 1.0 if rank[o] <= 100 else 0.25)   # top-100 opponents full weight
    teams2, idx2, b2, cov2, _ = fit(d, mu, prior, extra_w=q.values)
    qual = summarize(teams2, b2, cov2, mu)
    return d, mu, base, qual, (teams, idx, b)

def explain(df, team, start, end, prior=None):
    """Why did `team` move between two dates? Returns a plain-English sentence."""
    _, _, a, _, _ = run(df, as_of=start, prior=prior)
    d, mu, bnow, _, (teams, idx, b) = run(df, as_of=end, prior=prior)
    ra = a.set_index("team"); rb = bnow.set_index("team")
    if team not in ra.index or team not in rb.index:
        return f"{team}: not enough games yet."
    moved = int(ra.loc[team, "rank"] - rb.loc[team, "rank"])
    g = d[(d.team == team) & (d.date > pd.Timestamp(start))].copy()
    if g.empty:
        return f"{team} did not play, so the rating is unchanged."
    k = len(teams)
    exp = []
    for _, row in g.iterrows():
        o_off = b[idx[team]]; o_def = b[k + idx[row.opp]]
        pred = mu + o_off - o_def + b[-1] * row.hca
        exp.append(row.y - pred)
    g["surprise"] = exp
    best = g.loc[g.surprise.idxmax()]; worst = g.loc[g.surprise.idxmin()]
    verb = "rose" if moved > 0 else "fell" if moved < 0 else "held steady"
    s = f"{team} {verb}" + (f" {abs(moved)} spots" if moved else "") + f" (now No. {int(rb.loc[team, 'rank'])})."
    s += f" Best showing: vs {best.opp} ({best.surprise:+.0f} pts per 100 possessions better than expected)."
    if worst.surprise < 0:
        s += f" Weakest: vs {worst.opp} ({worst.surprise:+.0f} vs. expected)."
    return s

def backtest(df, start_after, step_days=7):
    """Predict each week's games from ratings built only on earlier games."""
    d = df.copy(); d["date"] = pd.to_datetime(d["date"])
    dates = sorted(d.date.unique()); cur = pd.Timestamp(start_after); errs = []
    while cur < d.date.max():
        nxt = cur + pd.Timedelta(days=step_days)
        past = d[d.date <= cur]
        if len(past) < 400:
            cur = nxt; continue
        dd, mu, base, _, (teams, idx, b) = run(df, as_of=cur)
        k = len(teams)
        fut = d[(d.date > cur) & (d.date <= nxt) & d.team.isin(idx) & d.opp.isin(idx)]
        for _, r in fut.iterrows():
            pred = (b[idx[r.team]] - b[k + idx[r.opp]]) - (b[idx[r.opp]] - b[k + idx[r.team]]) + 2 * b[-1] * {"H": 1, "A": -1, "N": 0}[r["loc"]]
            poss = possessions(pd.DataFrame([r])).iloc[0]
            actual = (r.pts - r.opp_pts) / poss * 100
            errs.append(actual - pred)
        cur = nxt
    e = np.array(errs)
    return {"games": len(e), "mae_per100": float(np.abs(e).mean()), "bias": float(e.mean())}

if __name__ == "__main__":
    import sys
    df = pd.read_csv(sys.argv[1])
    d, mu, base, qual, _ = run(df)
    base.round(3).to_csv("ratings.csv", index=False)
    qual.round(3).to_csv("quality_ratings.csv", index=False)
    print(base.head(25).round(2).to_string(index=False))
