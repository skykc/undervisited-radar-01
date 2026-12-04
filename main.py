"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out.  Offline, deterministic, stdlib only.

Method (fitted on the kit's 12 practice snapshots, leave-one-case-out
score 7.89/12 at bar 0.4, 10/12 passing):
  * per game, robust (Theil-Sen) log-growth of daily visits + a fitted
    recent level, so one-day spikes (which fade within days) do not
    inflate the signal; staying power (favorites share, session
    length) and headroom to 100k visits enter as features;
  * a logistic model turns the features into P(breakout);
  * the week's median per-game growth detects weeks where nothing
    breaks out (practice: -0.11 vs >= -0.02) -> empty list;
  * the list length (0..10) maximises the expected NDCG-like score
    under a Poisson-binomial model of the breakout count, so quiet
    weeks list few picks and viral weeks list ten.
"""
import json
import math
import os
import sys

# Logistic weights fitted on all 12 practice snapshots (lam=0.3).
W = [-5.559712, 0.539889, -0.257418, 0.301997, 0.400582, 0.908345,
     -0.187473, 0.343342, 0.381768, 0.108828, -0.078721, -0.126299,
     1.00768, 0.289235, 0.103128, 0.668113, -0.433211, 0.175939,
     0.167942, 0.00729]
MU = [4.639488, 0.088237, 0.007332, 4.647748, 1.314949, 11.446993,
      0.524672, 1.389871, 3.651685, 0.852258, 0.280319, -0.227275,
      0.079768, 0.128285, 0.28986, 0.063789, 0.127312, 0.741039, 0.066152]
SD = [1.489257, 0.605918, 0.078385, 1.4911, 2.659756, 0.071476,
      0.29847, 0.774814, 1.480906, 0.287697, 0.61578, 0.23333,
      0.578984, 0.27875, 0.319109, 0.08445, 0.333322, 1.974745, 0.205984]
EMPTY_WEEK_GROWTH = -0.05
LAM_SCALE = 0.75
WTS = [1.0 / math.log2(i + 2) for i in range(30)]


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def theil_sen(xs, ys):
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return median(slopes) if slopes else 0.0


def game_features(g):
    dv = g["daily_visits"]
    nz_idx = [i for i, v in enumerate(dv) if v > 0]
    nz = len(nz_idx)
    ts = theil_sen(nz_idx, [math.log(dv[i]) for i in nz_idx]) if nz >= 3 else 0.0
    if nz >= 3:
        b = median([math.log(dv[i]) - ts * i for i in nz_idx])
        lvl = math.exp(b + ts * 13)
        smooth = (sum((math.log(dv[i]) - (b + ts * i)) ** 2 for i in nz_idx) / nz) ** 0.5
    elif nz >= 1:
        lvl = float(dv[nz_idx[-1]])
        smooth = 0.0
    else:
        lvl = 0.0
        smooth = 0.0
    lvl7 = median([dv[i] for i in nz_idx[-7:]]) if nz else 0.0
    first = median([dv[i] for i in nz_idx[:7]]) if nz else 0.0
    growth = math.log((lvl + 1) / (first + 1)) if nz >= 3 else 0.0
    spike = math.log((max(dv[-3:]) + 1) / (lvl7 + 1)) if lvl7 > 0 else 0.0
    last_ratio = math.log((dv[-1] + 1) / (lvl7 + 1)) if lvl7 > 0 else 0.0
    fav = g["favorites"] / max(1, g["visits"])
    need = max(0, 100000 - g["visits"])
    launch = 1.0 if nz <= 4 else 0.0
    loglvl = math.log1p(lvl)
    return [
        1.0,
        loglvl,
        growth,
        ts,
        math.log1p(lvl7),
        loglvl * max(0.0, growth),
        math.log1p(need),
        fav * 10,
        g["avg_session_min"] / 10.0,
        math.log1p(g["days_since_release"]),
        nz / 14.0,
        spike,
        -smooth,
        last_ratio,
        fav * 10 * max(0.0, growth),
        math.log1p(lvl * 150.0 / max(1.0, need)),
        math.log1p(lvl * 25.0 / max(1.0, need)),
        launch,
        launch * loglvl,
        launch * fav * 10,
    ]


def predict(x):
    z = W[0]
    for i in range(1, 20):
        z += W[i] * (x[i] - MU[i - 1]) / SD[i - 1]
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def best_k(probs):
    """List length maximising expected score under a Poisson-binomial
    model of the breakout count (probabilities shrunk by LAM_SCALE)."""
    ps = [min(0.95, p * LAM_SCALE) for p in probs]
    dp = [1.0] + [0.0] * 25
    for p in ps:
        for b in range(25, 0, -1):
            dp[b] = dp[b] * (1 - p) + dp[b - 1] * p
        dp[0] *= (1 - p)
    best, best_e = 0, dp[0]
    for k in range(1, min(10, len(ps)) + 1):
        num = sum(WTS[i] * ps[i] for i in range(k))
        den = sum(pb * sum(WTS[: min(max(k, b), 10)]) for b, pb in enumerate(dp))
        e = num / den if den else 0.0
        if e > best_e:
            best, best_e = k, e
    return best


def rank(snap):
    games = snap["games"]
    gr = []
    for g in games:
        dv = g["daily_visits"]
        gr.append(math.log((median(dv[-7:]) + 1) / (median(dv[:7]) + 1)))
    week_growth = median(gr)
    if week_growth < EMPTY_WEEK_GROWTH:
        return []
    scored = []
    for g in games:
        if g["visits"] < 25000:
            scored.append((predict(game_features(g)), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = best_k([p for p, _ in scored])
    return [gid for _, gid in scored[:k]]


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        ins = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        in_path = os.path.join(in_dir, ins[0])
        if not os.path.isdir(out_dir):
            os.makedirs(out_dir)
            os.chmod(out_dir, 0o755)
        out_path = os.path.join(out_dir, ins[0][:-3] + ".out")
    with open(in_path, encoding="utf-8") as fh:
        snap = json.load(fh)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": rank(snap)}, fh)
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
