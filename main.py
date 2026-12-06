#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Usage:
    python3 main.py
        Read a snapshot from /input/<id>.in and write the answer to
        /output/<id>.out.
    python3 main.py <input_path> <output_path>
        Optional arguments override the input and output paths, which
        is handy for local testing.

Method summary:
    * Iterative spike cleaning of each game's daily-visits series.
    * Two scores per game: a 30-day projection of total visits and a
      logistic breakout probability.
    * The two scores are z-score fused with equal weight, then cut
      with thresholds that depend on the platform-drift band.
    * Very new games are ranked separately by favorites share times
      average session length and appended after the steady picks.
    * When platform drift is below 0.93 the ranked list is empty.

Only the Python standard library is used and the program is fully
deterministic.
"""

import glob
import json
import math
import os
import sys

W = [-4.737249664335047, 1.1699843285072855, 0.754565740089474, 0.31690424103482284, 0.36546541983870046, 0.20880160596011396, 0.02364399132839812, -0.2950761778136708, 0.14500107023225137, -0.12130993771128823, 0.19493860308424082, -0.17663382164995678, 0.1908289558558734]
MEAN = [0.0, -3.4787611697217953, 0.2201253146935168, 0.07385245996629591, 0.5246721000601697, 1.3898709677419354, 0.16516129032258065, 0.10365591397849462, -0.3731514184167707, 0.06567654659198847, 0.1241636594710831, 3.5727746340272715, 0.027069625274729087]
SD = [1.0, 1.5405627157668194, 1.929906848898721, 0.195658267397795, 0.2984697492663668, 0.7748135707201971, 0.37132605416474734, 0.3048136569705786, 0.9400400941494279, 0.9095803575426097, 0.4445002938762401, 1.581743115502804, 0.08531287631352442]
SHRINK = 0.85
DECAY = 0.96
GLO = 0.90
GHI = 1.30
NEW_GCAP = 1.20
NEW_SHRINK = 0.3
NEW_DECAY = 0.95
JUMP = 3.0
GROWTH_CAP = 4.0
W_LOGIT = 0.5
TAU = {"v": (0.7, 10), "m": (1.15, 8), "q": (1.0, 6)}
NEW_MAX = {"v": 3, "m": 2, "q": 1}
DRIFT_EMPTY = 0.93
TARGET = 100000


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def _median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def _slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    den = 0.0
    for x, y in zip(xs, ys):
        num += (x - mx) * (y - my)
        den += (x - mx) * (x - mx)
    if den == 0:
        return 0.0
    return num / den


def _clean_one_pass(d, jump=JUMP):
    s = -1
    for i in range(1, len(d)):
        if d[i - 1] >= 20 and d[i] > jump * d[i - 1]:
            s = i
            break
    if s < 0:
        return (list(d), False)
    pos_before = [x for x in d[max(0, s - 7):s] if x > 0]
    if pos_before:
        base = _median(pos_before)
    else:
        pos_after = [x for x in d[s + 4:] if x > 0]
        if pos_after:
            base = _median(pos_after)
        else:
            pos_all = [x for x in d if x > 0]
            base = _median(pos_all) if pos_all else 0.0
    if base <= 0:
        return (list(d), True)
    out = list(d)
    for i in range(s, len(out)):
        if out[i] > 2 * base:
            out[i] = base
    return (out, True)


def clean_series(d, jump=JUMP):
    cleaned = list(d)
    spiked_any = False
    for _ in range(10):
        out, found = _clean_one_pass(cleaned, jump=jump)
        if found:
            spiked_any = True
        if not found:
            break
        if out == cleaned:
            cleaned = out
            break
        cleaned = out
    return (cleaned, spiked_any)


def _fit_recent(g):
    """Recent level and log-slope of a game's cleaned daily series.

    Returns (r0, s, spiked): the mean of the last three cleaned days,
    the log-linear growth slope over the recent window, and whether
    spike cleaning fired. Very new games are fit over their whole
    nonzero history; older games over the last seven days, using only
    the positive days.
    """
    days = g.get("days_since_release", 99)
    daily = g.get("daily_visits", []) or []
    nz = [x for x in daily if x != 0]
    if days <= 5 or len(nz) <= 5:
        nzc, spiked = clean_series(nz)
        recent = nzc[-3:]
        r0 = sum(recent) / len(recent) if recent else 0.0
        s = _slope(list(range(len(nzc))),
                   [math.log(max(x, 1)) for x in nzc])
        return r0, s, spiked
    dc, spiked = clean_series(daily)
    tail = dc[-3:]
    r0 = sum(tail) / len(tail) if tail else 0.0
    w = dc[-7:]
    pts = [(i, math.log(max(w[i], 1)))
           for i in range(len(w)) if w[i] > 0]
    if len(pts) >= 3:
        s = _slope([p[0] for p in pts], [p[1] for p in pts])
    elif len(pts) == 2:
        s = (pts[1][1] - pts[0][1]) / max(pts[1][0] - pts[0][0], 1)
    else:
        s = 0.0
    return r0, s, spiked


def project(g):
    days = g.get("days_since_release", 99)
    daily = g.get("daily_visits", []) or []
    nz = [x for x in daily if x != 0]
    visits = g.get("visits", 0)
    r0, s, _spiked = _fit_recent(g)
    if days <= 5 or len(nz) <= 5:
        g_raw = _clip(math.exp(s), 0.95, NEW_GCAP)
        g_eff = 1 + (g_raw - 1) * NEW_SHRINK
        decay = NEW_DECAY
    else:
        g_raw = _clip(math.exp(s), GLO, GHI)
        g_eff = 1 + (g_raw - 1) * SHRINK
        decay = DECAY
    total = float(visits)
    rate = r0
    gg = g_eff
    for _ in range(30):
        rate *= gg
        total += rate
        gg = 1 + (gg - 1) * decay
    return total


def logit_features(g, dr):
    days = g.get("days_since_release", 99)
    daily = g.get("daily_visits", []) or []
    nz = [x for x in daily if x != 0]
    visits = g.get("visits", 0)
    is_new = 1.0 if (days <= 7 or len(nz) <= 7) else 0.0
    r0, s, spiked = _fit_recent(g)
    if days <= 5 or len(nz) <= 5:
        gfac = _clip(math.exp(s), 0.95, NEW_GCAP)
    else:
        gfac = _clip(math.exp(s), GLO, GHI)
    req = (TARGET - visits) / 30.0
    fav = g.get("favorites", 0) / visits if visits else 0.0
    sess = g.get("avg_session_min", 0.0)
    lr = math.log(max(r0, 1.0) / max(req, 1.0))
    gr = min((gfac - 1.0) * 30.0, GROWTH_CAP)
    ld = math.log(max(dr, 0.01))
    flat_viral = max(0.0, dr - 1.15) * max(0.0, 1.05 - gfac) * 10.0
    return [1.0, lr, gr, ld, fav * 10.0, sess / 10.0, is_new,
            1.0 if spiked else 0.0, is_new * lr, is_new * gr,
            gr * ld, math.log(max(days, 1)), flat_viral]


def breakout_prob(g, dr):
    f = logit_features(g, dr)
    z = 0.0
    for i in range(len(W)):
        z += W[i] * (f[i] - MEAN[i]) / SD[i]
    z = _clip(z, -30, 30)
    return 1.0 / (1.0 + math.exp(-z))


def platform_drift(games):
    big = [g for g in games if g.get("visits", 0) >= 25000]
    if not big:
        return 1.0
    first = 0.0
    last = 0.0
    for g in big:
        daily = g.get("daily_visits", []) or []
        first += sum(daily[:3])
        last += sum(daily[-3:])
    if first > 0:
        return last / first
    return 1.0


def _band(dr):
    if dr >= 1.20:
        return "v"
    if dr >= 1.00:
        return "m"
    if dr >= DRIFT_EMPTY:
        return "q"
    return "n"


def _zscores(vals):
    n = len(vals)
    if n == 0:
        return []
    mean = sum(vals) / n
    var = sum((x - mean) * (x - mean) for x in vals) / n
    sd = math.sqrt(var)
    if sd == 0:
        sd = 1.0
    return [(x - mean) / sd for x in vals]


def rank_snapshot(snap):
    games = snap.get("games", []) or []
    dr = platform_drift(games)
    band = _band(dr)
    if band == "n":
        return []
    new = []
    steady = []
    for g in games:
        visits = g.get("visits", 0)
        if visits >= 25000:
            continue
        days = g.get("days_since_release", 99)
        gid = g.get("id")
        if days <= 5:
            fav = g.get("favorites", 0) / visits if visits else 0.0
            sess = g.get("avg_session_min", 0.0)
            new.append((fav * sess, gid))
        else:
            p = breakout_prob(g, dr)
            pred = project(g)
            steady.append((math.log(max(p, 1e-6)),
                           math.log(max(pred, 1.0)), pred, gid))
    ranked = []
    if steady:
        z1 = _zscores([row[0] for row in steady])
        z2 = _zscores([row[1] for row in steady])
        fused_rows = []
        for idx, row in enumerate(steady):
            fused = W_LOGIT * z1[idx] + (1 - W_LOGIT) * z2[idx]
            fused_rows.append((fused, row[2], row[3]))
        fused_rows.sort(key=lambda t: (-t[0], t[2]))
        ranked = fused_rows
    tau, capn = TAU[band]
    picks = [gid for (fused, pred, gid) in ranked
             if pred >= tau * TARGET][:capn]
    if band == "m" and len(picks) < capn:
        probs = sorted((math.exp(row[0]) for row in steady),
                       reverse=True)
        exp_top10 = sum(probs[:10])
        if exp_top10 >= 1.65:
            chosen = set(picks)
            for (fused, pred, gid) in ranked:
                if len(picks) >= capn:
                    break
                if gid in chosen:
                    continue
                if pred >= 0.45 * TARGET:
                    picks.append(gid)
                    chosen.add(gid)
    if len(picks) < 10:
        ordered_new = sorted(new, key=lambda t: (-t[0], t[1]))
        for (q, gid) in ordered_new[:NEW_MAX[band]]:
            if len(picks) >= 10:
                break
            if q > 0:
                picks.append(gid)
    return picks


def find_input():
    if len(sys.argv) > 1:
        return sys.argv[1]
    hits = sorted(glob.glob("/input/*.in"))
    if hits:
        return hits[0]
    hits = sorted(glob.glob("*.in"))
    if hits:
        return hits[0]
    return None


def find_output(inpath):
    if len(sys.argv) > 2:
        return sys.argv[2]
    base = os.path.basename(inpath)
    stem = base[:-3] if base.endswith(".in") else base
    in_dir = os.path.dirname(os.path.abspath(inpath))
    for d in ("/output", in_dir):
        try:
            os.makedirs(d, exist_ok=True)
            return os.path.join(d, stem + ".out")
        except OSError:
            continue
    return stem + ".out"


def main():
    inpath = find_input()
    if inpath is None:
        sys.stderr.write("no snapshot found\n")
        return 1
    with open(inpath, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    picks = rank_snapshot(snap)
    outpath = find_output(inpath)
    with open(outpath, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
