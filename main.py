#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [...]} with at most 10 eligible game ids (visits < 25000), likeliest
first, expected to reach 100,000 total visits within 30 days.

Invocation (as the grader runs it): `python3 main.py` with no arguments.
The snapshot is read from /input/<id>.in and the answer is written to
/output/<id>.out. For local testing, optional arguments override the paths:
`python3 main.py <input> [<output>]`. Standard library only, deterministic
(no randomness anywhere), runs in well under a second per snapshot.

Approach (fitted on the 12 public practice snapshots, p01-p12):
  1. Spike cleaning. A single day's spike that fades within days is the
     classic false positive: a game jumping to >3x the previous day (prev
     day >= 20) is a spike; the spike day and the decaying tail after it
     (days above 2x the pre-spike base level) are replaced by that base.
     In the practice data no breakout ever had a day-over-day jump above
     2.43x, while 241 games jumped >3x and none of them broke out.
  2. Two scores per eligible game:
     a. Projected 30-day total. Recent level r0 = mean of the last 3
        cleaned days; daily growth factor from a log-linear fit on the
        last 7 cleaned days (new launches: fit over their nonzero days
        only), shrunk toward 1 and decaying toward 1 over the 30 days.
        The projection is visits + sum of the projected daily rates.
     b. Logistic P(breakout) from hand-built features: log(r0 / required
        daily rate), capped 30-day growth, platform drift, favorites
        share, session length, new-launch flag, spike flag, and a
        flat-game-in-a-viral-week term. Weights were fit by logistic
        regression on the 12 practice snapshots (2325 eligible games,
        68 breakouts) and are embedded below as constants.
  3. Ranking fuses the two: within a snapshot, z-score log P and
     log projected total and average them (equal weight). Games are
     included while their projected total clears a drift-banded
     threshold (viral weeks get a lower bar because more games break
     out there; quiet weeks a higher one), capped by band.
  4. New launches (released <= 5 days ago) are ranked separately by
     favorites-share x session length -- the only signal that beat
     chance for them in the practice data -- and appended last, a few
     per week at most.
  5. Empty list rule. The platform drift is measured from the
     established games (visits >= 25000): sum of their last-3 daily
     visits over sum of their first-3. On the practice data the
     no-breakout weeks drifted at 0.85-0.88 while every breakout week
     drifted at 0.98 or above, so drift < 0.93 means "nothing breaks
     out" and the answer is []. That gate is what makes the
     no-breakout weeks pass: a spike-cleaned flat game can still
     project above 100k on a dead week, and only the drift tells it
     apart from a quiet week.

Names, creators, ids and dates carry no signal and are never used.
"""

import glob
import json
import math
import os
import sys

# ---------------------------------------------------------------- parameters
# Logistic weights, feature means and sds, fit on the 12 public practice
# snapshots (p01-p12). Features, in order:
#   const, log(r0/req), growth30c, log(drift), fav*10, sess/10, is_new,
#   spiked, new*log(r0/req), new*growth30c, growth*log(drift), log(days),
#   flat_viral
W = [-4.737249664335047, 1.1699843285072855, 0.754565740089474,
     0.31690424103482284, 0.36546541983870046, 0.20880160596011396,
     0.02364399132839812, -0.2950761778136708, 0.14500107023225137,
     -0.12130993771128823, 0.19493860308424082, -0.17663382164995678,
     0.1908289558558734]
MEAN = [0.0, -3.4787611697217953, 0.2201253146935168, 0.07385245996629591,
        0.5246721000601697, 1.3898709677419354, 0.16516129032258065,
        0.10365591397849462, -0.3731514184167707, 0.06567654659198847,
        0.1241636594710831, 3.5727746340272715, 0.027069625274729087]
SD = [1.0, 1.5405627157668194, 1.929906848898721, 0.195658267397795,
      0.2984697492663668, 0.7748135707201971, 0.37132605416474734,
      0.3048136569705786, 0.9400400941494279, 0.9095803575426097,
      0.4445002938762401, 1.581743115502804, 0.08531287631352442]

# Projector: growth shrink / decay, growth-factor clips, new-launch handling.
SHRINK = 0.85
DECAY = 0.96
GLO = 0.90
GHI = 1.30
NEW_GCAP = 1.20
NEW_SHRINK = 0.3
NEW_DECAY = 0.95
JUMP = 3.0          # day-over-day jump that marks a spike
GROWTH_CAP = 4.0    # cap on (gfac - 1) * 30 in the logistic features
W_LOGIT = 0.5       # weight of log P vs log projected total in the fuse

# Drift bands: (projected-total threshold as a multiple of 100k, pick cap).
# v: viral (drift >= 1.20), m: mid (1.00-1.20), q: quiet (0.93-1.00).
# Drift below 0.93 answers [] (see module docstring, rule 5).
TAU = {"v": (0.7, 10), "m": (1.15, 8), "q": (1.0, 6)}
NEW_MAX = {"v": 3, "m": 2, "q": 1}   # new launches appended per band
DRIFT_EMPTY = 0.93
TARGET = 100000


# ------------------------------------------------------------------- helpers
def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _slope(xs, ys):
    """Least-squares slope of ys against xs (both non-empty, same length)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def clean_series(d, jump=JUMP):
    """Remove single-day spike clusters, iterating until stable.

    A day jumping >jump x the previous day (previous day >= 20) starts a
    spike; that day and the decaying tail after it (days above 2x the
    pre-spike base level) are replaced by that base (one pass, see
    _clean_one_pass). The scan then restarts on the cleaned series and
    repeats -- up to 10 passes -- until a pass finds no new spike, so
    later spike clusters are removed too: a surviving second spike
    would inflate that game's recent level and fitted growth and could
    manufacture a false positive. Returns the cleaned series and
    whether any spike was found.
    """
    cleaned = list(d)
    spiked_any = False
    for _ in range(10):
        nxt, found = _clean_one_pass(cleaned, jump)
        if not found:
            break
        spiked_any = True
        if nxt == cleaned:
            break
        cleaned = nxt
    return cleaned, spiked_any


def _clean_one_pass(d, jump=JUMP):
    """One spike-cleaning pass over d (see clean_series for the rules)."""
    d = list(d)
    n = len(d)
    s = None
    for i in range(1, n):
        if d[i - 1] >= 20 and d[i] > jump * d[i - 1]:
            s = i
            break
    if s is None:
        return d, False
    pre = [x for x in d[max(0, s - 7):s] if x > 0]
    if pre:
        base = _median(pre)
    else:
        post = [x for x in d[s + 4:] if x > 0]
        base = _median(post) if post else _median([x for x in d if x > 0])
    if base <= 0:
        return d, True
    out = list(d)
    for i in range(s, n):
        if out[i] > 2.0 * base:
            out[i] = base
    return out, True


def _last7(d):
    return d[-7:]


def project(g):
    """Predicted total visits 30 days after the snapshot."""
    d = list(g["daily_visits"])
    visits = g["visits"]
    days = g.get("days_since_release", 99)
    nz = [x for x in d if x > 0]
    if days <= 5 or len(nz) <= 5:
        # New launch: only the nonzero days carry information.
        nzc, _spiked = clean_series(nz)
        recent = nzc[-3:]
        r0 = sum(recent) / len(recent) if recent else 0.0
        xs = list(range(len(nzc)))
        ys = [math.log(max(x, 1)) for x in nzc]
        s = _slope(xs, ys)
        g_raw = min(max(math.exp(s), 0.95), NEW_GCAP)
        g_eff = 1.0 + (g_raw - 1.0) * NEW_SHRINK
        decay = NEW_DECAY
    else:
        dc, _spiked = clean_series(d)
        r0 = sum(dc[-3:]) / 3.0
        w = _last7(dc)
        pts = [(i, math.log(max(w[i], 1))) for i in range(len(w)) if w[i] > 0]
        if len(pts) >= 3:
            s = _slope([p[0] for p in pts], [p[1] for p in pts])
        elif len(pts) == 2:
            s = (pts[1][1] - pts[0][1]) / max(pts[1][0] - pts[0][0], 1)
        else:
            s = 0.0
        g_raw = min(max(math.exp(s), GLO), GHI)
        g_eff = 1.0 + (g_raw - 1.0) * SHRINK
        decay = DECAY
    total = float(visits)
    rate = r0
    gg = g_eff
    for _ in range(30):
        rate *= gg
        total += rate
        gg = 1.0 + (gg - 1.0) * decay
    return total


def logit_features(g, dr):
    """The 13 features the logistic model scores (see W/MEAN/SD)."""
    d = list(g["daily_visits"])
    visits = g["visits"]
    days = g.get("days_since_release", 99)
    nz = [x for x in d if x > 0]
    is_new = 1.0 if (days <= 7 or len(nz) <= 7) else 0.0
    if days <= 5 or len(nz) <= 5:
        nzc, spiked = clean_series(nz)
        recent = nzc[-3:]
        r0 = sum(recent) / len(recent) if recent else 0.0
        xs = list(range(len(nzc)))
        ys = [math.log(max(x, 1)) for x in nzc]
        s = _slope(xs, ys)
        gfac = min(max(math.exp(s), 0.95), 1.20)
    else:
        dc, spiked = clean_series(d)
        r0 = sum(dc[-3:]) / 3.0
        w = _last7(dc)
        pts = [(i, math.log(max(w[i], 1))) for i in range(len(w)) if w[i] > 0]
        if len(pts) >= 3:
            s = _slope([p[0] for p in pts], [p[1] for p in pts])
        elif len(pts) == 2:
            s = (pts[1][1] - pts[0][1]) / max(pts[1][0] - pts[0][0], 1)
        else:
            s = 0.0
        gfac = min(max(math.exp(s), 0.90), 1.30)
    req = (TARGET - visits) / 30.0
    fav = g["favorites"] / visits if visits else 0.0
    sess = g["avg_session_min"]
    lr = math.log(max(r0, 1.0) / max(req, 1.0))
    gr = min((gfac - 1.0) * 30.0, GROWTH_CAP)
    ld = math.log(max(dr, 0.01))
    flat_viral = max(0.0, dr - 1.15) * max(0.0, 1.05 - gfac) * 10.0
    return [1.0, lr, gr, ld, fav * 10.0, sess / 10.0, is_new,
            1.0 if spiked else 0.0, is_new * lr, is_new * gr,
            gr * ld, math.log(max(days, 1)), flat_viral]


def breakout_prob(g, dr):
    f = logit_features(g, dr)
    z = sum(wi * ((fi - mi) / si)
            for wi, fi, mi, si in zip(W, f, MEAN, SD))
    z = max(min(z, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-z))


def platform_drift(games):
    """Established games' (visits >= 25000) last-3 vs first-3 daily visits."""
    big = [g for g in games if g["visits"] >= 25000]
    if not big:
        return 1.0
    first = sum(sum(g["daily_visits"][:3]) for g in big)
    last = sum(sum(g["daily_visits"][-3:]) for g in big)
    return (last / first) if first > 0 else 1.0


def _band(dr):
    if dr >= 1.20:
        return "v"
    if dr >= 1.00:
        return "m"
    if dr >= DRIFT_EMPTY:
        return "q"
    return "n"


def _zscores(vals):
    m = sum(vals) / len(vals)
    sd = (sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5 or 1.0
    return [(x - m) / sd for x in vals]


def rank_snapshot(snap):
    games = snap["games"]
    dr = platform_drift(games)
    band = _band(dr)
    if band == "n":
        return []
    steady = []   # (log P, log projected total, projected total, id)
    new = []      # (favorites-share * session, id)
    for g in games:
        if g["visits"] >= 25000:
            continue
        if g.get("days_since_release", 99) <= 5:
            fav = g["favorites"] / g["visits"] if g["visits"] else 0.0
            new.append((fav * g["avg_session_min"], g["id"]))
        else:
            p = breakout_prob(g, dr)
            pred = project(g)
            steady.append((math.log(max(p, 1e-6)), math.log(max(pred, 1.0)),
                           pred, g["id"]))
    if steady:
        z1 = _zscores([s[0] for s in steady])
        z2 = _zscores([s[1] for s in steady])
        ranked = sorted(
            ((W_LOGIT * a + (1.0 - W_LOGIT) * b, pred, gid)
             for a, b, (_lp, _lpr, pred, gid) in zip(z1, z2, steady)),
            key=lambda t: (-t[0], t[2]))
    else:
        ranked = []
    tau, capn = TAU[band]
    picks = [gid for _f, pred, gid in ranked
             if pred >= tau * TARGET][:capn]
    # Near-miss fill (mid band only, gated): when the model's own
    # expected breakout count -- the sum of the top-10 logistic
    # probabilities -- is high, the week plausibly holds more
    # breakouts than the tau picks alone, so fill up to the band cap
    # with the next fusion-ranked games projecting >= 0.45 * TARGET.
    # The gate matters: the score normalises by the pick count, so
    # filling a mid week with few real breakouts dilutes it; only
    # high-expectation weeks make the trade favourable.
    if band == "m" and len(picks) < capn:
        exp_top10 = sum(sorted((math.exp(s[0]) for s in steady),
                               reverse=True)[:10])
        if exp_top10 >= 1.65:
            chosen = set(picks)
            for _f, pred, gid in ranked:
                if len(picks) >= capn:
                    break
                if gid not in chosen and pred >= 0.45 * TARGET:
                    picks.append(gid)
                    chosen.add(gid)
    if len(picks) < 10:
        for q, gid in sorted(new, key=lambda t: (-t[0], t[1]))[:NEW_MAX[band]]:
            if len(picks) >= 10:
                break
            if q > 0:
                picks.append(gid)
    return picks


# ------------------------------------------------------------------ file I/O
def find_input():
    if len(sys.argv) > 1:
        return sys.argv[1]
    cands = sorted(glob.glob("/input/*.in"))
    if cands:
        return cands[0]
    cands = sorted(glob.glob("*.in"))
    if cands:
        return cands[0]
    return None


def find_output(inpath):
    if len(sys.argv) > 2:
        return sys.argv[2]
    stem = os.path.basename(inpath)
    if stem.endswith(".in"):
        stem = stem[:-3]
    for d in ("/output", os.path.dirname(os.path.abspath(inpath))):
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
    with open(inpath, "r", encoding="utf-8") as f:
        snap = json.load(f)
    picks = rank_snapshot(snap)
    outpath = find_output(inpath)
    with open(outpath, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
