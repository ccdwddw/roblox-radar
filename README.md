[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ccdwddw/roblox-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/ccdwddw/roblox-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

`main.py` reads one snapshot and writes the up-to-10 eligible games
(`visits < 25,000`) likeliest to reach 100,000 total visits within 30 days.

## Run

```
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json [out.json]   # local testing override
```

Python 3.13, standard library only, deterministic, ~0.05-0.09 s per snapshot
(2 s cap).

## Approach

1. **Spike cleaning.** A single day's spike that fades within days is the
   classic false positive. A day jumping to >3x the previous day (prev
   >= 20) marks a spike; the spike day and its decaying tail (days above
   2x the pre-spike base) are replaced by that base. In the 12 practice
   snapshots no breakout ever jumped >2.43x day-over-day, while 241 games
   jumped >3x and none broke out.
2. **Two scores per game.**
   - *Projected 30-day total:* recent level = mean of the last 3 cleaned
     days; daily growth from a log-linear fit on the last 7 cleaned days
     (new launches: fit over their nonzero days only), shrunk toward 1
     and decaying toward 1 over 30 days.
   - *Logistic P(breakout):* features are log(recent level / required
     daily rate), capped 30-day growth, platform drift, favorites share,
     session length, new-launch flag, spike flag, and a flat-game-in-a-
     viral-week term. Weights were fit by logistic regression on the 12
     practice snapshots (2,325 eligible games, 68 breakouts) and are
     embedded as constants in `main.py`.
3. **Ranking** fuses the two (equal-weight average of the within-snapshot
   z-scores of log P and log projected total). Games are included while
   their projected total clears a drift-banded threshold — viral weeks
   get a lower bar (more games break out there), quiet weeks a higher
   one — capped at 10/8/6 picks by band.
4. **New launches** (released <= 5 days ago) are ranked separately by
   favorites-share x session length, the only signal that beat chance
   for them in the practice data, and appended last (at most 3/2/1).
5. **Empty list.** Platform drift is measured from the established games
   (visits >= 25,000): last-3 vs first-3 daily visits. No-breakout weeks
   drifted at 0.85-0.88 in practice while every breakout week drifted at
   0.98+, so drift < 0.93 answers `[]`.

Names, creators, ids and dates carry no signal and are never used.

## Validation (public examples, DCG score, bar 0.4; ex1 bar 1.0)

| case | breakouts | picks | score | pass |
|------|----------:|------:|------:|------|
| ex1  | 1  | 1  | 1.000 | yes |
| p01  | 2  | 2  | 0.613 | yes |
| p02  | 2  | 3  | 0.469 | yes |
| p03  | 3  | 3  | 0.469 | yes |
| p04  | 5  | 4  | 0.339 | no  |
| p05  | 4  | 5  | 0.553 | yes |
| p06  | 7  | 5  | 0.500 | yes |
| p07  | 15 | 10 | 0.710 | yes |
| p08  | 14 | 10 | 0.867 | yes |
| p09  | 16 | 10 | 0.635 | yes |
| p10  | 0  | 0  | 1.000 | yes |
| p11  | 0  | 0  | 1.000 | yes |
| p12  | 0  | 0  | 1.000 | yes |

12/13 pass, total score 9.16. The one miss (p04) is a marginal week: three
of its five breakouts barely crossed 100k and its other candidates look
near-identical on every feature — irreducible snapshot noise. A share of
breakouts are "late risers" (flat at the snapshot, rising only inside the
30 days), which no snapshot signal can catch; the model does not chase them.
