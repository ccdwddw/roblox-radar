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

Python 3.13, standard library only, deterministic (repeated runs are
byte-identical), ~0.05 s per snapshot (2 s cap).

## Approach

1. **Spike cleaning (iterative).** A single day's spike that fades within
   days is the classic false positive. A day jumping to >3x the previous
   day (prev >= 20) marks a spike; the spike day and its decaying tail
   (days above 2x the pre-spike base) are replaced by that base. The
   cleaning pass then restarts on the cleaned series and repeats (up to
   10 passes) until no new spike is found, so later spike clusters are
   removed too — a surviving second spike would inflate that game's
   recent level and fitted growth. In the 12 practice
   snapshots no breakout ever jumped >2.43x day-over-day, while 241 games
   jumped >3x and none broke out.
2. **Two scores per game**, both built on one shared recent fit
   (`_fit_recent`: mean of the last 3 cleaned days plus a log-linear
   growth slope over the recent window — the whole nonzero history for
   very new games, the last 7 days for older ones).
   - *Projected 30-day total:* the recent level is compounded forward
     30 days with the fitted growth shrunk toward 1 and decaying toward
     1 over the month.
   - *Logistic P(breakout):* features are log(recent level / required
     daily rate), capped 30-day growth, platform drift, favorites share,
     session length, new-launch flag, spike flag, and a flat-game-in-a-
     viral-week term. Weights were fit by logistic regression on the 12
     practice snapshots (2,325 eligible games, 68 breakouts) and are
     embedded as constants in `main.py`.
3. **Ranking** fuses the two scores (equal-weight average of the
   within-snapshot z-scores of log P and log projected total). Games are
   included while their projected total clears a drift-banded threshold
   — viral weeks get a lower bar (more games break out there), quiet
   weeks a higher one — capped at 10/8/6 picks by band. In the mid band
   only, a gated near-miss fill then tops the list up to the cap with
   the highest-fused remaining games projecting at least 0.45 x TARGET,
   but only when the model's own expected breakout count (sum of the
   top-10 logistic probabilities) is at least 1.65 — the gate keeps the
   fill out of weeks where the model itself expects little.
4. **New launches** (released <= 5 days ago) are ranked separately by
   favorites-share x session length, the only signal that beat chance
   for them in the practice data, and appended last (at most 3/2/1 by
   band).
5. **Empty list.** Platform drift is measured from the established games
   (visits >= 25,000): last-3 vs first-3 daily visits. No-breakout weeks
   drifted at 0.85-0.88 in practice while every breakout week drifted at
   0.98+, so drift < 0.93 answers `[]`.

Names, creators, ids and dates carry no signal and are never used.

## Validation (public examples, official reference checker, bar 0.4; ex1 bar 1.0)

| case | breakouts | picks | score | pass |
|------|----------:|------:|------:|------|
| ex1  | 1  | 1  | 1.0000 | yes |
| p01  | 2  | 2  | 0.6131 | yes |
| p02  | 2  | 3  | 0.4693 | yes |
| p03  | 3  | 3  | 0.4693 | yes |
| p04  | 5  | 10 | 0.4531 | yes |
| p05  | 4  | 5  | 0.5531 | yes |
| p06  | 7  | 10 | 0.4978 | yes |
| p07  | 15 | 10 | 0.7097 | yes |
| p08  | 14 | 10 | 0.8669 | yes |
| p09  | 16 | 10 | 0.6353 | yes |
| p10  | 0  | 0  | 1.0000 | yes |
| p11  | 0  | 0  | 1.0000 | yes |
| p12  | 0  | 0  | 1.0000 | yes |

**13/13 pass, total score 9.2676.** Scores are from the kit's official
reference checker run against this exact code; a second full run
produced byte-identical outputs.

How the score got here. The first version of this entry passed 12/13
(9.1555): p04 scored 0.3392 because three of its five breakouts sat at
fusion ranks 5/6/8 with projections of 0.48-0.75 x TARGET, just under
the mid band's 1.15 x TARGET bar, and the list stopped at 4 picks. Two
revisions followed, each verified with the official checker: iterative
spike cleaning (no score change on the public set; a robustness fix),
and the gated near-miss fill described in Approach 3, which raised p04
to 0.4531 (p06 moved 0.4996 -> 0.4978; every other case unchanged).
An unconditional version of the fill was measured and rejected: it
dropped p02 to 0.2201 and p05 to 0.3590 (total 8.8243), because the
checker's normalizer grows with pick count.
