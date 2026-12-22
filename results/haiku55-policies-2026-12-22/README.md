# Write-policy pilot on three databases, 22 December 2026

Does learning from simulated feedback help on questions the feedback was not about? Three databases where the
headroom check left room above the baselines ([../haiku55-headroom-2026-12-22](../haiku55-headroom-2026-12-22/README.md)):
`thrombosis_prediction`, `formula_1` and `codebase_community`. The eval split of each is cut in half. One half is a
stream of 56 to 63 questions answered in order, with feedback after each; the other half is held out and answered
once before the stream and once after it. Every store starts from the seed-split questions as examples
(`--start shots`), the `fewshot` baseline of the earlier runs. The evidence stays hidden throughout.

| | |
| --- | --- |
| Model | `claude-haiku-5-5`, effort `medium`, for the answers, the simulated user and the distiller |
| Code | commit `4f14cfd` (the three `frozen` runs: `f9b38e8`, same `app/learn.py`) |
| Retrieval | BM25 only, 8 items per question |
| Runs | 21: per database `frozen`, then `raw`, `rules` and `verified` with a careful user and with one who approves 30% of the wrong answers |
| Questions | 179 stream, 189 held out |
| Failed model calls | 0 in all 21 runs. The simulated user's correction gave away SQL twice (`formula_1`); those two corrections were not used |
| Cost | About $4, estimated from roughly 6,200 model calls (repairs not counted) at the $0.00065 a call of the earlier runs. These files carry no token counts |

The first attempt was cut off after the three `frozen` runs; the other 18 ran 13 hours later with
`python -m app.policy_grid`. `grid.log` is that second batch.

## Held-out questions after the stream

`python -m app.policy_report results/haiku55-policies-2026-12-22/*-n??.json`:

| Policy | Careless approvals | Start | End | Fixed | Broken | vs `frozen` | Items added | Rules dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `frozen` | | 46.0% | 48.1% | 6 | 2 | | 0 | 0 |
| `raw` | 0% | 46.6% | 43.9% | 7 | 12 | -4.2 (2 wins, 10 losses, p = 0.039) | 178 | 0 |
| `rules` | 0% | 46.6% | 41.3% | 7 | 17 | -6.9 (4, 17, p = 0.007) | 169 | 0 |
| `verified` | 0% | 46.6% | 45.0% | 8 | 11 | -3.2 (8, 14, p = 0.29) | 56 | 131 |
| `raw` | 30% | 47.1% | 47.1% | 8 | 8 | -1.1 (5, 7, p = 0.77) | 179 | 0 |
| `rules` | 30% | 45.5% | 43.4% | 7 | 11 | -4.8 (4, 13, p = 0.049) | 133 | 0 |
| `verified` | 30% | 47.1% | 45.5% | 7 | 10 | -2.6 (5, 10, p = 0.30) | 39 | 112 |

## How much of that is noise

`frozen` changes nothing in its store and still moved by 8 questions. Every run answers the held-out questions
once before its stream, with the same store, so with `frozen`'s last checkpoint there are 8 answers per question
under one condition (`python results/haiku55-policies-2026-12-22/noise_check.py`):

- Mean of the 8: 46.7%. Two identical runs differ on 10 questions on average (5 to 15) and by 0.9 points in
  accuracy, at most 2.6. 165 of the 189 questions got the same result all 8 times.
- `frozen`'s own end, 48.1%, is the highest of the 8. A comparison with that single run overstates every loss.

Each policy's end against the mean of the 8, with a bootstrap over questions:

| Policy | Careless approvals | End | Change | 95% interval | `codebase_community` | `formula_1` | `thrombosis_prediction` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `raw` | 0% | 43.9% | -2.8 | -6.5 to +0.7 | -1.2 | -6.4 | -0.9 |
| `rules` | 0% | 41.3% | -5.4 | -9.8 to -1.3 | -4.1 | -3.1 | -9.5 |
| `verified` | 0% | 45.0% | -1.7 | -5.7 to +2.1 | +1.6 | -1.4 | -6.0 |
| `raw` | 30% | 47.1% | +0.4 | -2.8 to +3.6 | +3.0 | +0.2 | -2.6 |
| `rules` | 30% | 43.4% | -3.3 | -7.4 to +0.6 | -1.2 | -3.1 | -6.0 |
| `verified` | 30% | 45.5% | -1.2 | -5.0 to +2.7 | +3.0 | -4.7 | -2.6 |

## What it says

- **No policy helped the held-out questions.** Five of the six are inside the noise. The best point estimate is
  +0.4 and the intervals rule out a gain of more than about 3 points.
- **Rules distilled from corrections and used at once made things worse**: 5.4 points below the baseline with a
  careful user, the one clear effect in the table. They also did not help the stream itself: over the second half of
  each stream `rules` answered 28.9% right against `frozen`'s 35.6% on the same questions (3 wins, 9 losses, p = 0.15).
- **The check in `verified` removed most of that harm by removing most of the rules.** It asks the corrected
  question again with the new rules in the store and keeps them only if the answer is now right. With a careful user
  that happened for 28 of 95 corrections (6 of 22, 14 of 35, 8 of 38 by database), and 19 of 72 with the careless
  one. So about 7 corrections in 10 did not fix the very question they were written for, once turned into rules.
- **The stream got no easier.** No policy answered its stream better than `frozen` did (41.9% to 46.4% against 44.7%).
- **The careless user made no visible difference** at this size. Nothing was being learned that noise could spoil.

## Why so little is learned: a first look

The corrections are written by the simulated user, who sees the gold query and may describe what is wrong but may
not give SQL. Two things then limit what the store can gain.

1. Most of what was written does not repair even its own question (the 28 of 95 above). Whether the correction, the
   distilling or the retrieval loses the information is not measured here.
2. Little of what a stream could teach applies to other questions. Using the hidden evidence as a stand-in for
   "what a question needs to know", only 32 of the 189 held-out questions (1, 8 and 23 by database) need a piece
   of evidence that some stream question also needs and that no seed example already shows. The count splits
   evidence on ";" and matches clauses by word overlap, so it is rough. On those 32 no policy gained either.

## Limits

- One model, three databases, 189 held-out questions, one stream order, and one run per cell. Only the baseline has
  repeats. The databases were picked because the oracle beat the baselines there.
- The user is simulated by the same small model that answers. A stronger one, or a user who gives the right query,
  is not tested, and neither is a store that starts empty.
- `raw` keeps a correction as a note on its question and a confirmed answer as an example. It never sees a right
  query for a question that was answered wrong.
- The files do not record which items each held-out question retrieved, the final store, or token counts, so why a
  given question broke cannot be read from them.
