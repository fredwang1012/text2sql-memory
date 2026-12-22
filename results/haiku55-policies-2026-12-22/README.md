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
| Code | commit `4f14cfd` (the three `frozen` runs: `f9b38e8`, same `app/learn.py`); `sql` and `solved`: `9c4f911` |
| Retrieval | BM25 only, 8 items per question |
| Runs | 30: per database `frozen` and `solved` once, and `raw`, `rules`, `verified` and `sql` with a careful user and with one who approves 30% of the wrong answers |
| Questions | 179 stream, 189 held out |
| Failed model calls | 0 in all 30 runs. The simulated user's correction gave away SQL twice (`formula_1`); those two corrections were not used |
| Cost | About $5.50, estimated from roughly 8,500 model calls (repairs not counted) at the $0.00065 a call of the earlier runs. These files carry no token counts |

Three batches on one day: the three `frozen` runs (the rest of that attempt was cut off), the other 18 runs of
the first four policies 13 hours later (`grid.log`), and the 9 runs of `sql` and `solved` after those
(`grid-ceiling.log`). The last two batches ran through `python -m app.policy_grid`.

| Policy | What is written after a stream question |
| --- | --- |
| `frozen` | Nothing |
| `raw` | A confirmed answer as an example; a correction in the user's words as a note on that question |
| `rules` | The correction distilled into up to 3 draft rules, usable at once |
| `verified` | As `rules`, kept only if the corrected question is then answered right |
| `sql` | A confirmed answer as an example; for a wrong answer, the gold query as an example. No prose, no model |
| `solved` | The question with its evidence and gold query, as the seed examples are stored. A ceiling, not a product |

## Held-out questions after the stream

`python -m app.policy_report results/haiku55-policies-2026-12-22/*-n??.json`:

| Policy | Careless approvals | Start | End | Fixed | Broken | vs `frozen` | Items added | Rules dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `frozen` | | 46.0% | 48.1% | 6 | 2 | | 0 | 0 |
| `raw` | 0% | 46.6% | 43.9% | 7 | 12 | -4.2 (2 wins, 10 losses, p = 0.039) | 178 | 0 |
| `rules` | 0% | 46.6% | 41.3% | 7 | 17 | -6.9 (4, 17, p = 0.007) | 169 | 0 |
| `verified` | 0% | 46.6% | 45.0% | 8 | 11 | -3.2 (8, 14, p = 0.29) | 56 | 131 |
| `sql` | 0% | 44.4% | 50.3% | 15 | 4 | +2.1 (11, 7, p = 0.48) | 178 | 0 |
| `solved` | | 46.6% | 48.1% | 6 | 3 | 0.0 (8, 8, p = 1.00) | 179 | 0 |
| `raw` | 30% | 47.1% | 47.1% | 8 | 8 | -1.1 (5, 7, p = 0.77) | 179 | 0 |
| `rules` | 30% | 45.5% | 43.4% | 7 | 11 | -4.8 (4, 13, p = 0.049) | 133 | 0 |
| `verified` | 30% | 47.1% | 45.5% | 7 | 10 | -2.6 (5, 10, p = 0.30) | 39 | 112 |
| `sql` | 30% | 46.6% | 47.1% | 8 | 7 | -1.1 (8, 10, p = 0.82) | 179 | 0 |

## How much of that is noise

`frozen` changes nothing in its store and still moved by 8 questions. Every run answers the held-out questions
once before its stream, with the same store, so with `frozen`'s last checkpoint there are 11 answers per question
under one condition (`python results/haiku55-policies-2026-12-22/noise_check.py`):

- Mean of the 11: 46.5%. Two identical runs differ on 10 questions on average (5 to 15) and by 1.0 point in
  accuracy, at most 3.7. 161 of the 189 questions got the same result all 11 times.
- `frozen`'s own end, 48.1%, is the highest of the 11, and the `sql` run's own start, 44.4%, is the lowest. The
  "vs `frozen`" and "Fixed / Broken" columns above lean on those single runs; the table below does not.

Each policy's end against the mean of the 11, with a bootstrap over questions:

| Policy | Careless approvals | End | Change | 95% interval | `codebase_community` | `formula_1` | `thrombosis_prediction` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `raw` | 0% | 43.9% | -2.5 | -6.2 to +1.0 | -1.0 | -6.4 | -0.3 |
| `rules` | 0% | 41.3% | -5.2 | -9.5 to -1.0 | -3.9 | -3.1 | -8.9 |
| `verified` | 0% | 45.0% | -1.5 | -5.5 to +2.3 | +1.8 | -1.5 | -5.5 |
| `sql` | 0% | 50.3% | +3.8 | +0.2 to +7.6 | +3.2 | +5.1 | +3.1 |
| `solved` | | 48.1% | +1.7 | -1.3 to +4.8 | +1.8 | +1.8 | +1.4 |
| `raw` | 30% | 47.1% | +0.6 | -2.5 to +3.9 | +3.2 | +0.1 | -2.0 |
| `rules` | 30% | 43.4% | -3.1 | -7.2 to +0.8 | -1.0 | -3.1 | -5.5 |
| `verified` | 30% | 45.5% | -1.0 | -4.9 to +2.9 | +3.2 | -4.8 | -2.0 |
| `sql` | 30% | 47.1% | +0.6 | -3.0 to +4.2 | +0.4 | +0.1 | +1.4 |

## What it says

- **Feedback in words did not help the held-out questions.** `raw`, `rules` and `verified` are at or below the
  baseline in both settings, and their intervals rule out a gain of more than about 4 points.
- **Rules distilled from corrections and used at once made things worse**: 5.2 points below the baseline with a
  careful user. They also did not help the stream itself: over the second half of each stream `rules` answered
  28.9% right against `frozen`'s 35.6% on the same questions (3 wins, 9 losses, p = 0.15).
- **The check in `verified` removed most of that harm by removing most of the rules.** It asks the corrected
  question again with the new rules in the store and keeps them only if the answer is now right. With a careful user
  that happened for 28 of 95 corrections (6 of 22, 14 of 35, 8 of 38 by database), and 19 of 72 with the careless
  one. So about 7 corrections in 10 did not fix the very question they were written for, once turned into rules.
- **The ceiling is low.** A user who hands over the right query for every wrong answer (`sql`) gains 3.8 points,
  with an interval that just clears zero, and the gain is of the same sign in all three databases. Adding every
  stream question with its evidence, as if the seed split were twice as large (`solved`), gains 1.7, which cannot
  be told from zero or from `sql`. The seed examples already took most of what examples can give: on these three
  databases `fewshot` was 8 to 15 points above `schema` in the headroom run, and the next 56 to 63 solved questions
  add 2 to 4.
- **Careless approvals erased that small gain.** With 30% of the wrong answers approved, so that their wrong
  queries are stored as examples and their right ones never arrive, `sql` ends at +0.6. The two intervals overlap,
  so this is a direction, not a finding. For the three policies that learn from words there was nothing to erase.
- **The stream got no easier under any policy** (41.9% to 46.4% right against `frozen`'s 44.7%).

## Why so little is learned: a first look

The corrections are written by the simulated user, who sees the gold query and may describe what is wrong but may
not give SQL. Two things then limit what the store can gain.

1. Most of what was written does not repair even its own question (the 28 of 95 above). Whether the correction, the
   distilling or the retrieval loses the information is not measured here.
2. Little of what a stream could teach applies to other questions. Using the hidden evidence as a stand-in for
   "what a question needs to know", only 32 of the 189 held-out questions (1, 8 and 23 by database) need a piece
   of evidence that some stream question also needs and that no seed example already shows. The count splits
   evidence on ";" and matches clauses by word overlap, so it is rough. On those 32 only `sql` with a careful
   user gained (+6.0 points, which is 2 questions).

## Limits

- One model, three databases, 189 held-out questions, one stream order, and one run per cell. Only the baseline has
  repeats. The databases were picked because the oracle beat the baselines there.
- The user is simulated by the same small model that answers. A stronger one is not tested, and neither is a store
  that starts empty, where there is more to learn.
- A gain of 2 to 4 points is at the edge of what 189 questions can show: two identical runs differ by 1 point on
  average and by up to 3.7.
- The files do not record which items each held-out question retrieved, the final store, or token counts, so why a
  given question broke cannot be read from them.
