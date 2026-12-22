# Headroom check on the other ten databases, 22 December 2026

How much can any knowledge help Claude Haiku 5.5 on BIRD dev with the evidence hidden? Four modes on every database
except `financial` (already run, see [../haiku55-2026-12-22](../haiku55-2026-12-22/README.md)): `schema`, the two
seed-split baselines `fewshot` and `docs+shots`, and the oracle, which reads each eval question's own evidence.
There is no `memory` row: hand-written knowledge exists for `financial` only.

| | |
| --- | --- |
| Model | `claude-haiku-5-5`, effort `medium`, Anthropic API |
| Code | commit `92a606b` (same code as `fa344b1`, which ran `financial`) |
| Retrieval | BM25 only, 8 items per question |
| Questions | 978 eval questions in 10 databases; 1,054 with `financial` |
| Failed model calls | 0. Two gold queries fail to run (one in `card_games`, one in `codebase_community`) and count as wrong in every mode |
| Tokens | 17,489,431 prompt and 1,733,811 completion, about $2.62 at $0.10 and $0.50 per million. The prompt count keeps the larger of a question's first call and its repair, so the bill is somewhat higher |

## Correct answers (EX)

| Database | n | `schema` | `fewshot` | `docs+shots` | oracle |
| --- | --- | --- | --- | --- | --- |
| california_schools | 61 | 52.5% | 55.7% | 55.7% | 59.0% |
| card_games | 133 | 39.1% | 47.4% | 48.9% | 51.1% |
| codebase_community | 130 | 50.8% | 57.7% | 56.9% | 65.4% |
| debit_card_specializing | 42 | 50.0% | 66.7% | 59.5% | 52.4% |
| european_football_2 | 86 | 59.3% | 67.4% | 69.8% | 66.3% |
| financial (earlier run) | 76 | 50.0% | 56.6% | 59.2% | 52.6% |
| formula_1 | 124 | 37.9% | 43.5% | 46.0% | 52.4% |
| student_club | 91 | 65.9% | 73.6% | 72.5% | 73.6% |
| superhero | 100 | 74.0% | 74.0% | 72.0% | 79.0% |
| thrombosis_prediction | 114 | 14.9% | 29.8% | 28.9% | 38.6% |
| toxicology | 97 | 54.6% | 69.1% | 70.1% | 58.8% |
| **All 11** | **1,054** | **48.5%** | **56.6%** | **56.8%** | **58.8%** |

Pooled over the 1,054 questions (exact McNemar, two-sided):

| Pair | Gap | Wins | Losses | p |
| --- | --- | --- | --- | --- |
| oracle vs schema | +10.3 | 153 | 44 | < 0.001 |
| fewshot vs schema | +8.2 | 114 | 28 | < 0.001 |
| docs+shots vs schema | +8.3 | 116 | 28 | < 0.001 |
| oracle vs fewshot | +2.2 | 108 | 85 | 0.11 |
| oracle vs docs+shots | +2.0 | 106 | 85 | 0.15 |
| docs+shots vs fewshot | +0.2 | 39 | 37 | 0.91 |

By difficulty (`schema` / `fewshot` / `docs+shots` / oracle): simple 55.6 / 64.1 / 62.8 / 64.5 (626 questions),
moderate 39.0 / 45.5 / 48.0 / 51.1 (323), challenging 35.2 / 46.7 / 48.6 / 48.6 (105).

## What it says

- **The evidence is worth about 10 points to this model**, in line with the gap other work reports for BIRD dev.
- **Seed examples recover about four fifths of it.** Showing the model the 8 closest seed-split questions of the same
  database, with their evidence and SQL, gains 8.2 points. What is left between that and the oracle is 2 points and
  not significant on 1,054 questions.
- **The two are not the same questions.** The oracle and `fewshot` disagree on 193 questions (108 against 85), so
  each knows things the other does not. On four databases the seed examples beat the oracle outright.
- **Headroom differs by database.** `thrombosis_prediction`, `formula_1` and `codebase_community` leave 6 to 10
  points between the best fair baseline and the oracle. `financial`, `toxicology`, `debit_card_specializing` and
  `european_football_2` leave none.

## Limits

- The seed examples are labelled questions from the same database (30% of its dev questions, evidence and gold SQL
  included). That is more supervision than methods that generate evidence without labels, so `fewshot` here is a
  baseline for systems that learn from solved or corrected questions, not a rival to those methods.
- One model, one effort setting, one run per cell, BM25 retrieval. Per-database rows have 42 to 133 questions, so
  single rows are noisy; the pooled rows carry the weight.
- The pooled tests treat questions as independent and ignore that they cluster by database.
- The absolute paths of the checkouts were removed from the files; nothing else was changed.
