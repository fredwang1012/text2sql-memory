# First Haiku 5.5 run on `financial`, 22 December 2026

All 76 eval questions of BIRD dev `financial`, evidence hidden, in six modes plus the oracle reference, and memory
again without its example items. One database and one model: a first reading, not a result to cite.

| | |
| --- | --- |
| Model | `claude-haiku-5-5`, effort `medium`, Anthropic API |
| Code | commit `fa344b1` |
| Retrieval | BM25 only (no embeddings), 8 items per question |
| Knowledge | `knowledge/financial.yaml`, 40 hand-written items (31 without the examples) |
| Failed model calls | 0 of 608 questions; no generated query failed to run |
| Tokens | 2,043,173 prompt and 354,853 completion over both runs, about $0.38 at $0.10 and $0.50 per million |

## Result (`eval-financial.json`)

| Mode | Correct of 76 | EX | Warned |
| --- | --- | --- | --- |
| `schema` | 38 | 50.0% | 1 |
| `docs` | 36 | 47.4% | 8 |
| `alldocs` | 33 | 43.4% | 7 |
| `fewshot` | 43 | 56.6% | 1 |
| `docs+shots` | 45 | 59.2% | 2 |
| `memory` | 43 | 56.6% | 1 |
| `memory`, no examples (`eval-financial-memory-no-examples.json`) | 43 | 56.6% | 3 |
| oracle (reads eval evidence, not a fair system) | 40 | 52.6% | 1 |

| Paired test | Gap | 95% interval | Wins | Losses | McNemar p |
| --- | --- | --- | --- | --- | --- |
| memory vs schema | +6.6 | [+1.3, +13.2] | 5 | 0 | 0.062 |
| memory vs docs | +9.2 | [+2.6, +17.1] | 8 | 1 | 0.039 |
| memory vs alldocs | +13.2 | [+6.6, +21.1] | 10 | 0 | 0.002 |
| memory vs fewshot | 0.0 | [-7.9, +7.9] | 4 | 4 | 1.000 |
| memory vs docs+shots | -2.6 | [-9.2, +3.9] | 2 | 4 | 0.688 |
| docs+shots vs schema | +9.2 | [+3.9, +15.8] | 7 | 0 | 0.016 |
| fewshot vs schema | +6.6 | [-1.3, +14.5] | 7 | 2 | 0.180 |
| docs vs schema | -2.6 | [-9.2, +3.9] | 3 | 5 | 0.727 |
| alldocs vs schema | -6.6 | [-14.5, +1.3] | 2 | 7 | 0.180 |

## What it says

- **Typed memory does not beat the seed split used raw.** It ties `fewshot` (4 wins, 4 losses) and is two questions
  behind `docs+shots`. Its lead over `docs` and `alldocs` is real on this run, but those baselines never see the seed
  split. The gain is what the seed split teaches, not the typing or curation.
- **The examples are not what carries memory.** Without its 9 example items memory scores the same 43, with 3
  questions gained and 3 lost.
- **The data dictionary did not help this model.** `docs` and `alldocs` are below `schema`, not significantly, and
  both produce more queries with suspicious results (8 and 7 warned, against 1).
- **There is little room to gain on this database.** The oracle, which reads each question's own evidence, gets 40,
  two more than `schema` and fewer than `memory`. 24 of the 76 questions are wrong in every mode including the
  oracle, and 28 are right in every mode, so only 24 questions can separate any two systems. Of the 24 that always
  fail, 6 return a different number of columns from the gold query. The four read by hand (questions 90, 91, 94 and
  101) each answer a reasonable reading of the question where the gold query encodes another: a different tie-break,
  extra columns, or a looser meaning of a phrase. The other 20 have not been read.
- **The November pilot's gap did not carry over.** Qwen2.5-Coder 7B went from 31.6% to 55.3% with memory. Haiku 5.5
  starts at 50.0% from the schema alone and ends in the same place, 56.6%. The two runs also differ in retrieval and
  in the knowledge file, so the model is the likely cause, not a proven one.

## Limits

- 76 questions, one database: one question is 1.3 points, and no pair above involving `fewshot` or `docs+shots`
  against `memory` is close to significant in either direction.
- BM25 retrieval only. The pilot used hybrid retrieval, so the two runs differ in more than the model.
- `cost-test-5-questions.json` is the 5-question dry run made just before, kept for the token counts.
- The absolute path of the checkout was removed from the files; nothing else was changed.
