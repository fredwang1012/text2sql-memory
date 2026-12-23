# Pilot run, 10 November 2026 (preliminary)

The first run of both experiments against a real model. It is kept as a record of what was measured, not as a result
to cite: one small local model, one database, and code that has changed since.

| | |
| --- | --- |
| Model | `qwen2.5-coder:7b-8k` (Qwen2.5-Coder 7B with an 8K context window) on a local Ollama server, through the OpenAI-compatible endpoint |
| Database | BIRD dev `financial`, evidence hidden: 30 seed and 76 eval questions (`split-financial.json`) |
| Retrieval | hybrid (BM25Plus plus multilingual-e5), 8 items per question |
| Knowledge | 40 hand-written items; SHA-256 `fc415230...` of `knowledge/financial.yaml` at the time, not the current file |
| Code | the files record commit `0bbb8bc`, which is not in `main`'s history |

## Three-mode comparison (`eval-qwen7b.json`, `eval-run.log`)

| Mode | Correct of 76 | EX | SQL errors |
| --- | --- | --- | --- |
| `schema` | 24 | 31.6% | 19.7% |
| `docs` | 27 | 35.5% | 19.7% |
| `memory` | 42 | 55.3% | 11.8% |

| Paired test | Gap | 95% interval | Wins | Losses | McNemar p |
| --- | --- | --- | --- | --- | --- |
| memory vs schema | +23.7 | [+10.5, +36.8] | 24 | 6 | 0.001 |
| docs vs schema | +3.9 | [-6.6, +14.5] | 10 | 7 | 0.629 |
| memory vs docs | +19.7 | [+6.6, +32.9] | 22 | 7 | 0.008 |

By difficulty (schema / docs / memory): simple 50.0 / 47.6 / 61.9 (42 questions), moderate 11.1 / 22.2 / 59.3 (27),
challenging 0.0 / 14.3 / 0.0 (7).

## Learning curve (`learn-qwen7b.json`)

Seeded store, the first 30 of the 43 stream questions, 33 held-out test questions. 9 corrections added 17 draft rules
and 2 drafts were promoted. Held-out accuracy was 45.5% before the stream, 45.5% after 10 questions and 42.4% after
20, the last checkpoint: one question lower than at the start (2 questions gained, 3 lost, p = 1.0). Rules written
straight from corrections did not help this model on unseen questions.

## What this run cannot show

- **The baselines are too weak.** `docs` has no examples and nothing from the seed split, while `memory` has both.
  The `fewshot` and `docs+shots` modes added since give a baseline the same seed questions, evidence and SQL; until
  memory is compared with them, the +19.7 points over `docs` may come from the seed split alone.
- **One database and 76 questions.** One question is 1.3 points. The wide intervals above are the honest size of the
  evidence.
- **Not reproducible from the current tree.** The knowledge file and the code have both changed since. The run also
  predates per-question token counts, so it cannot show whether any prompt was cut at the 8K window.
- **A 7B model.** Whether the gap holds for a stronger model is not known.

The files are the originals except for one change: the absolute path of the local checkout was removed from the
`split_file` and `store` fields and from one log line.
