# text2sql-memory

A text-to-SQL layer that retrieves business logic, not just schema. The knowledge lives in a typed, versioned store of
glossary terms, metric definitions, join paths, conventions, verified examples and value hints. A question pulls the
few items that matter, and the model writes SQL with them in front of it. The goal is to beat two baselines on
execution accuracy on BIRD, with the BIRD evidence hidden: the schema alone, and flat RAG over the database's data
dictionary.

**Status:** Tier 1 (retrieval) and Tier 2 (learning from corrections) are built and tested with a fake model. Three
runs against real models exist: a pilot on a small local model
([results/pilot-2026-11-10](results/pilot-2026-11-10/README.md)), a first run on Claude Haiku 5.5 on `financial`
([results/haiku55-2026-12-22](results/haiku55-2026-12-22/README.md)) and the baselines on the other ten databases
([results/haiku55-headroom-2026-12-22](results/haiku55-headroom-2026-12-22/README.md)). On Haiku 5.5 typed memory beats the schema and
the data dictionary but not few-shot examples drawn from the same seed split, so the goal above is not met.
A [knowledge editor](#knowledge-editor-and-setup-chatbot) with a setup chatbot is built and tested without a model;
it has not been run with a real one yet.

## Why

A schema says what a column is called, not what it means. In BIRD's `financial` database, `district.A11` is the
average salary, `A3` is the region and `A14` is the number of entrepreneurs per 1000 inhabitants. The schema does not
say so. The meanings come from the evidence hint attached to each question and from the data dictionary CSVs that ship
with the database (`database_description`). With both taken away, a model guesses from the syntax. This project keeps
the meaning in a store that can be reviewed and corrected, and retrieves it per question.

## Quick start

Prerequisites: Python 3.12 with [uv](https://docs.astral.sh/uv/) and a model to write the SQL: an Anthropic API key,
or a free option such as a local Ollama model (see [Choosing a model](#choosing-a-model)). An Anthropic key can go in
`.env` (`ANTHROPIC_API_KEY=...`) or in the environment. If neither is set, the SDK's own credential lookup is used,
such as an `ant auth login` profile.

```bash
py -3.12 -m uv sync                          # or plain: uv sync
# optional, for hybrid retrieval (a large PyTorch download): py -3.12 -m uv sync --extra embed
py -3.12 -m uv run python scripts/get_bird.py   # downloads BIRD dev into data/ (about 330 MB)
cp .env.example .env                         # then set ANTHROPIC_API_KEY (or export it)
py -3.12 -m uv run python -m app.cli seed    # import knowledge/financial.yaml into the store
py -3.12 -m uv run python -m app.cli ask "How many clients are in the Prague region?"
py -3.12 -m uv run python -m app.evaluate    # the comparison, see below
```

`ask` takes `--mode schema`, `docs`, `alldocs`, `fewshot`, `docs+shots` or `memory` (the default) and prints the SQL, the rules it
used, any warnings about the result and the first rows.
`python -m app.cli items` lists what is stored. Settings come from the environment or `.env`: `LLM_PROVIDER` (see
below), `LLM_MODEL` (default `claude-opus-5-5`), `LLM_EFFORT` (default `medium`, Anthropic only), `EMBED` (`auto` or
`off`), `LLM_NUM_CTX` (context window, see below), `DB_ID`, `DATA_DIR` and `MEMORY_DB`.

### Choosing a model

The comparison needs a model to write the SQL; it does not have to be Claude. `LLM_PROVIDER=anthropic` (the default)
uses the Anthropic API with structured outputs. `LLM_PROVIDER=openai` uses any OpenAI-compatible `/chat/completions`
endpoint in JSON mode, set by `LLM_BASE_URL`, `LLM_MODEL` and, when the endpoint needs one, `LLM_API_KEY`.
`LLM_PROVIDER=ollama` uses Ollama's native `/api/chat` at `LLM_BASE_URL` (with or without the `/v1` suffix):

| Option | Cost | Notes |
| --- | --- | --- |
| Ollama, local | Free | No key and no rate limit. A coder model such as Qwen2.5-Coder; the `financial` schema prompt needs a context window of at least 8K tokens. Use `LLM_PROVIDER=ollama` (see below). |
| Gemini API | Free tier | OpenAI-compatible endpoint; limits depend on the model. |
| OpenRouter `:free` models | Free | Low daily request caps, so a full run can take more than a day. |
| Anthropic API | Paid | The default. |

**Context window.** Ollama's default window is 4K tokens on most GPUs, and it cuts a longer prompt without an error,
so the model answers a question it only partly saw. `LLM_PROVIDER=ollama` sends the window with every request:
`LLM_NUM_CTX`, 16384 by default. With `LLM_PROVIDER=openai` against Ollama the server decides: start it with
`OLLAMA_CONTEXT_LENGTH=16384` and set `LLM_NUM_CTX` to the same value. Either way the token counts of every call are
recorded per question in `results.json` (`prompt_tokens`, `completion_tokens`), together with `num_ctx`, and a
prompt that uses 95% or more of the window is flagged (`near_context_limit`) and warned about while the run goes on.
With Anthropic the counts show what a run cost.

Rate limits (HTTP 429) and server errors are retried up to 3 times with backoff, honouring `Retry-After`. Any model
works for the claim being tested, because every mode uses the same one; numbers from different models are not
comparable with each other. The model and provider are recorded in `results.json`.

## How it works

1. **Terms.** The question is first matched exactly against the `terms` of glossary, metric, value hint and convention
   items (lowercased, simple plurals folded, whole-word and whole-phrase). Exact matches come first, more certain and
   more specific ones before the rest.
2. **Retrieval.** The remaining slots (8 items in all) are filled by hybrid search: BM25Plus scaled by the highest
   score, plus cosine similarity from multilingual-e5 embeddings when the `embed` extra is installed (0.6 cosine, 0.4
   BM25). Without embeddings a hit must share a query term. The best verified example is included when one exists. The
   items are passed to the model along with the schema.
3. **Generation.** The model returns SQL and the ids of the items it relied on. Items it cites are counted as used.
4. **Execution.** The SQL runs read-only against the BIRD SQLite file. If it fails, the model gets the error and one
   chance to repair it.

Execution is read-only: a single `SELECT` or `WITH` statement, opened with `mode=ro`, a timeout and a row cap of
10,000 rows. The eval scores gold and predicted SQL without that cap, so a long result is compared in full.

## Knowledge items

| Type | What it holds |
| --- | --- |
| `glossary` | What a column, code or business term means ("`A11` is the average salary"). |
| `metric` | How a number is computed, including the exact SQL expression. |
| `join_path` | Which tables join and on which keys, including the non-obvious ones. |
| `convention` | Defaults and rules of thumb ("a question about the Prague branch filters the region column"). |
| `example` | A verified question and SQL pair. |
| `value_hint` | The exact spelling and meaning of stored values ("`'POPLATEK MESICNE'` means monthly issuance"). |

Every item has a status (`draft`, `reviewed`, `certified`), a version history and a provenance label. Items are
edited as YAML in `knowledge/<db>.yaml` and imported with `python -m app.cli seed`; an edited item becomes a new
version. `knowledge/financial.yaml` holds 40 hand-written items for the `financial` database. 9 of them are worked
`example` items (a question and its SQL) written from seed-split questions; the flat-RAG `docs` baseline gets no
examples, so part of a gap between `memory` and `docs` may come from the examples alone (`--exclude-kinds example`
measures it).

Provenance names every source a claim rests on: `schema` (table and column definitions), `docs` (BIRD's
`database_description` files), `data` (checked by querying the database) and `seed:<id>` (the evidence of that
seed-split question). Two more come from the [knowledge editor](#knowledge-editor-and-setup-chatbot): `llm` (a
description a model drafted from the schema and the data) and `user` (what a person wrote or told the chatbot).

## Honesty rule for the eval

The comparison is only meaningful if the knowledge does not contain the answers. So:

- Knowledge may be written from (a) the database schema and data, and (b) the evidence of the **seed** split of
  questions. Eval-split questions, gold SQL and evidence are never read while seeding.
- The split is deterministic: a question lands in seed or eval by a hash of its id (seed value 13, 30% to seed), so it
  does not depend on list order. For `financial` that is 30 seed and 76 eval questions, recorded in
  `data/split-financial.json`.
- The evidence of eval questions is hidden from every mode except `--oracle`, which exists to show the ceiling.
- BIRD's `database_description` CSVs are a data dictionary that ships with the database, so they may seed knowledge
  (label: `docs`). The per-question evidence of eval questions never may.

Provenance format is validated on import, and a test fails if any item cites an eval-split question. Rules learned from
corrections (`feedback:<answer>`) inherit the same rule: do not export rules learned on eval-split questions into the
knowledge file used for the comparison. The learning loop runs on a temporary store, so it never does.

## Running the comparison

```bash
py -3.12 -m uv run python -m app.evaluate --json results.json
```

This runs every eval-split question in three modes with the evidence hidden:

| Mode | What the model gets besides the schema |
| --- | --- |
| `schema` | Nothing. |
| `docs` | Flat RAG: the 8 closest chunks of BIRD's `database_description` CSVs, one chunk per column, found by the same hybrid search. No item types, no term matching, no seed-split knowledge, no examples. |
| `memory` | The 8 items retrieved from the typed store. |

`memory` beating `schema` could just mean "more text helps"; `memory` beating `docs` means the items help beyond the
data dictionary they were partly written from. But `docs` never sees the seed split, and the knowledge was written
from it. Three more baselines close that gap and one other. They run only when named in `--modes`:

| Mode | What the model gets besides the schema |
| --- | --- |
| `alldocs` | The whole data dictionary, every column's chunk, with no retrieval. BIRD dev dictionaries have 11 to 199 columns, so they fit in a prompt. It rules out "memory only wins because `docs` retrieved the wrong chunks". |
| `fewshot` | Dynamic few-shot: the 8 seed-split questions closest to the one asked, each with its evidence and gold SQL, found by the same hybrid search. No curation, no item types, no term matching. |
| `docs+shots` | The data-dictionary chunks and those seed examples in one index, 8 items in all. Like `memory`, it always keeps at least one example. |

The last two are the controls that matter most. They read exactly what the knowledge was allowed to read from the
seed split, used raw. If `memory` does not beat them, its gain over `docs` comes from having seen the seed split, not from
typing or curating what it saw. Eval-split questions never reach them; a test checks it.

```bash
py -3.12 -m uv run python -m app.evaluate --modes schema docs alldocs fewshot docs+shots memory --json results.json
```

It executes the gold and predicted SQL and reports execution accuracy overall and by BIRD difficulty, the error rate,
the mean number of rules cited per question, and two diagnostics:

- **coverage:** the share of the gold query's columns (join keys left out) that are named anywhere in the items the
  model was shown. It is a proxy for retrieval recall: low coverage on a wrong answer points at retrieval, high
  coverage at generation. It reads the gold SQL, so it is measured after the fact and never shown to the model.
- **warned:** queries that ran but returned no rows, an all-NULL column, or mostly duplicate rows (often a join that
  fans out). `ask` prints the same warnings. Each baseline is compared with `schema`, and `memory` with every other
mode that ran. Each of those pairs gets a paired test on the same questions: the EX gap, a 95% bootstrap interval (10,000 resamples of the questions, fixed
seed), the questions only one side got right, and an exact two-sided McNemar p-value. With 76 questions, one question
is 1.3 points, so a gap whose interval crosses zero is not a result. `results.json` holds the same plus the SQL, the
item ids and the outcome of every question.

Options: `--db`, `--modes` (default `schema docs memory`), `--limit N`, `--json FILE`, `--resume FILE`, `--oracle`,
`--exclude-kinds KIND ...` and `--yes`.

**Ablation.** `--exclude-kinds` leaves item kinds out of the memory store for that run, for example
`--modes memory --exclude-kinds example value_hint`. Run it once per kind to see which kinds carry the gain. The
excluded kinds are recorded in `results.json`.

Per mode, every question costs one LLM call, or two if the first SQL fails to run, so the total is questions x modes
(times one to two): 228 to 456 calls for a full three-mode run on `financial`. The harness prints the number of calls, the model and the effort first and asks for confirmation;
`--yes` skips the prompt. Try `--limit 5` before a full run.

Memory mode always seeds a temporary store from `knowledge/<db>.yaml`, so a run is reproducible from the committed
file. Your real `memory.db` is never read or changed. A failed model call on one question (a rate limit, a timeout, a
server error) is recorded as `call_failed` and the run continues. Such a question says nothing about the mode, so it is
left out of EX, the error rate and the paired tests, and the report shows it in a `failed` column (`ex_all` in
`results.json` still counts it as wrong). After 5 failures in a row the run stops and prints the partial report.
Missing credentials stop it at once. `--resume FILE` reloads an earlier `--json` file and asks only the questions that
failed or were never reached; it refuses a file made with a different model, git commit, knowledge file or ablation. With `--json`, results are saved after every question, together with the
retrieval mode actually used (`hybrid` or `bm25`), the SHA-256 of the knowledge file, the number of items retrieved,
the number of seed examples the `fewshot` and `docs+shots` baselines searched and the git commit.

`--oracle` adds a third row where the question's BIRD evidence is given to the model as a single rule. It is an
upper-bound reference. It reads eval evidence, so it is not a fair system and its number must not be compared with the
other two as a result.

Execution match is BIRD's: the result sets are compared as sets of rows. One deviation: floats are rounded to 6
decimal places before comparing, so tiny floating-point differences do not count as wrong answers. A result cut off by
the row limit counts as wrong and is reported as `n_truncated`.

### Results

Two runs on the 76 eval questions of `financial`. Neither is a result to cite: one database, and one question is 1.3
points.

| Run | `schema` | `docs` | `alldocs` | `fewshot` | `docs+shots` | `memory` | oracle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Claude Haiku 5.5, BM25, 22 Dec 2026 ([files](results/haiku55-2026-12-22/README.md)) | 50.0% | 47.4% | 43.4% | 56.6% | 59.2% | 56.6% | 52.6% |
| Qwen2.5-Coder 7B, hybrid, 10 Nov 2026, earlier code ([files](results/pilot-2026-11-10/README.md)) | 31.6% | 35.5% | | | | 55.3% | |

On Haiku 5.5, `memory` beats `docs` (+9.2 points, p = 0.039) but ties `fewshot` and is two questions behind
`docs+shots`, so the typed, curated store adds nothing measurable over the seed split used raw. The oracle is only two
questions above `schema`, and 24 of the 76 questions are wrong in every mode including the oracle, so this database
leaves little room for any knowledge to help a model of this strength. The pilot's large gap for the 7B model did not
carry over.

A second Haiku 5.5 run covers the other ten databases in four modes
([files](results/haiku55-headroom-2026-12-22/README.md)). Over all 1,054 eval questions: `schema` 48.5%, `fewshot`
56.6%, `docs+shots` 56.8%, oracle 58.8%. The evidence is worth about 10 points, and seed examples of the same database
recover about 8 of them. Any system that learns from solved or corrected questions has to beat that baseline.

A first pilot of the learning loop on that footing ([files](results/haiku55-policies-2026-12-22/README.md)) found
little to learn. On three databases, starting from the seed examples and taking feedback on 179 stream questions, the
189 held-out questions went from 46.5% (two identical runs are already 1.0 point apart on average) to:

| | `raw` | `rules` | `verified` | `sql` | `solved` |
| --- | --- | --- | --- | --- | --- |
| Careful user | -2.5 | -5.2 | -1.5 | +3.8 | +1.7 |
| 30% of wrong answers approved | +0.6 | -3.1 | -1.0 | +0.6 | |

Feedback in words did not help, and rules distilled from it and used at once hurt (95% interval -9.5 to -1.0). Only 3
corrections in 10 fixed the question they were written for. Even a user who hands over the right query gains under 4
points (interval +0.2 to +7.6), and that gain is gone when 3 in 10 wrong answers are approved by mistake.

The harness itself is tested end to end with a fake model, which returns gold SQL only when the needed rule is
present.

## Learning from corrections

Every `ask` is recorded as a numbered answer. Tell the system whether it was right:

```bash
py -3.12 -m uv run python -m app.cli good 12
```
```bash
py -3.12 -m uv run python -m app.cli wrong 12 "revenue excludes voided sales" --sql "SELECT ..."
```

A correction is distilled by the model into at most 3 general rules (not a copy of the question), stored as `draft`
items with provenance `feedback:<answer>`. A fixed query that runs is kept as a draft `example`. A correction never
edits an existing rule, so one bad correction cannot overwrite a good one. Drafts are retrieved immediately. Among
exact term matches, certified and reviewed items come before drafts; in the search that fills the other slots, status
only breaks ties between equal scores (rounded to two decimals), so a draft that matches the question better can still
rank above a reviewed rule. A draft cited by good answers to 2 different questions is promoted to `reviewed`;
only a person certifies. `review` lists the drafts with how many questions citing them were judged good or wrong, and
`approve ID`, `certify ID` and `reject ID` act on them (a rejected item is archived with its history, and it stays out
when the YAML is imported again; `seed --include-rejected` brings it back). Importing the YAML again never lowers a
status set in the store (certified > reviewed > draft), so a certification or a promotion survives a re-seed;
`seed --reset-status` takes the file's status instead. `python -m app.seed export` writes the
store back to `knowledge/<db>.yaml` for review in git.

### The learning curve

```bash
py -3.12 -m uv run python -m app.learn --json learn.json
```

This simulates users on BIRD. The eval split is cut again, by a hash of the question id, into a stream and a held-out
test half (43 and 33 on `financial`: the cut is by hash, so the halves are not equal; one test question is 3.0
points). Stream questions are answered one at a time in memory mode. A wrong answer is
corrected by a simulated user: a model that sees the gold query and its result and must explain the mistake in
business terms. Corrections that contain SQL are recorded but not learned from, so the gold query cannot leak into
the store. The correction then goes through the same distillation as a real user's. A right answer confirms the rules
it cited. Every `--checkpoint-every` stream questions (default 10) the test half is answered with the store as it
stands. The test half never feeds the store, so its accuracy across checkpoints is the learning curve. The report
shows it, the store's size by status, accuracy on the stream as it arrived, a schema-only reference on the same test
questions, and a paired test of the last checkpoint against the first.

`--start empty` begins with no rules, which shows how much the loop recovers on its own; the default begins from
`knowledge/<db>.yaml`. `--start shots` begins from the seed-split questions as examples, so it works for every
database and starts where the `fewshot` baseline stands. Other options: `--stream-fraction`, `--limit N`,
`--json FILE`, `--yes`.

**Write policies.** `--policy` sets what is stored after each stream question, so the same stream can be replayed
under each:

| Policy | What is written |
| --- | --- |
| `frozen` | Nothing, and no feedback is asked for. Its first and last checkpoints differ only by the model's own run-to-run variation: the noise floor for the others. |
| `raw` | The interaction as it happened: a confirmed answer as an example, a correction in the user's own words as a note on that question. No model distills anything. |
| `rules` | The correction distilled into up to 3 draft rules, usable at once. The default, and what the pilot ran. |
| `verified` | As `rules`, but the question is asked again with the new rules in the store, and they are kept only if the answer is now right. One more model call per correction. |
| `sql` | A user who answers with the right query: a confirmed answer is kept as an example, and a wrong one is replaced by the gold query as an example. No model writes anything. |
| `solved` | Every stream question joins the store as the seed examples did, with its evidence and gold query, whatever the answer was. Not a policy a product could have: the ceiling for a store of examples. |

`raw` is the bar for the other two: if distilled rules do not beat keeping the interactions as they are, the
distilling adds nothing. `--approve-wrong P` makes the simulated user careless: a wrong answer that ran is approved
with probability `P` instead of corrected. Which questions are approved depends only on the question id, so every
policy meets the same noise. Under `raw` an approved wrong query is stored as an example; under `rules` and
`verified` it can promote the drafts it cited.

The `--json` file of a run holds, for every stream and held-out question, the query written and the items shown and
cited, the items the run added to the store as they stood at the end (`learned_items`), and the calls and tokens of
the whole run (`summary.usage`).

`python -m app.policy_grid --db DB [--db DB ...] --out DIR --approve-wrong 0 0.3 --workers 3` runs the whole grid, one
`app.learn` run per database, policy and approval rate (`frozen` and `solved` once per database; `--policies` picks
some). It skips every run whose file in
`DIR` is already finished without a failed model call, so the same command given again after a crash or a lost
connection pays only for the runs that are missing. A cut-off file is moved to `DIR/earlier/` and that run starts over.

`python -m app.policy_report FILE [FILE ...]` reads the `--json` files of several runs, pools them over databases by
policy and approval rate, and compares each policy's last checkpoint with its own start, with `frozen` and with `raw`
on the same held-out questions. A full run on
`financial` is roughly 270 to 600 model calls; the exact range is printed before you confirm.

## Knowledge editor and setup chatbot

A page on your own computer for reading and fixing what the model is told about a database, and a chatbot that sets
that knowledge up with you instead of leaving you a form to fill in.

```bash
py -3.12 -m uv run python -m app.editor --demo --open       # a small made-up shop database, no model, no cost
py -3.12 -m uv run python -m app.editor --no-model --open   # the BIRD database in DB_ID, still without a model
py -3.12 -m uv run python -m app.editor --open              # the same with the configured model writing
```

`--db-file PATH` opens any SQLite file instead of a BIRD database, `--db-id` picks another BIRD database and `--port`
another port (8765 by default). The page is served on `127.0.0.1` only.

**What it does**

1. **Draft.** "Draft all tables" writes a first description of every table and column from its name, type, keys and
   a profile of its values (how many different values, how many empty, the most common ones, the range). Each
   description is a `glossary` item in the same store as every other rule, with a fixed id (`tbl:<db>/<table>`,
   `col:<db>/<table>.<column>`), so retrieval, versions, review status and the YAML file treat it like any other
   item. A draft has status `draft`.
2. **Interview.** Where the draft could not tell what a column means (an opaque name such as `A11`, bare codes such
   as `'A'`, `'B'`, `'C'`), it leaves a question for you. The chatbot asks them one at a time, quoting the stored
   values, and writes your answer into the description as a new version marked `reviewed`. An answer that also
   explains other columns of the table updates those too. "I don't know" or "Skip this one" leaves the description
   as it is. "Tell the chatbot about it" on any column puts that column next in line.
3. **Edit.** Every description can be edited in place; saving marks it `reviewed`. Approve, Certify, History and
   Remove work on descriptions and on the other rules alike, and "Other rules" lists the metrics, join paths,
   conventions, examples and value hints, which can be edited or added there. Under each column the page lists the
   rules that mention it.
4. **Export.** "Schema with descriptions (.sql)" is the CREATE TABLE text with each description as a comment, for
   any text-to-SQL prompt. "Knowledge file (.yaml)" is this project's format (`python -m app.cli seed --file` imports
   it). Both leave out unreviewed drafts unless you untick the box.

**Order of the questions.** Columns you raised yourself come first, then the ones the draft was least sure of
(`low` before `medium`), oldest first. A column gets at most 2 follow-up questions.

**With and without a model.** With a model, a draft is one call per table (the whole schema plus that table's
profile) and each answer is one call, which rewords the description and may ask a follow-up. For `financial` that is
8 calls to draft and one per answer. `--no-model` and `--demo` use no model: drafts come from rules over names, keys
and values, and an answer is recorded in your own words. Drafts are then plainer and nothing is reworded, but every
part of the page works, and nothing is sent anywhere. A model call that fails saves nothing, so the same answer can
be sent again. Drafting again keeps every description that is already there; "Redo untouched drafts" replaces only
drafts nobody has edited, approved or answered a question about.

**Honesty rule.** Descriptions written here are knowledge like any other. If a store is exported into the knowledge
file used for the comparison, the answers given to the chatbot must come from the same sources the rule above
allows, never from eval-split questions or their evidence.

Not built yet: the comparison this is for (text-to-SQL with no descriptions, with drafted ones and with
chat-refined ones), which needs a real model and a simulated owner who answers from BIRD's data dictionary.

## Tests

```bash
py -3.12 -m uv run pytest -q
```

No test reaches the internet or a paid API; the model is faked, the databases are tiny SQLite files built in a temp
folder, and the editor's server is tested on `127.0.0.1` with a free port.

## Limitations

- One database. The knowledge for `financial` is hand-written, so the result says how well good rules help, not how
  well they can be mined automatically.
- The seed split is only 30 questions, so the knowledge covers what those questions show plus what the schema, docs and
  data reveal. Eval questions touching other columns get less help.
- Retrieval is keyword-based unless the `embed` extra is installed.
- The result depends on the model and effort setting; numbers from one setting do not carry over to another.
- Gold SQL is trusted as is, including the few BIRD dev queries that are wrong or fail to run.
- Gold queries that fail to run count as wrong; the summary shows how many.

## Roadmap

1. **Retrieval MVP (built).** Typed store, hand-seeded for one database, term matching plus hybrid retrieval,
   generation and execution, the eval harness with a flat-RAG baseline, paired tests and per-kind ablation. Done when
   memory beats both baselines on `financial` with an interval that excludes zero.
2. **Learning from usage (built).** Corrections and verdicts on answers, distillation into draft rules, a review
   queue with promotion, and the simulated-user learning curve on BIRD with the evidence hidden. Done when the
   held-out accuracy rises with the number of interactions and ends above the starting point, with an interval that
   excludes zero. Closest prior work:
   [Cook et al. 2025](https://arxiv.org/abs/2511.10674).
3. **Bootstrapping and a graph.** Mine query logs and docs into draft rules; expand retrieval through
   term → metric → column → table → join path; ask a clarifying question when a term has several definitions. The
   schema editor is built (see [Knowledge editor and setup chatbot](#knowledge-editor-and-setup-chatbot)): table and
   column descriptions are drafted, edited on a page and settled by a setup chatbot that asks about ambiguous
   columns. Still open there: showing that chat-refined descriptions beat drafted ones on execution accuracy.
4. **Training the retriever.** Log (question, rules used, accepted) triples and fine-tune the embedder or a reranker
   on them. The business logic stays in the editable store; only finding it gets learned.
5. **Serving and cost-aware execution.** An MCP server for the store and the query tool; EXPLAIN-based cost checks
   with a budget, rewrites, and efficient patterns learned into memory. Done when BIRD's VES and the estimated cost
   improve without losing execution accuracy.

Also planned: using the result warnings to trigger a repair, a version of the learning loop that retries the corrected
question, and a writeup with the full ablation ladder (schema, flat RAG, typed memory, plus
graph, plus trained retriever).

## License

Copyright (c) 2026 Frederick Wang. All rights reserved. See [LICENSE](LICENSE).
