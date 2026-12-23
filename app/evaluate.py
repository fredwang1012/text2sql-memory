"""Execution-accuracy comparison on the EVAL split of a BIRD database, with the question's evidence hidden.

Modes: schema (schema only), docs (schema plus the closest data-dictionary chunks: the flat-RAG baseline), memory
(schema plus retrieved rules) and, with --oracle, the BIRD evidence handed to the model as a single rule. The oracle row
is an upper-bound reference, not a fair system: it reads eval evidence. Three more baselines run only when named in
--modes: alldocs (schema plus the whole data dictionary, no retrieval), fewshot (schema plus the closest seed-split
questions with their evidence and SQL) and docs+shots (doc chunks and those examples searched together). The last two
use the seed split raw, where memory uses it curated. Each pair of fair modes is compared with an exact McNemar test
and a bootstrap interval on the EX gap.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from app import bird
from app.config import settings
from app.docs import Docs, load_chunks
from app.embedder import get_embedder
from app.execute import Result as ExecResult
from app.execute import run, same_result
from app.fewshot import (ALL_DOCS, CHUNK_MODES, CORPUS_MODES, DOCS_SHOTS, FEWSHOT, SHOT_MODES, build_corpus,
                         load_shots)
from app.llm import LLM, Draft, LLMTransient, LLMUnavailable, effective_num_ctx, make_llm, unavailable_hint
from app.memory import KINDS, Item, Store
from app.pipeline import MODES, Result, answer
from app.retrieve import DEFAULT_K
from app.sanity import coverage, referenced_columns
from app.schema import introspect
from app.seed import knowledge_path, load_items
from app.stats import compare
from app.textindex import Index

ORACLE = "oracle"
DEFAULT_MODES = ("schema", "docs", "memory")  # alldocs, fewshot and docs+shots run only when asked for
# (A, B) pairs reported when both ran: does A beat B on the same questions
COMPARISONS = (("memory", "schema"), ("docs", "schema"), (ALL_DOCS, "schema"), (FEWSHOT, "schema"),
               (DOCS_SHOTS, "schema"), ("memory", "docs"), ("memory", ALL_DOCS), ("memory", FEWSHOT),
               ("memory", DOCS_SHOTS))
MAX_ROWS = 10**7  # effectively uncapped when scoring: a capped gold and prediction would compare different row subsets
MAX_FAILURES = 5  # consecutive per-question failures before the run is abandoned
NEAR_CTX = 0.95  # a prompt using this share of the context window may have been cut by the server


class TooManyFailures(RuntimeError):
    """MAX_FAILURES questions in a row failed; partial holds the mode's results so far."""

    def __init__(self, partial: dict):
        super().__init__(f"{MAX_FAILURES} questions in a row failed")
        self.partial = partial


class _OracleLLM:
    """Wraps an LLM so every call sees the question's evidence as one convention item. No store is involved."""

    def __init__(self, llm: LLM, db_id: str):
        self.llm, self.db_id = llm, db_id
        self.evidence = ""

    def _items(self) -> list[Item]:
        item = Item(id=ORACLE, db_id=self.db_id, kind="convention", title="BIRD evidence", body=self.evidence,
                    provenance="data")
        return [item] if self.evidence else []

    def generate(self, question: str, schema_text: str, items: list[Item]) -> Draft:
        return self.llm.generate(question, schema_text, self._items())

    def repair(self, question: str, schema_text: str, items: list[Item], sql: str, error: str) -> Draft:
        return self.llm.repair(question, schema_text, self._items(), sql, error)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _summary(rows: list[dict]) -> dict:
    """Rates are over the answered questions: a question whose model call failed (call_failed) says nothing about the
    mode, so it is counted in n_call_failed and left out of EX. ex_all counts it as wrong, as earlier versions did."""
    answered = [r for r in rows if not r.get("call_failed")]
    by_diff: dict[str, list[dict]] = defaultdict(list)
    for r in answered:
        by_diff[r["difficulty"] or "unknown"].append(r)
    correct = sum(r["correct"] for r in answered)
    return {
        "n": len(rows),
        "n_answered": len(answered),
        "n_call_failed": len(rows) - len(answered),
        "correct": correct,
        "n_gold_error": sum(r["gold_error"] is not None for r in rows),
        "n_truncated": sum(r["truncated"] for r in answered),
        "ex": _mean([r["correct"] for r in answered]),
        "ex_all": correct / len(rows) if rows else 0.0,
        "error_rate": _mean([r["error"] is not None for r in answered]),
        "mean_rules_used": _mean([len(r["items_used"]) for r in answered]),
        "n_warned": sum(bool(r.get("warnings")) for r in answered),
        # share of the gold query's (non-key) columns named somewhere in the items shown; None for modes without items
        "mean_coverage": _mean(cov) if (cov := [r["coverage"] for r in answered if r.get("coverage") is not None]) else None,
        "by_difficulty": {d: {"n": len(v), "ex": _mean([r["correct"] for r in v])} for d, v in sorted(by_diff.items())},
        # token counts from the backend (None when it reports none); near_context_limit: the prompt nearly filled the
        # context window, so the server may have cut it
        "prompt_tokens": sum(t) if (t := [r["prompt_tokens"] for r in rows if r.get("prompt_tokens")]) else None,
        "completion_tokens": sum(t) if (t := [r["completion_tokens"] for r in rows if r.get("completion_tokens")]) else None,
        "max_prompt_tokens": max(t) if (t := [r["prompt_tokens"] for r in rows if r.get("prompt_tokens")]) else None,
        "n_near_context_limit": sum(bool(r.get("near_context_limit")) for r in rows),
    }


def eval_questions(db_id: str, limit: int | None = None) -> list[bird.Question]:
    _, eval_qs = bird.split(bird.load_questions(db_id))
    eval_qs = sorted(eval_qs, key=lambda q: q.question_id)
    return eval_qs[:limit] if limit else eval_qs


def open_eval_store(db_id: str, tmp_dir: Path, embedder=None, exclude_kinds: tuple[str, ...] = ()) -> tuple[Store, str]:
    """A throwaway store seeded from knowledge/<db_id>.yaml, so a run is reproducible from the committed file and
    never touches the real store or its use counts. Items of the excluded kinds are left out (the ablation)."""
    store = Store(tmp_dir / "memory-eval.db", embedder=embedder)
    items = [i for i in load_items(knowledge_path(db_id)) if i.kind not in exclude_kinds]
    for item in items:
        store.upsert(item)
    note = f", without {', '.join(exclude_kinds)}" if exclude_kinds else ""
    return store, f"seeded from {knowledge_path(db_id)} ({len(items)} items{note})"


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10,
                             cwd=Path(__file__).resolve().parents[1])
    except (OSError, subprocess.SubprocessError):
        return None
    return (out.stdout.strip() or None) if out.returncode == 0 else None


def run_metadata(store: Store | None, db_id: str, docs: Docs | None = None, exclude_kinds: tuple[str, ...] = (),
                 shots: int | None = None) -> dict:
    """What the results depend on: the retrieval mode actually in use, the knowledge file, any ablation and the code.
    shots is the number of seed examples the fewshot and docs+shots baselines search, when either ran."""
    meta: dict = {"k": DEFAULT_K, "git_commit": _git_commit(), "excluded_kinds": list(exclude_kinds)}
    path = knowledge_path(db_id)
    meta["knowledge_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    meta["retrieval_mode"] = None
    if store is not None:
        items = store.list(db_id)
        meta["retrieval_mode"] = Index(items, [store.vector(i.id) for i in items], store.embedder).mode
    if docs is not None:
        meta["docs_chunks"] = len(docs.chunks)
        meta["docs_retrieval_mode"] = docs.index.mode
    if shots is not None:
        meta["shots"] = shots
    return meta


def score(res: Result, q: bird.Question, db_file: Path) -> tuple[bool, ExecResult, ExecResult]:
    """Whether the answer matches the gold result, plus both results, each run without the row cap."""
    gold = run(db_file, q.sql, max_rows=MAX_ROWS)
    pred = ExecResult(rows=res.rows, columns=res.columns, error=res.error)
    if res.truncated and res.sql:  # the pipeline's own row cap is lower; score the full result
        pred = run(db_file, res.sql, max_rows=MAX_ROWS)
    return same_result(pred, gold), pred, gold


def run_mode(mode: str, questions: list[bird.Question], db_id: str, llm: LLM, store: Store | None = None,
             db_file: Path | None = None, progress: Callable[[dict], None] | None = None,
             docs: Docs | None = None, done: dict[int, dict] | None = None) -> dict:
    """Run one mode over the questions. Only the question text reaches the pipeline, except in oracle mode.
    progress gets the partial results after every question; TooManyFailures is raised after MAX_FAILURES
    consecutive failures. A question whose model call failed (LLMTransient: rate limit, timeout, server error) is
    marked call_failed and left out of EX and of the paired tests. done maps question ids to rows already answered
    in an earlier run (--resume); those questions are not asked again."""
    db_file = db_file or bird.db_path(db_id)
    oracle = _OracleLLM(llm, db_id) if mode == ORACLE else None
    tables = introspect(db_file) if mode in CORPUS_MODES or mode == "memory" else []
    usage_log = getattr(llm, "usage_log", None)  # token counts per call, when the backend keeps them
    num_ctx = getattr(llm, "num_ctx", None)
    warned_ctx = False
    rows = []
    streak = 0
    for q in questions:
        if done and q.question_id in done:
            rows.append(done[q.question_id])
            continue
        call_failed = False
        first_call = len(usage_log) if usage_log is not None else 0
        try:
            if oracle:
                oracle.evidence = q.evidence
                res = answer(q.question, db_id, "schema", llm=oracle, db_file=db_file)
            else:
                res = answer(q.question, db_id, mode, llm=llm, store=store if mode == "memory" else None,
                             db_file=db_file, docs=docs)
            streak = 0
        except LLMUnavailable:
            raise  # no credentials at all: nothing else will work either
        except Exception as e:  # rate limit, overload, timeout: lose one question, not the run
            res = Result(error=f"{type(e).__name__}: {e}")
            call_failed = isinstance(e, LLMTransient)
            streak += 1
        correct, pred, gold = score(res, q, db_file)
        calls = usage_log[first_call:] if usage_log is not None else []
        prompts = [c["prompt_tokens"] for c in calls if c.get("prompt_tokens") is not None]
        completions = [c["completion_tokens"] for c in calls if c.get("completion_tokens") is not None]
        prompt_tokens = max(prompts) if prompts else None  # the larger of the first call and the repair
        near = bool(num_ctx and prompt_tokens and prompt_tokens >= NEAR_CTX * num_ctx)
        if near and not warned_ctx:
            warned_ctx = True
            print(f"Warning: question {q.question_id} in {mode} mode used {prompt_tokens} prompt tokens of a "
                  f"{num_ctx}-token context window, so the server may have cut it. Raise LLM_NUM_CTX "
                  "(or OLLAMA_CONTEXT_LENGTH) and run again.", file=sys.stderr, flush=True)
        rows.append({
            "question_id": q.question_id,
            "difficulty": q.difficulty,
            "correct": correct,
            "call_failed": call_failed,
            "error": res.error,
            "gold_error": gold.error,
            "truncated": pred.truncated or gold.truncated,
            "sql": res.sql,
            "items_used": res.items_used,
            "items_shown": [i.id for i in res.shown],
            "warnings": res.warnings,
            "coverage": coverage(referenced_columns(q.sql, tables), res.shown) if tables else None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": sum(completions) if completions else None,
            "near_context_limit": near,
        })
        partial = {"summary": _summary(rows), "questions": rows}
        if progress:
            progress(partial)
        if streak >= MAX_FAILURES:
            raise TooManyFailures(partial)
    return {"summary": _summary(rows), "questions": rows}


def comparisons(results: dict[str, dict]) -> dict[str, dict]:
    """Paired tests for every pair in COMPARISONS that ran, keyed "A vs B"."""
    return {f"{a} vs {b}": compare(results[a]["questions"], results[b]["questions"])
            for a, b in COMPARISONS if a in results and b in results}


def format_report(results: dict[str, dict]) -> str:
    labels = {mode: "oracle*" if mode == ORACLE else mode for mode in results}
    w = max([8, *(len(label) for label in labels.values())])
    lines = [f"{'mode':<{w}} {'n':>4} {'EX':>7} {'errors':>7} {'rules/q':>8} {'coverage':>9} {'warned':>7} {'failed':>7}"]
    for mode, r in results.items():
        s = r["summary"]
        label = labels[mode]
        rules = "n/a" if mode == ORACLE else f"{s['mean_rules_used']:.2f}"  # its one rule is not a store item
        cov = "n/a" if s.get("mean_coverage") is None else f"{s['mean_coverage']:.1%}"
        lines.append(f"{label:<{w}} {s['n']:>4} {s['ex']:>7.1%} {s['error_rate']:>7.1%} {rules:>8} {cov:>9} "
                     f"{s.get('n_warned', 0):>7} {s.get('n_call_failed', 0):>7}")
    gold_bad = max((r["summary"]["n_gold_error"] for r in results.values()), default=0)
    footer = f"Gold queries that failed to run (counted as wrong): {gold_bad} per mode."
    cut = max((r["summary"]["n_truncated"] for r in results.values()), default=0)
    if cut:
        footer += f"\nResults cut off by the row cap (counted as wrong): {cut} in the worst mode."
    diffs = sorted({d for r in results.values() for d in r["summary"]["by_difficulty"]})
    if diffs:
        lines.append("")
        lines.append(f"{'EX by difficulty':<18}" + "".join(f"{labels[m]:>{w + 1}}" for m in results))
        for d in diffs:
            cells = []
            for r in results.values():
                b = r["summary"]["by_difficulty"].get(d)
                cells.append(f"{b['ex']:>{w + 1}.1%}" if b else f"{'-':>{w + 1}}")
            lines.append(f"{d:<18}" + "".join(cells))
    tests = comparisons(results)
    if tests:
        lines.append("")
        tw = max([18, *(len(name) for name in tests)])
        lines.append(f"{'paired test':<{tw}} {'gap':>7} {'95% CI':>17} {'wins':>6} {'losses':>7} {'p':>7}")
        for name, t in tests.items():
            ci = f"[{t['ci95'][0]:+.1%}, {t['ci95'][1]:+.1%}]"
            lines.append(f"{name:<{tw}} {t['ex_diff']:>+7.1%} {ci:>17} {t['only_a']:>6} {t['only_b']:>7} "
                         f"{t['p_mcnemar']:>7.3f}")
        lines.append("wins/losses: questions only the first/second mode got right. p: exact McNemar, two-sided.")
    footer += ("\ncoverage: share of the gold query's columns (keys left out) named in the items shown. "
               "warned: queries that ran but returned no rows, an all-NULL column or mostly duplicate rows.")
    if any(r["summary"].get("n_call_failed") for r in results.values()):
        footer += ("\nfailed: questions whose model call failed (rate limit, timeout, server error). They are left out "
                   "of EX, the error rate and the paired tests; `--resume FILE` asks them again.")
    near = sum(r["summary"].get("n_near_context_limit", 0) for r in results.values())
    if near:
        footer += (f"\nWARNING: {near} prompt(s) used {NEAR_CTX:.0%} or more of the context window and may have been "
                   "cut by the server. Raise LLM_NUM_CTX (ollama provider) or OLLAMA_CONTEXT_LENGTH and run again.")
    tokens = [r["summary"].get("prompt_tokens") for r in results.values()]
    if any(tokens):
        largest = max(r["summary"].get("max_prompt_tokens") or 0 for r in results.values())
        out_tokens = sum(r["summary"].get("completion_tokens") or 0 for r in results.values())
        footer += (f"\ntokens: {sum(t or 0 for t in tokens)} prompt (largest prompt {largest}), {out_tokens} completion "
                   "over the questions above, first call plus any repair.")
    lines.append("\n" + footer)
    if ORACLE in results:
        lines.append("\n* oracle reads the BIRD evidence of the eval questions: an upper-bound reference, not a fair system.")
    return "\n".join(lines)


def _positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return n


# what a resumed run must share with the file it resumes; a difference would mix two setups in one result
_RESUME_KEYS = ("db_id", "provider", "model", "effort", "base_url", "num_ctx")
_RESUME_RUN_KEYS = ("git_commit", "knowledge_sha256", "excluded_kinds", "k")


def _resume_rows(path: Path, args, questions: list[bird.Question], modes: list[str]) -> tuple[dict, list[str]]:
    """The answered rows of an earlier --json file, by mode and question id, and the reasons it cannot be resumed
    (empty when it can). Rows whose call failed and questions not in this run are dropped, so they are asked again."""
    prev = json.loads(path.read_text(encoding="utf-8"))
    now = {"db_id": args.db, "provider": settings.llm_provider, "model": settings.llm_model,
           "effort": settings.llm_effort if settings.llm_provider == "anthropic" else None,
           "base_url": settings.llm_base_url if settings.llm_provider in ("openai", "ollama") else None,
           "num_ctx": effective_num_ctx()}
    knowledge = knowledge_path(args.db)
    now_run = {"git_commit": _git_commit(), "excluded_kinds": list(dict.fromkeys(args.exclude_kinds)), "k": DEFAULT_K,
               "knowledge_sha256": hashlib.sha256(knowledge.read_bytes()).hexdigest() if knowledge.exists() else None}
    prev_run = prev.get("run") or {}
    problems = [f"{k}: {prev.get(k)!r} in the file, {now[k]!r} now" for k in _RESUME_KEYS if prev.get(k) != now[k]]
    problems += [f"{k}: {prev_run.get(k)!r} in the file, {now_run[k]!r} now" for k in _RESUME_RUN_KEYS
                 if prev_run.get(k) != now_run[k]]
    wanted = {q.question_id for q in questions}
    done = {}
    for mode in modes:
        rows = (prev.get("results") or {}).get(mode, {}).get("questions", [])
        done[mode] = {r["question_id"]: r for r in rows if r["question_id"] in wanted and not r.get("call_failed")}
    return done, problems


def _write_json(path: Path, args, questions: list[bird.Question], modes: list[str], results: dict,
                meta: dict | None = None, aborted: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "db_id": args.db,
        "provider": settings.llm_provider,
        "model": settings.llm_model,
        "effort": settings.llm_effort if settings.llm_provider == "anthropic" else None,
        "base_url": settings.llm_base_url if settings.llm_provider in ("openai", "ollama") else None,
        "num_ctx": effective_num_ctx(),  # the context window in tokens, None when unknown (Anthropic: 1M)
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "modes_requested": modes,
        "oracle": args.oracle,
        "limit": args.limit,
        "questions_per_mode": len(questions),
        "eval_question_ids": [q.question_id for q in questions],
        "split_file": str(bird.split_path(args.db)),
        "run": meta,
        "aborted": aborted,
        "results": results,
        "comparisons": comparisons(results),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None, llm: LLM | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.evaluate", description=__doc__)
    p.add_argument("--db", default=settings.db_id)
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(DEFAULT_MODES),
                   help=f"default: {' '.join(DEFAULT_MODES)}")
    p.add_argument("--oracle", action="store_true", help="also run the evidence upper-bound reference")
    p.add_argument("--exclude-kinds", nargs="+", choices=KINDS, default=[], metavar="KIND",
                   help=f"ablation: leave these item kinds out of the memory store ({', '.join(KINDS)})")
    p.add_argument("--limit", type=_positive, default=None, help="only the first N eval questions")
    p.add_argument("--json", type=Path, default=None, help="write the summary and per-question detail here")
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    p.add_argument("--resume", type=Path, default=None, metavar="FILE",
                   help="reuse the answered questions of an earlier --json file from the same model, code and knowledge "
                        "and ask only the failed or missing ones; results go back to FILE unless --json is given")
    args = p.parse_args(argv)
    if args.resume and not args.json:
        args.json = args.resume

    if bird.data_missing(args.db):
        print(bird.MISSING_MESSAGE, file=sys.stderr)
        return 1
    questions = eval_questions(args.db, args.limit)
    if not questions:
        print(f"No eval questions for {args.db}. Run scripts/get_bird.py first.", file=sys.stderr)
        return 1
    modes = list(dict.fromkeys(args.modes)) + ([ORACLE] if args.oracle else [])
    exclude = tuple(dict.fromkeys(args.exclude_kinds))
    need_chunks = [m for m in modes if m in CHUNK_MODES]
    chunks = load_chunks(args.db) if need_chunks else []
    if need_chunks and not chunks:
        print(f"No data-dictionary files for {args.db} (database_description/*.csv), so {need_chunks[0]} mode cannot "
              f"run. Rerun scripts/get_bird.py or leave {' and '.join(need_chunks)} out of --modes.", file=sys.stderr)
        return 1
    need_shots = [m for m in modes if m in SHOT_MODES]
    shots = load_shots(args.db) if need_shots else []
    if need_shots and not shots:
        print(f"No seed-split questions for {args.db}, so {need_shots[0]} mode has no examples to show. "
              f"Leave {' and '.join(need_shots)} out of --modes.", file=sys.stderr)
        return 1
    done: dict[str, dict[int, dict]] = {}
    if args.resume:
        if not args.resume.exists():
            print(f"No file {args.resume} to resume.", file=sys.stderr)
            return 1
        done, problems = _resume_rows(args.resume, args, questions, modes)
        if problems:
            print(f"Cannot resume {args.resume}: it was made with a different setup.\n  " + "\n  ".join(problems),
                  file=sys.stderr)
            return 1
    calls = len(questions) * len(modes)
    if done:
        reused = sum(len(d) for d in done.values())
        calls -= reused
        print(f"Resuming {args.resume}: {reused} answered questions are kept, the rest are asked.")
    print(f"{len(questions)} questions x {len(modes)} modes ({', '.join(modes)}) = {calls} to {2 * calls} LLM calls "
          f"(one call each, a second when the SQL fails to run).")
    where = f"effort: {settings.llm_effort}" if settings.llm_provider == "anthropic" else f"at {settings.llm_base_url}"
    if settings.llm_provider != "anthropic":
        where += f", context window {effective_num_ctx() or 'set by the server (LLM_NUM_CTX unset)'}"
    print(f"Model: {settings.llm_model} via {settings.llm_provider}, {where}")
    if not args.yes and input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Cancelled.")
        return 1

    llm = llm or make_llm()
    results: dict[str, dict] = {}
    for m in modes:  # a resumed file keeps every mode's answered rows even if this run stops early
        if done.get(m):
            kept = [done[m][q.question_id] for q in questions if q.question_id in done[m]]
            results[m] = {"summary": _summary(kept), "questions": kept}
    store = None
    corpora: dict[str, Docs] = {}
    meta: dict = {}
    aborted = None
    status = 0
    mode = ""
    tmp = tempfile.TemporaryDirectory()

    def save() -> None:
        if args.json:
            _write_json(args.json, args, questions, modes, results, meta, aborted)

    def progress(partial: dict) -> None:
        results[mode] = partial
        save()  # a crash or Ctrl-C keeps everything finished so far

    try:
        if "memory" in modes:
            store, source = open_eval_store(args.db, Path(tmp.name), get_embedder(), exclude)
            print(f"Memory store for this run: {source}. The real store is not modified.")
        for m in modes:  # after the confirmation: embedding the chunks can take a while
            if m in CORPUS_MODES:
                corpora[m] = build_corpus(m, chunks, shots, get_embedder())
        if "docs" in corpora:
            docs = corpora["docs"]
            print(f"Docs baseline: {len(docs.chunks)} column descriptions ({docs.index.mode} retrieval).")
        if need_shots:
            print(f"Seed-example baselines ({', '.join(need_shots)}): {len(shots)} seed questions with their evidence "
                  f"and SQL ({corpora[need_shots[0]].index.mode} retrieval).")
        meta = run_metadata(store, args.db, corpora.get("docs"), exclude, len(shots) if need_shots else None)
        if need_chunks:
            meta.setdefault("docs_chunks", len(chunks))
        for mode in modes:
            print(f"Running {mode}...", flush=True)
            results[mode] = run_mode(mode, questions, args.db, llm, store, progress=progress,
                                     docs=corpora.get(mode), done=done.get(mode))
            save()
    except LLMUnavailable:
        print(unavailable_hint(), file=sys.stderr)
        return 1
    except TooManyFailures as e:
        results[mode] = e.partial
        aborted = f"{mode}: {e}"
        status = 1
        print(f"\nAborted: {aborted}. Partial results follow.", file=sys.stderr)
        save()
    finally:
        if store is not None:
            store.close()
        tmp.cleanup()

    print()
    print(format_report(results))
    if args.json:
        print(f"\nWrote {args.json}")
    return status


if __name__ == "__main__":
    sys.exit(main())
