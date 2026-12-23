"""Simulated learning on BIRD: does the memory get better as users correct it?

The eval split is cut again, by a hash of the question id, into a stream and a held-out test half. The stream is
answered in memory mode, one question at a time. A wrong answer is corrected by a simulated user, a model that sees
the gold query but must explain the mistake in business terms without revealing SQL, and the correction is distilled
into draft rules exactly as a real user's would be (app.feedback). A right answer confirms the rules it cited.
Every --checkpoint-every stream questions, the test half is answered with the store as it stands. The test half never
feeds the store, so its accuracy over checkpoints is the learning curve. The evidence of every question stays hidden.

--policy sets what is written after each stream question:
  frozen    nothing. No feedback is asked for. Its first and last checkpoints differ only by the model's own
            run-to-run variation, which is the noise floor for the other policies.
  raw       the interaction as it happened: a confirmed answer as an example, a correction in the user's own words
            as a note on that question. No model distills anything.
  rules     the correction distilled into up to 3 draft rules, usable at once (the default).
  verified  as rules, but the question is asked again with the new rules in the store, and they are kept only if
            the answer is now right.
  sql       a user who answers with the right query: a confirmed answer is kept as an example, and a wrong one is
            replaced by the gold query as an example. No model writes anything.
  solved    every stream question joins the store as the seed examples did, with its evidence and gold query,
            whatever the answer was. Not a policy a product could have: the ceiling for a store of examples.
--approve-wrong P makes the simulated user careless: a wrong answer that ran is approved with probability P instead
of corrected. The same questions are approved under every policy, so policies can be compared on the same noise.
"""
import argparse
import json
import re
import sys
import tempfile
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from app import bird, feedback
from app.config import settings
from app.embedder import get_embedder
from app.evaluate import (MAX_FAILURES, TooManyFailures, _git_commit, _positive, eval_questions, open_eval_store,
                          run_mode, score)
from app.execute import Result as ExecResult
from app.fewshot import load_shots, shot
from app.llm import LLMUnavailable, effective_num_ctx, make_llm, unavailable_hint
from app.memory import Store
from app.pipeline import Result, answer
from app.schema import schema_text
from app.stats import compare

STREAM_SEED = 29  # differs from the seed/eval split's seed, so the two cuts are independent
NOISE_SEED = 31  # which stream questions a careless user approves; independent of both cuts
POLICIES = ("frozen", "raw", "rules", "verified", "sql", "solved")
PREVIEW_ROWS = 5

# SQL in a simulated correction would hand the answer to the store; such corrections are recorded but not learned from.
# The patterns look for SQL structure, not single words: "select ... from", "order by" and "group by" are ordinary
# English too ("select only the accounts from Prague", "in order by date", "a permanent order by the owner").
_ARTICLE = r"(?:the|an?|each|every|this|that|these|those|its|their|his|her|any|some|one|whom?|which)\b"
_CLAUSE = re.compile(
    r"\bjoin\s+\w+(\s+as\s+\w+)?\s+on\b"  # JOIN t ON, JOIN t AS x ON
    rf"|(?<!\bin )\b(?:group|order)\s+by\s+(?!{_ARTICLE})\w",  # GROUP BY key, ORDER BY key
    re.I)
_STATEMENT = re.compile(r"\bSELECT\b[\s\S]+?\bFROM\b")  # in capitals, which plain English never is
_SELECT = re.compile(r"\bselect\b", re.I)
_TABLE = re.compile(r"\b(?:from|join)\s+[`\"\[]?(\w+)", re.I)


def split_stream(questions: list[bird.Question], fraction: float = 0.5,
                 seed: int = STREAM_SEED) -> tuple[list[bird.Question], list[bird.Question]]:
    stream = [q for q in questions if bird._bucket(q.question_id, seed) < fraction]
    test = [q for q in questions if bird._bucket(q.question_id, seed) >= fraction]
    return stream, test


def carelessly_approved(question_id: int, rate: float) -> bool:
    """Whether a careless user would approve this question's answer even if it is wrong. Decided by a hash of the
    question id, so it does not depend on the policy, the order of the stream or the answer."""
    return rate > 0 and bird._bucket(question_id, NOISE_SEED) < rate


def reveals_sql(text: str, gold_sql: str) -> bool:
    """True when a correction carries SQL: the gold query itself, a JOIN, GROUP BY or ORDER BY clause, a SELECT ... FROM
    written in capitals, or a select followed by FROM or JOIN on one of the gold query's tables."""
    flat = " ".join(text.split())
    gold = " ".join(gold_sql.lower().split())
    if len(gold) > 20 and gold in flat.lower():
        return True
    if _CLAUSE.search(flat) or _STATEMENT.search(flat):
        return True
    select = _SELECT.search(flat)
    if select is None:
        return False
    tables = {t.lower() for t in _TABLE.findall(gold_sql)}
    return any(t.lower() in tables for t in _TABLE.findall(flat, select.end()))


def preview(result: ExecResult) -> str:
    if result.error:
        return f"(error: {result.error})"
    lines = [" | ".join(result.columns)] + [" | ".join(map(str, r)) for r in result.rows[:PREVIEW_ROWS]]
    if len(result.rows) > PREVIEW_ROWS:
        lines.append(f"... {len(result.rows)} rows in all")
    return "\n".join(lines) if result.rows else "(no rows)"


def store_counts(store: Store, db_id: str) -> dict[str, int]:
    counts = Counter(i.status for i in store.list(db_id))
    return {s: counts.get(s, 0) for s in ("draft", "reviewed", "certified")}


def checkpoint(after: int, test: list[bird.Question], db_id: str, llm, store: Store, db_file: Path) -> dict:
    """EX over the test questions whose model call worked; failed calls are counted and left out of the paired test."""
    out = run_mode("memory", test, db_id, llm, store, db_file)
    return {"after": after, "ex": out["summary"]["ex"], "call_failed": out["summary"]["n_call_failed"],
            "items": store_counts(store, db_id),
            "questions": [{k: r[k] for k in ("question_id", "correct", "call_failed", "sql", "items_shown", "items_used")}
                          for r in out["questions"]]}


def step(q: bird.Question, db_id: str, llm, learner, store: Store, db_file: Path, schema: str,
         policy: str = "rules", approve_wrong: float = 0.0) -> dict:
    """Answer one stream question, then write to the store what the policy allows. Returns what happened."""
    failed = False
    try:
        res = answer(q.question, db_id, "memory", llm=llm, store=store, db_file=db_file)
    except LLMUnavailable:
        raise
    except Exception as e:  # rate limit, overload, timeout: lose one question, not the run
        res, failed = Result(error=f"{type(e).__name__}: {e}"), True
    correct, pred, gold = score(res, q, db_file)
    event = {"question_id": q.question_id, "correct": correct, "error": res.error, "sql": res.sql,
             "items_shown": [i.id for i in res.shown], "items_used": res.items_used,
             "added": [], "rejected": [], "promoted": [], "correction": None, "revealed_sql": False,
             "false_approval": False, "feedback_error": None, "call_failed": failed}
    if failed or policy == "frozen":  # no answer to judge, or a store that takes no feedback
        return event
    if policy == "solved":  # the question itself joins the examples; there is no verdict
        if store.get(f"shot:{q.question_id}") is None:
            event["added"] = [store.add(replace(shot(q), status="reviewed")).id]
        return event
    record = feedback.record(store, db_id, q.question, "memory", res)
    # a careless user approves a wrong answer, but not one that failed to run
    event["false_approval"] = not correct and res.error is None and carelessly_approved(q.question_id, approve_wrong)
    try:
        if correct or event["false_approval"]:
            event["promoted"] = [i.id for i in feedback.mark_good(store, record.id)]
            if policy in ("raw", "sql") and (kept := feedback.keep_answer(store, record.id)) is not None:
                event["added"] = [kept.id]
        elif gold.error is None and policy == "sql":  # the user hands over the right query, with no explanation
            event["added"] = [i.id for i in feedback.mark_wrong(store, record.id, "", learner, db_file, q.sql)]
        elif gold.error is None:  # a broken gold query cannot be explained
            text = learner.correct(q.question, schema, res.sql, preview(pred), q.sql, preview(gold))
            event["correction"] = text
            if reveals_sql(text, q.sql):
                event["revealed_sql"] = True
                store.judge(record.id, "wrong", text)
            elif policy == "raw":
                if (kept := feedback.keep_correction(store, record.id, text)) is not None:
                    event["added"] = [kept.id]
            else:
                added = feedback.mark_wrong(store, record.id, text, learner, db_file)
                if policy == "verified" and added and not _fixes(q, db_id, llm, store, db_file):
                    for item in added:
                        store.archive(item.id)
                    event["rejected"] = [i.id for i in added]
                    added = []
                event["added"] = [i.id for i in added]
    except LLMUnavailable:
        raise
    except Exception as e:
        event["feedback_error"] = f"{type(e).__name__}: {e}"
    return event


def _fixes(q: bird.Question, db_id: str, llm, store: Store, db_file: Path) -> bool:
    """Ask the question again with the store as it now stands: is the answer right? A call that fails counts as no,
    so rules nobody could check are not kept."""
    try:
        return score(answer(q.question, db_id, "memory", llm=llm, store=store, db_file=db_file), q, db_file)[0]
    except LLMUnavailable:
        raise
    except Exception:
        return False


def usage_totals(*backends) -> dict | None:
    """Calls and tokens over the backends' usage logs, each backend once; None when none of them keeps a log."""
    logs = [log for b in {id(b): b for b in backends}.values() if (log := getattr(b, "usage_log", None)) is not None]
    if not logs:
        return None
    calls = [c for log in logs for c in log]
    return {"calls": len(calls), "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in calls),
            "completion_tokens": sum(c.get("completion_tokens") or 0 for c in calls)}


def learned_items(store: Store, db_id: str, initial: set[str]) -> list[dict]:
    """Everything in the store that the run put there: every item but those it started with (ids in initial)."""
    return [{"id": i.id, "kind": i.kind, "title": i.title, "terms": i.terms, "body": i.body, "sql": i.sql,
             "status": i.status, "provenance": i.provenance}
            for i in store.list(db_id) if i.id not in initial]


def run_loop(stream: list[bird.Question], test: list[bird.Question], db_id: str, llm, store: Store,
             learner=None, db_file: Path | None = None, every: int = 10, progress=None, policy: str = "rules",
             approve_wrong: float = 0.0) -> dict:
    """The whole simulation. progress gets the partial state after every step and checkpoint."""
    learner = learner or llm
    db_file = db_file or bird.db_path(db_id)
    schema = schema_text(db_file)
    state: dict = {"events": [], "checkpoints": [], "baseline_schema": None, "usage": None, "learned_items": []}

    initial = {i.id for i in store.list(db_id)}

    def emit():
        state["usage"] = usage_totals(llm, learner)
        state["learned_items"] = learned_items(store, db_id, initial)
        if progress:
            progress(state)

    state["baseline_schema"] = run_mode("schema", test, db_id, llm, None, db_file)["summary"]["ex"]
    state["checkpoints"].append(checkpoint(0, test, db_id, llm, store, db_file))
    emit()
    streak = 0
    for n, q in enumerate(stream, 1):
        event = step(q, db_id, llm, learner, store, db_file, schema, policy, approve_wrong)
        state["events"].append(event)
        streak = streak + 1 if event["call_failed"] or event["feedback_error"] else 0
        emit()
        if streak >= MAX_FAILURES:
            raise TooManyFailures(state)
        if n % every == 0 or n == len(stream):
            state["checkpoints"].append(checkpoint(n, test, db_id, llm, store, db_file))
            emit()
    return state


def summarize(state: dict) -> dict:
    events, cps = state["events"], state["checkpoints"]
    answered = [e for e in events if not e.get("call_failed")]
    out = {
        "stream_n": len(events),
        "stream_call_failed": len(events) - len(answered),
        "stream_ex": sum(e["correct"] for e in answered) / len(answered) if answered else 0.0,
        "corrections": sum(e["correction"] is not None for e in events),
        "revealed_sql": sum(e["revealed_sql"] for e in events),
        "rules_added": sum(len(e["added"]) for e in events),
        "rejected": sum(len(e.get("rejected", [])) for e in events),
        "false_approvals": sum(bool(e.get("false_approval")) for e in events),
        "usage": state.get("usage"),
        "promoted": sum(len(e["promoted"]) for e in events),
        "feedback_errors": sum(e["feedback_error"] is not None for e in events),
    }
    if len(cps) >= 2:
        out["held_out"] = compare(cps[-1]["questions"], cps[0]["questions"])
    return out


def format_report(state: dict) -> str:
    s = summarize(state)
    lines = [f"Stream: {s['stream_n']} questions, {s['stream_ex']:.1%} right as they came. "
             f"{s['corrections']} corrections ({s['revealed_sql']} not learned from: they revealed SQL), "
             f"{s['rules_added']} items added, {s['promoted']} promoted to reviewed.", ""]
    if s["rejected"]:
        lines.insert(1, f"{s['rejected']} distilled rules were dropped: they did not fix the question they came from.")
    if s["false_approvals"]:
        lines.insert(1, f"{s['false_approvals']} wrong answers were approved by the careless user.")
    lines.append(f"{'after':>5} {'test EX':>8} {'draft':>6} {'reviewed':>9} {'certified':>10} {'stream EX since last':>21}")
    prev = 0
    for cp in state["checkpoints"]:
        window = state["events"][prev:cp["after"]]
        win = f"{sum(e['correct'] for e in window) / len(window):.1%}" if window else "-"
        i = cp["items"]
        lines.append(f"{cp['after']:>5} {cp['ex']:>8.1%} {i['draft']:>6} {i['reviewed']:>9} {i['certified']:>10} {win:>21}")
        prev = cp["after"]
    if state.get("baseline_schema") is not None:
        lines.append(f"\nSchema only, on the same test questions: {state['baseline_schema']:.1%}")
    if "held_out" in s:
        t = s["held_out"]
        lines.append(f"Held-out change, last vs first checkpoint: {t['ex_diff']:+.1%} "
                     f"[{t['ci95'][0]:+.1%}, {t['ci95'][1]:+.1%}], {t['only_a']} gained, {t['only_b']} lost, "
                     f"McNemar p = {t['p_mcnemar']:.3f}")
    failed = s["stream_call_failed"] + sum(cp.get("call_failed", 0) for cp in state["checkpoints"])
    if failed:
        lines.append(f"Model calls that failed (left out of EX and the paired test, not learned from): {failed}")
    if s["feedback_errors"]:
        lines.append(f"Feedback steps that failed (the question still counts): {s['feedback_errors']}")
    if s.get("usage"):
        u = s["usage"]
        lines.append(f"Model calls: {u['calls']}, with {u['prompt_tokens']:,} prompt and {u['completion_tokens']:,} "
                     "completion tokens (answers, repairs, corrections and distilling together)")
    return "\n".join(lines)


def main(argv: list[str] | None = None, llm=None, learner=None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.learn", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=settings.db_id)
    p.add_argument("--start", choices=["seeded", "shots", "empty"], default="seeded",
                   help="seeded: begin from knowledge/<db>.yaml; shots: begin from the seed-split questions as "
                        "examples (works for every database); empty: begin with no rules")
    p.add_argument("--policy", choices=POLICIES, default="rules", help="what is written after each stream question")
    p.add_argument("--approve-wrong", type=float, default=0.0, metavar="P",
                   help="share of wrong stream answers a careless user approves instead of correcting (0 to 1)")
    p.add_argument("--stream-fraction", type=float, default=0.5, help="share of the eval split used as the stream")
    p.add_argument("--checkpoint-every", type=_positive, default=10, help="stream questions between test runs")
    p.add_argument("--limit", type=_positive, default=None, help="cap the stream and the test half at N each")
    p.add_argument("--json", type=Path, default=None)
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    args = p.parse_args(argv)
    if not 0 < args.stream_fraction < 1:
        p.error("--stream-fraction must be between 0 and 1")
    if not 0 <= args.approve_wrong <= 1:
        p.error("--approve-wrong must be between 0 and 1")

    if bird.data_missing(args.db):
        print(bird.MISSING_MESSAGE, file=sys.stderr)
        return 1
    stream, test = split_stream(eval_questions(args.db), args.stream_fraction)
    if args.limit:
        stream, test = stream[:args.limit], test[:args.limit]
    if not stream or not test:
        print("The stream or the test half is empty; change --stream-fraction.", file=sys.stderr)
        return 1
    n_cp = (len(stream) + args.checkpoint_every - 1) // args.checkpoint_every + 1
    low = len(stream) + len(test) * (n_cp + 1)
    print(f"Stream {len(stream)} questions, test {len(test)}, {n_cp} checkpoints plus a schema-only baseline: "
          f"{low} to about {2 * low + 2 * len(stream)} model calls (wrong answers add a correction and a distillation).")
    print(f"Model: {settings.llm_model} via {settings.llm_provider}")
    if not args.yes and input("Proceed? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Cancelled.")
        return 1

    llm = llm or make_llm()
    tmp = tempfile.TemporaryDirectory()
    meta = {"db_id": args.db, "start": args.start, "policy": args.policy, "approve_wrong": args.approve_wrong,
            "noise_seed": NOISE_SEED, "provider": settings.llm_provider, "model": settings.llm_model,
            "num_ctx": effective_num_ctx(),
            "stream_fraction": args.stream_fraction, "stream_seed": STREAM_SEED, "checkpoint_every": args.checkpoint_every,
            "stream_ids": [q.question_id for q in stream], "test_ids": [q.question_id for q in test],
            "git_commit": _git_commit(), "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    state: dict = {}
    aborted = None

    def save(partial: dict) -> None:
        state.update(partial)
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            payload = {"run": meta, "aborted": aborted, "summary": summarize(state) if "events" in state else None,
                       **state}
            args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    store = None
    status = 0
    try:
        if args.start == "seeded":
            store, source = open_eval_store(args.db, Path(tmp.name), get_embedder())
        elif args.start == "shots":
            store = Store(Path(tmp.name) / "memory-learn.db", embedder=get_embedder())
            shots = load_shots(args.db)
            for shot in shots:
                store.add(replace(shot, status="reviewed"))  # gold pairs, not drafts
            source = f"{len(shots)} seed-split questions as examples"
        else:
            store, source = Store(Path(tmp.name) / "memory-learn.db", embedder=get_embedder()), "empty"
        meta["store"] = source
        print(f"Store for this run: {source}. The real store is not modified.")
        run_loop(stream, test, args.db, llm, store, learner, every=args.checkpoint_every, progress=save,
                 policy=args.policy, approve_wrong=args.approve_wrong)
    except LLMUnavailable:
        print(unavailable_hint(), file=sys.stderr)
        return 1
    except TooManyFailures as e:
        aborted = str(e)
        status = 1
        print(f"\nAborted: {aborted}. Partial results follow.", file=sys.stderr)
        save(e.partial if "events" in e.partial else {})
    finally:
        if store is not None:
            store.close()
        tmp.cleanup()
    if "events" in state:
        print()
        print(format_report(state))
    if args.json:
        print(f"\nWrote {args.json}")
    return status


if __name__ == "__main__":
    sys.exit(main())
