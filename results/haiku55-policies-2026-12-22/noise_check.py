"""Extra checks on the write-policy pilot: uv run python results/haiku55-policies-2026-12-22/noise_check.py

1. Run-to-run noise. Every run answers the held-out questions once before its stream starts, with the same store
   (the seed examples). With frozen's last checkpoint that makes 8 answers per question under one condition. Each
   policy's end result is compared with the mean of those 8, question by question, with a bootstrap over questions.
2. Stream accuracy against frozen on the same stream questions.
3. How much the stream could teach at all: held-out questions whose hidden BIRD evidence shares a clause with a
   stream question's evidence and with no seed example's. Clauses are split on ";" and matched when equal or when
   their word sets overlap by 60% or more, so this is a rough count. Needs the BIRD data (scripts/get_bird.py).
"""
import collections
import glob
import itertools
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))

from app.stats import compare  # noqa: E402

runs = {}
for f in sorted(glob.glob(str(HERE / "*-n??.json"))):
    j = json.loads(Path(f).read_text(encoding="utf-8"))
    runs[(j["run"]["db_id"], j["run"]["policy"], j["run"]["approve_wrong"])] = j
dbs = sorted({k[0] for k in runs})
ORDER = ["raw", "rules", "verified", "sql", "solved"]
CONDS = sorted({(p, r) for _, p, r in runs if p != "frozen"}, key=lambda c: (c[1], ORDER.index(c[0])))

base = collections.defaultdict(list)
for (db, policy, _), j in runs.items():
    for cp in [j["checkpoints"][0]] + ([j["checkpoints"][-1]] if policy == "frozen" else []):
        for q in cp["questions"]:
            base[(db, q["question_id"])].append(q["correct"])
keys = sorted(base)
n, reps = len(keys), len(base[keys[0]])
mean = {k: sum(v) / len(v) for k, v in base.items()}
columns = [[base[k][i] for k in keys] for i in range(reps)]
flips = [sum(a != b for a, b in zip(x, y)) for x, y in itertools.combinations(columns, 2)]
gaps = [abs(sum(x) - sum(y)) / n for x, y in itertools.combinations(columns, 2)]
print(f"1. {n} held-out questions, {reps} answers each with the seed-examples store: {sum(mean.values()) / n:.1%} right.")
print(f"   Two identical runs differ on {sum(flips) / len(flips):.1f} questions on average ({min(flips)} to {max(flips)}), "
      f"and by {sum(gaps) / len(gaps):.1%} in accuracy (at most {max(gaps):.1%}).")
print(f"   {sum(1 for v in mean.values() if v in (0, 1))} questions got the same result in all {reps} answers.")


def ends(policy, rate):
    return {(db, q["question_id"]): q["correct"] for db in dbs
            for q in runs[(db, policy, rate)]["checkpoints"][-1]["questions"]}


def boot(diffs, rng):
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(10000))
    return means[250], means[9750]


rng = random.Random(0)
print(f"\n   {'policy':<9}{'careless':>9}{'end':>7}{'change':>8}  {'95% interval':<16}" + "".join(f"{d[:12]:>14}" for d in dbs)
      + "  lost / won among the questions that never varied")
for policy, rate in CONDS:
    end = ends(policy, rate)
    d = [end[k] - mean[k] for k in keys]
    lo, hi = boot(d, rng)
    per_db = [sum(end[k] - mean[k] for k in keys if k[0] == db) / sum(1 for k in keys if k[0] == db) for db in dbs]
    lost = sum(1 for k in keys if mean[k] == 1 and not end[k])
    won = sum(1 for k in keys if mean[k] == 0 and end[k])
    print(f"   {policy:<9}{rate:>9.0%}{sum(end.values()) / n:>7.1%}{sum(d) / n:>+8.1%}  [{lo:+.1%}, {hi:+.1%}]".ljust(52)
          + "".join(f"{v:>+14.1%}" for v in per_db) + f"  {lost} / {won}")

print("\n2. Stream questions, policy against frozen on the same questions (all, then the second half of each stream)")
for policy, rate in CONDS:
    parts = []
    for second in (False, True):
        a, b = [], []
        for db in dbs:
            ea, eb = runs[(db, policy, rate)]["events"], runs[(db, "frozen", 0.0)]["events"]
            start = len(ea) // 2 if second else 0
            a, b = a + ea[start:], b + eb[start:]
        t = compare(a, b)
        parts.append(f"n {t['n']:>3} {sum(e['correct'] for e in a) / len(a):.1%} vs {sum(e['correct'] for e in b) / len(b):.1%} "
                     f"({t['only_a']}/{t['only_b']}, p={t['p_mcnemar']:.2f})")
    print(f"   {policy:<9}{rate:>5.0%}  " + "   second half: ".join(parts))

try:
    from app.evaluate import eval_questions
    from app.fewshot import load_shots
    from app.learn import split_stream

    def clauses(evidence):
        found = (re.sub(r"\s+", " ", c.strip().lower()).strip(" .") for c in re.split(r"[;\n]", evidence or ""))
        return {c for c in found if len(c) > 3}

    def words(c):
        return set(re.findall(r"[a-z0-9_]+", c))

    def known(c, pool):
        return any(c == p or len(words(c) & words(p)) / max(1, len(words(c) | words(p))) >= 0.6 for p in pool)

    teachable = set()
    for db in dbs:
        stream, test = split_stream(eval_questions(db), 0.5)
        seed = set().union(*[clauses(s.body.removeprefix("Hint: ")) for s in load_shots(db)])
        streamed = set().union(*[clauses(q.evidence) for q in stream])
        teachable |= {(db, q.question_id) for q in test
                      if any(known(c, streamed) and not known(c, seed) for c in clauses(q.evidence))}
    print(f"\n3. Held-out questions with an evidence clause that a stream question shares and no seed example has: "
          f"{len(teachable)} of {n} (" + ", ".join(f"{db} {sum(1 for k in teachable if k[0] == db)}" for db in dbs) + ")")
    for policy, rate in CONDS:
        end = ends(policy, rate)
        inside = [end[k] - mean[k] for k in keys if k in teachable]
        outside = [end[k] - mean[k] for k in keys if k not in teachable]
        print(f"   {policy:<9}{rate:>5.0%}  change on those {len(inside)}: {sum(inside) / len(inside):+.1%}   "
              f"on the other {len(outside)}: {sum(outside) / len(outside):+.1%}")
except Exception as e:  # the BIRD data is not in the repository
    print(f"\n3. Skipped, the BIRD data could not be read: {e}")
