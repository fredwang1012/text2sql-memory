"""Compare write policies from the result files of app.learn: python -m app.policy_report FILE [FILE ...]

Runs are pooled over databases by policy and by the careless user's approval rate. Each group is scored on its last
checkpoint, the held-out test questions answered with the store as the stream left it, and compared on the same
questions with its own start (fixed and broken), with the frozen policy and with the raw policy at the same rate.
Questions whose model call failed are left out, as in the eval.
"""
import argparse
import json
import sys
from pathlib import Path

from app.stats import compare

COUNTS = ("corrections", "rules_added", "rejected", "false_approvals")


def _load(paths: list[Path]) -> dict[tuple[str, float], dict]:
    groups: dict[tuple[str, float], dict] = {}
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        run, cps = data["run"], data.get("checkpoints") or []
        if len(cps) < 2:
            continue  # a run that stopped before its last checkpoint has nothing to compare
        g = groups.setdefault((run["policy"], float(run.get("approve_wrong") or 0.0)),
                              {"databases": [], "first": [], "last": [], **{c: 0 for c in COUNTS}})
        g["databases"].append(run["db_id"])
        g["first"] += cps[0]["questions"]
        g["last"] += cps[-1]["questions"]
        for c in COUNTS:
            g[c] += (data.get("summary") or {}).get(c, 0)
    return groups


def summarize(paths: list[Path]) -> list[dict]:
    """One row per (policy, approval rate), in the order frozen, raw, rules, verified, then by rate."""
    groups = _load(paths)
    order = {"frozen": 0, "raw": 1, "rules": 2, "verified": 3, "sql": 4, "solved": 5}
    frozen = next((g for (policy, _), g in sorted(groups.items()) if policy == "frozen"), None)
    rows = []
    for (policy, rate), g in sorted(groups.items(), key=lambda kv: (kv[0][1], order.get(kv[0][0], 9), kv[0][0])):
        answered = [r for r in g["last"] if not r.get("call_failed")]
        own = compare(g["last"], g["first"])
        raw = groups.get(("raw", rate))
        rows.append({
            "policy": policy, "approve_wrong": rate, "databases": sorted(g["databases"]),
            "n": len(answered), "call_failed": len(g["last"]) - len(answered),
            "start_correct": sum(r["correct"] for r in g["first"] if not r.get("call_failed")),
            "end_correct": sum(r["correct"] for r in answered),
            "fixed": own["only_a"], "broken": own["only_b"],
            # frozen takes no feedback, so one frozen run is the reference for every approval rate
            "vs_frozen": compare(g["last"], frozen["last"]) if frozen is not None and policy != "frozen" else None,
            "vs_raw": compare(g["last"], raw["last"]) if raw is not None and policy != "raw" else None,
            **{c: g[c] for c in COUNTS},
        })
    return rows


def _pair(t: dict | None) -> str:
    if t is None:
        return f"{'-':>24}"
    return f"{t['ex_diff']:>+7.1%} {t['only_a']:>3}/{t['only_b']:<3} p={t['p_mcnemar']:.3f}"


def format_report(rows: list[dict]) -> str:
    lines = [f"{'policy':<9} {'careless':>8} {'n':>5} {'start':>7} {'end':>7} {'fixed':>6} {'broken':>7} "
             f"{'vs frozen (gap, wins/losses)':>30} {'vs raw (gap, wins/losses)':>30} {'added':>6} {'dropped':>8}"]
    for r in rows:
        n = r["n"] or 1
        lines.append(f"{r['policy']:<9} {r['approve_wrong']:>8.0%} {r['n']:>5} {r['start_correct'] / n:>7.1%} "
                     f"{r['end_correct'] / n:>7.1%} {r['fixed']:>6} {r['broken']:>7} {_pair(r['vs_frozen']):>30} "
                     f"{_pair(r['vs_raw']):>30} {r['rules_added']:>6} {r['rejected']:>8}")
    dbs = sorted({d for r in rows for d in r["databases"]})
    lines.append(f"\nHeld-out test questions of {', '.join(dbs)}, pooled. start and end: share right at the first and "
                 "last checkpoint. fixed and broken: against the same policy's own start. wins/losses: questions only "
                 "this policy or only the other got right at the end; p is exact McNemar, two-sided. careless: share "
                 "of wrong stream answers the simulated user approved instead of correcting.")
    uneven = [f"{r['policy']} at {r['approve_wrong']:.0%}" for r in rows if r["databases"] != dbs]
    if uneven:
        lines.append(f"Not run on every database: {', '.join(uneven)}.")
    failed = sum(r["call_failed"] for r in rows)
    if failed:
        lines.append(f"Test questions left out because the model call failed: {failed}.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.policy_report", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path, help="--json files written by app.learn")
    args = p.parse_args(argv)
    rows = summarize(args.files)
    if not rows:
        print("No finished runs in those files.", file=sys.stderr)
        return 1
    print(format_report(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
