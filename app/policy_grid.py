"""Run the write-policy grid, one app.learn run per database, policy and approval rate, and pick up where it stopped:

    python -m app.policy_grid --db formula_1 --db thrombosis_prediction --out results-policies --approve-wrong 0 0.3

frozen and solved run once per database, since they take no verdict; the other policies run at every rate. Each run
writes
OUT/<db>-<policy>-n<rate>.json and a .log beside it. A run whose file is already finished, with no failed model
call, is skipped, so the same command can be given again after a crash, a sleeping laptop or a lost connection and only the
missing runs are paid for. A file that was cut off, or that finished with failed calls, is moved to OUT/earlier/ and
the run starts again from its first question (a run cannot continue from the middle: its store lives in a temporary
folder). app.learn writes its file after every question, so a cut-off file still shows how far it got.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from app.learn import POLICIES


@dataclass(frozen=True)
class Run:
    db: str
    policy: str
    approve_wrong: float
    path: Path


NO_VERDICT = ("frozen", "solved")  # policies a careless user cannot change


def grid(dbs: list[str], rates: list[float], out: Path, policies: list[str] | None = None) -> list[Run]:
    """Per database: the policies without a verdict once, then every other policy at every rate, lowest rate first."""
    chosen = [p for p in POLICIES if p in (policies or POLICIES)]
    runs = []
    for db in dbs:
        settings = ([(p, 0.0) for p in chosen if p in NO_VERDICT]
                    + [(p, r) for r in sorted(set(rates)) for p in chosen if p not in NO_VERDICT])
        runs += [Run(db, p, r, Path(out) / f"{db}-{p}-n{round(r * 100):02d}.json") for p, r in settings]
    return runs


def _read(path: Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # missing, or caught in the middle of a write


def finished(path: Path) -> bool:
    """True when the run reached its last checkpoint and was not aborted."""
    data = _read(path)
    if not data or data.get("aborted"):
        return False
    cps = data.get("checkpoints") or []
    return len(cps) >= 2 and cps[-1]["after"] == len(data["run"]["stream_ids"])


def failed_calls(path: Path) -> int:
    data = _read(path) or {}
    return (sum(bool(e.get("call_failed")) for e in data.get("events") or [])
            + sum(cp.get("call_failed", 0) for cp in data.get("checkpoints") or []))


def _clean(path: Path) -> bool:
    return finished(path) and failed_calls(path) == 0


def _set_aside(path: Path) -> None:
    folder = path.parent / "earlier"
    folder.mkdir(exist_ok=True)
    n = 1
    while (folder / f"{path.stem}.{n}.json").exists():
        n += 1
    path.replace(folder / f"{path.stem}.{n}.json")


def main(argv: list[str] | None = None, command: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.policy_grid", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", action="append", required=True, help="a database; give the option once per database")
    p.add_argument("--out", type=Path, required=True, help="folder for the result files and logs")
    p.add_argument("--approve-wrong", type=float, nargs="+", default=[0.0], metavar="P",
                   help="approval rates of the careless user, for the policies that take a verdict")
    p.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES), help="default: all of them")
    p.add_argument("--start", choices=["seeded", "shots", "empty"], default="shots")
    p.add_argument("--checkpoint-every", type=int, default=1000,
                   help="stream questions between test runs; the default tests only at the start and the end")
    p.add_argument("--workers", type=int, default=1, help="runs at the same time")
    p.add_argument("--attempts", type=int, default=2, help="times one run is started before it is given up")
    args = p.parse_args(argv)
    if any(not 0 <= r <= 1 for r in args.approve_wrong):
        p.error("--approve-wrong must be between 0 and 1")
    command = command or [sys.executable, "-m", "app.learn"]
    args.out.mkdir(parents=True, exist_ok=True)
    runs = grid(args.db, args.approve_wrong, args.out, args.policies)
    todo = [r for r in runs if not _clean(r.path)]
    lock = threading.Lock()
    done = len(runs) - len(todo)

    def say(text: str) -> None:
        with lock:
            print(text, flush=True)

    for r in runs:
        if r not in todo:
            say(f"{r.path.name}: already finished, skipped")
    say(f"{len(todo)} of {len(runs)} runs to do, {args.workers} at a time.")

    def work(r: Run) -> bool:
        nonlocal done
        for attempt in range(1, args.attempts + 1):
            if r.path.exists():
                _set_aside(r.path)
            with r.path.with_suffix(".log").open("a", encoding="utf-8") as log:
                code = subprocess.run(
                    [*command, "--db", r.db, "--start", args.start, "--policy", r.policy,
                     "--approve-wrong", str(r.approve_wrong), "--checkpoint-every", str(args.checkpoint_every),
                     "--yes", "--json", str(r.path)],
                    stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"}).returncode
            if _clean(r.path):
                with lock:
                    done += 1
                say(f"{r.path.name}: finished ({done} of {len(runs)})")
                return True
            why = (f"finished with {failed_calls(r.path)} failed model calls" if finished(r.path)
                   else f"not finished, exit code {code}")
            say(f"{r.path.name}: {why} (attempt {attempt} of {args.attempts})")
        return False

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        ok = list(pool.map(work, todo))
    say(f"{done} of {len(runs)} runs finished." + ("" if all(ok) else " Give the same command again for the rest."))
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
