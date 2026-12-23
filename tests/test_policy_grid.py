import json
import sys

import pytest

from app import policy_grid


def _result(path, stream=3, events=3, last_after=3, checkpoints=2, aborted=None, event_failed=0, test_failed=0):
    """A learn.py --json file as it looks after `events` stream questions."""
    cps = [{"after": 0, "call_failed": 0, "questions": []} for _ in range(checkpoints - 1)]
    if checkpoints:
        cps.append({"after": last_after, "call_failed": test_failed, "questions": []})
    payload = {"run": {"stream_ids": list(range(stream))}, "aborted": aborted, "checkpoints": cps,
               "events": [{"call_failed": i < event_failed} for i in range(events)]}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_a_run_with_its_last_checkpoint_is_finished(tmp_path):
    assert policy_grid.finished(_result(tmp_path / "r.json"))


@pytest.mark.parametrize("kwargs", [
    {"events": 2, "checkpoints": 1, "last_after": 0},  # cut off in the stream
    {"checkpoints": 1, "last_after": 0},               # cut off during the last checkpoint
    {"aborted": "5 calls failed in a row"},
])
def test_a_cut_off_or_aborted_run_is_not_finished(tmp_path, kwargs):
    assert not policy_grid.finished(_result(tmp_path / "r.json", **kwargs))


def test_a_missing_or_half_written_file_is_not_finished(tmp_path):
    assert not policy_grid.finished(tmp_path / "none.json")
    broken = tmp_path / "broken.json"
    broken.write_text('{"run": {"stream_ids": [1, 2', encoding="utf-8")
    assert not policy_grid.finished(broken)


def test_failed_calls_are_counted_in_the_stream_and_in_the_checkpoints(tmp_path):
    assert policy_grid.failed_calls(_result(tmp_path / "ok.json")) == 0
    assert policy_grid.failed_calls(_result(tmp_path / "bad.json", event_failed=2, test_failed=1)) == 3


def test_the_grid_runs_frozen_and_solved_once_and_the_other_policies_at_every_rate(tmp_path):
    runs = policy_grid.grid(["a", "b"], [0.0, 0.3], tmp_path)
    assert len(runs) == 2 * (2 + 4 * 2)
    assert [(r.policy, r.approve_wrong) for r in runs if r.db == "a"] == [
        ("frozen", 0.0), ("solved", 0.0),
        ("raw", 0.0), ("rules", 0.0), ("verified", 0.0), ("sql", 0.0),
        ("raw", 0.3), ("rules", 0.3), ("verified", 0.3), ("sql", 0.3)]
    assert {r.path.name for r in runs if r.db == "b" and r.policy == "raw"} == {"b-raw-n00.json", "b-raw-n30.json"}


def test_the_grid_can_be_cut_down_to_some_policies(tmp_path):
    runs = policy_grid.grid(["a"], [0.3], tmp_path, policies=["frozen", "rules"])
    assert [(r.policy, r.approve_wrong) for r in runs] == [("frozen", 0.0), ("rules", 0.3)]
    runs = policy_grid.grid(["a"], [0.0, 0.3], tmp_path, policies=["sql", "solved"])
    assert [(r.policy, r.approve_wrong) for r in runs] == [("solved", 0.0), ("sql", 0.0), ("sql", 0.3)]


def _fake_learn(script_dir, body):
    """A stand-in for `python -m app.learn` that gets the same arguments."""
    script = script_dir / "fake_learn.py"
    script.write_text("import json, sys, pathlib\n"
                      "args = sys.argv[1:]\n"
                      "out = pathlib.Path(args[args.index('--json') + 1])\n"
                      "db, policy = args[args.index('--db') + 1], args[args.index('--policy') + 1]\n"
                      "calls = out.parent / 'calls.txt'\n"
                      "calls.open('a').write(f'{db} {policy} {args[args.index(\"--approve-wrong\") + 1]}\\n')\n"
                      + body, encoding="utf-8")
    return [sys.executable, str(script)]


GOOD = ("out.write_text(json.dumps({'run': {'stream_ids': [1]}, 'aborted': None, 'events': [{'call_failed': False}],"
        " 'checkpoints': [{'after': 0, 'call_failed': 0}, {'after': 1, 'call_failed': 0}]}))\n")


def test_finished_runs_are_skipped_and_the_rest_are_run(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    _result(out / "a-frozen-n00.json")
    _result(out / "a-raw-n00.json", events=1, checkpoints=1, last_after=0)  # cut off earlier
    status = policy_grid.main(["--db", "a", "--out", str(out), "--approve-wrong", "0", "--workers", "2",
                               "--policies", "frozen", "raw", "rules", "verified"],
                              command=_fake_learn(tmp_path, GOOD))
    assert status == 0
    ran = sorted((out / "calls.txt").read_text().split("\n")[:-1])
    assert ran == ["a raw 0.0", "a rules 0.0", "a verified 0.0"]
    assert all(policy_grid.finished(r.path)
               for r in policy_grid.grid(["a"], [0.0], out, policies=["frozen", "raw", "rules", "verified"]))
    assert (out / "a-raw-n00.log").exists()
    text = capsys.readouterr().out
    assert "a-frozen-n00.json" in text and "already finished" in text


def test_a_cut_off_file_is_kept_aside_before_the_run_starts_again(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    _result(out / "a-raw-n00.json", events=1, checkpoints=1, last_after=0)
    policy_grid.main(["--db", "a", "--out", str(out), "--approve-wrong", "0"], command=_fake_learn(tmp_path, GOOD))
    kept = list((out / "earlier").glob("a-raw-n00.*.json"))  # a subfolder, so a *.json glob of out never sees it
    assert len(kept) == 1 and len(json.loads(kept[0].read_text())["events"]) == 1


def test_a_run_that_keeps_failing_is_tried_a_set_number_of_times_and_reported(tmp_path, capsys):
    out = tmp_path / "out"
    status = policy_grid.main(["--db", "a", "--out", str(out), "--approve-wrong", "0", "--attempts", "2"],
                              command=_fake_learn(tmp_path, "sys.exit(1)\n"))
    assert status == 1
    assert (out / "calls.txt").read_text().count("a rules 0.0") == 2
    assert "not finished" in capsys.readouterr().out


def test_a_run_with_failed_calls_is_run_again(tmp_path):
    out = tmp_path / "out"
    flaky = ("first = not (out.parent / (out.stem + '.seen')).exists()\n"
             "(out.parent / (out.stem + '.seen')).write_text('x')\n"
             "out.write_text(json.dumps({'run': {'stream_ids': [1]}, 'aborted': None,"
             " 'events': [{'call_failed': first}],"
             " 'checkpoints': [{'after': 0, 'call_failed': 0}, {'after': 1, 'call_failed': 0}]}))\n")
    status = policy_grid.main(["--db", "a", "--out", str(out), "--approve-wrong", "0", "--attempts", "2"],
                              command=_fake_learn(tmp_path, flaky))
    assert status == 0
    assert (out / "calls.txt").read_text().count("a frozen 0.0") == 2
    assert policy_grid.failed_calls(out / "a-frozen-n00.json") == 0
