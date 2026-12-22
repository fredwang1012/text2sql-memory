import json

import pytest

from app import policy_report


def _run(path, db, policy, noise, first, last, failed=()):
    """A learn.py result file with two checkpoints; first and last map question id to correct."""
    def rows(d):
        return [{"question_id": q, "correct": c, "call_failed": q in failed} for q, c in d.items()]

    payload = {"run": {"db_id": db, "policy": policy, "approve_wrong": noise, "start": "shots"}, "aborted": None,
               "summary": {"rules_added": 2, "rejected": 1, "false_approvals": 0, "corrections": 3},
               "checkpoints": [{"after": 0, "questions": rows(first)}, {"after": 9, "questions": rows(last)}]}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture
def files(tmp_path):
    start_a = {1: True, 2: False, 3: False, 4: True}
    start_b = {11: False, 12: False}
    return [
        _run(tmp_path / "a-frozen.json", "a", "frozen", 0.0, start_a, {1: True, 2: False, 3: False, 4: True}),
        _run(tmp_path / "b-frozen.json", "b", "frozen", 0.0, start_b, {11: False, 12: False}),
        _run(tmp_path / "a-raw.json", "a", "raw", 0.0, start_a, {1: True, 2: True, 3: False, 4: True}),
        _run(tmp_path / "b-raw.json", "b", "raw", 0.0, start_b, {11: True, 12: False}),
        _run(tmp_path / "a-rules.json", "a", "rules", 0.0, start_a, {1: False, 2: True, 3: True, 4: True}),
        _run(tmp_path / "b-rules.json", "b", "rules", 0.0, start_b, {11: True, 12: True}),
        _run(tmp_path / "a-rules-n.json", "a", "rules", 0.3, start_a, {1: False, 2: False, 3: False, 4: True}),
    ]


def test_runs_are_pooled_over_databases_by_policy_and_noise(files):
    table = {(g["policy"], g["approve_wrong"]): g for g in policy_report.summarize(files)}
    assert set(table) == {("frozen", 0.0), ("raw", 0.0), ("rules", 0.0), ("rules", 0.3)}
    rules = table[("rules", 0.0)]
    assert rules["databases"] == ["a", "b"] and rules["n"] == 6
    assert rules["start_correct"] == 2 and rules["end_correct"] == 5
    assert (rules["fixed"], rules["broken"]) == (4, 1)  # against its own start: 2, 3, 11, 12 gained and 1 lost
    assert rules["rules_added"] == 4 and rules["rejected"] == 2


def test_each_policy_is_compared_with_frozen_and_raw_at_the_same_noise(files):
    table = {(g["policy"], g["approve_wrong"]): g for g in policy_report.summarize(files)}
    rules = table[("rules", 0.0)]
    assert (rules["vs_frozen"]["only_a"], rules["vs_frozen"]["only_b"]) == (4, 1)
    assert (rules["vs_raw"]["only_a"], rules["vs_raw"]["only_b"]) == (2, 1)  # 3 and 12 against 1
    assert table[("raw", 0.0)]["vs_raw"] is None and table[("frozen", 0.0)]["vs_frozen"] is None
    noisy = table[("rules", 0.3)]
    assert noisy["vs_raw"] is None  # no raw run with that noise
    assert noisy["vs_frozen"]["n"] == 4  # frozen takes no feedback, so its one run serves every noise level


def test_failed_calls_are_left_out_of_the_counts(tmp_path):
    start = {1: True, 2: False}
    files = [_run(tmp_path / "f.json", "a", "frozen", 0.0, start, start),
             _run(tmp_path / "r.json", "a", "raw", 0.0, start, {1: True, 2: True}, failed={2})]
    raw = next(g for g in policy_report.summarize(files) if g["policy"] == "raw")
    assert raw["n"] == 1 and raw["end_correct"] == 1 and raw["call_failed"] == 1


def test_report_names_every_group_and_the_command_prints_it(files, capsys):
    assert policy_report.main([str(f) for f in files]) == 0
    shown = capsys.readouterr().out
    for word in ("frozen", "raw", "rules", "30%", "fixed", "broken", "vs raw"):
        assert word in shown
