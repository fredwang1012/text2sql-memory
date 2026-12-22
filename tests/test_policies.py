"""Write policies of the learning loop: what, if anything, is stored after each stream question."""
import json

import pytest

from app import bird, evaluate, feedback, fewshot, learn
from app.llm import Draft, ProposedRule
from app.memory import Store
from app.pipeline import Result
from tests.test_evaluate import GOLD, WRONG, world  # noqa: F401  (world is a fixture)
from tests.test_learn import RULE_BODY, Model, User

TELLING = "Total revenue is the sum of sale.amount over every sale."


class UselessUser(User):
    """Distills a rule that does not help the model with the question it came from."""

    def distill(self, question, schema_text, sql, correction, items):
        self.distilled += 1
        return [ProposedRule(kind="convention", title="Be careful", terms=[], body="Read the question twice.", sql=None)]


def _run(tmp_path, *args, llm=None, user=None):
    out = tmp_path / "learn.json"
    user = user or User()
    code = learn.main(["--db", "shop", "--start", "empty", "--checkpoint-every", "100", "--yes", "--json", str(out),
                       *args], llm=llm or Model(), learner=user)
    assert code == 0
    return json.loads(out.read_text(encoding="utf-8")), user


@pytest.fixture
def answered(tmp_path):
    with Store(tmp_path / "m.db") as store:
        res = Result(sql="SELECT COUNT(*) FROM sale", items_used=[])
        yield store, feedback.record(store, "shop", "How many sales are there?", "memory", res)


def test_keep_answer_stores_a_confirmed_answer_as_a_draft_example(answered):
    store, record = answered
    feedback.mark_good(store, record.id)
    item = feedback.keep_answer(store, record.id)
    assert (item.kind, item.title, item.sql, item.status) == ("example", "How many sales are there?",
                                                              "SELECT COUNT(*) FROM sale", "draft")
    assert item.provenance == f"feedback:{record.id}" and store.get(item.id) == item
    assert feedback.keep_answer(store, record.id) is None  # the same question is not kept twice


def test_keep_answer_refuses_an_answer_nobody_confirmed(answered):
    store, record = answered
    with pytest.raises(ValueError):
        feedback.keep_answer(store, record.id)


def test_keep_correction_stores_the_users_words_as_they_are(answered):
    store, record = answered
    item = feedback.keep_correction(store, record.id, "  Voided sales do not count.  ")
    assert (item.kind, item.title, item.sql, item.status) == ("convention", "How many sales are there?", None, "draft")
    assert "Voided sales do not count." in item.body
    judged = store.answer(record.id)
    assert (judged.verdict, judged.correction, judged.distilled) == ("wrong", "Voided sales do not count.", [item.id])
    with pytest.raises(ValueError):
        feedback.keep_correction(store, record.id, "again")


def test_frozen_policy_asks_for_no_feedback_and_stores_nothing(world, tmp_path):
    data, user = _run(tmp_path, "--policy", "frozen")
    assert user.corrected == [] and user.distilled == 0
    assert data["run"]["policy"] == "frozen"
    assert all(not e["added"] for e in data["events"])
    assert data["checkpoints"][-1]["items"] == {"draft": 0, "reviewed": 0, "certified": 0}
    assert data["checkpoints"][-1]["ex"] == data["checkpoints"][0]["ex"] < 1.0


def test_raw_policy_keeps_answers_and_corrections_without_distilling(world, tmp_path):
    data, user = _run(tmp_path, "--policy", "raw", user=User(TELLING))
    assert user.distilled == 0 and user.corrected
    right = [e for e in data["events"] if e["correct"]]
    wrong = [e for e in data["events"] if not e["correct"]]
    assert right and wrong
    assert all(len(e["added"]) == 1 for e in right + wrong)  # one stored episode per judged question
    assert data["summary"]["rules_added"] == len(data["events"])
    assert data["checkpoints"][-1]["ex"] == 1.0 > data["checkpoints"][0]["ex"]  # the kept corrections carry over


def test_rules_is_the_default_policy(world, tmp_path):
    data, user = _run(tmp_path)
    assert data["run"]["policy"] == "rules" and user.distilled > 0
    assert data["summary"]["rules_added"] == 1 and data["summary"]["rejected"] == 0


def test_verified_policy_keeps_a_rule_that_fixes_its_own_question(world, tmp_path):
    data, _ = _run(tmp_path, "--policy", "verified")
    assert data["summary"]["rules_added"] == 1 and data["summary"]["rejected"] == 0
    assert data["checkpoints"][-1]["ex"] == 1.0


def test_verified_policy_drops_rules_that_do_not_fix_their_own_question(world, tmp_path):
    data, user = _run(tmp_path, "--policy", "verified", user=UselessUser())
    assert user.distilled > 0
    assert data["summary"]["rules_added"] == 0 and data["summary"]["rejected"] == user.distilled
    assert all(e["rejected"] and not e["added"] for e in data["events"] if e["correction"])
    assert data["checkpoints"][-1]["items"] == {"draft": 0, "reviewed": 0, "certified": 0}
    kept, _ = _run(tmp_path, "--policy", "rules", user=UselessUser())
    assert kept["summary"]["rules_added"] == 1  # the same rule stays when nothing checks it


def test_careless_approvals_replace_corrections_and_raw_keeps_the_wrong_query(world, tmp_path):
    data, user = _run(tmp_path, "--policy", "raw", "--approve-wrong", "1")
    wrong = [e for e in data["events"] if not e["correct"]]
    assert wrong and user.corrected == []
    assert all(e["false_approval"] and len(e["added"]) == 1 for e in wrong)
    assert data["summary"]["false_approvals"] == len(wrong)
    assert data["run"]["approve_wrong"] == 1.0
    none, _ = _run(tmp_path, "--policy", "raw")
    assert none["summary"]["false_approvals"] == 0


def test_careless_approvals_fall_on_the_same_questions_whatever_the_policy(world, tmp_path):
    def approved(policy):
        data, _ = _run(tmp_path, "--policy", policy, "--approve-wrong", "0.5")
        return {e["question_id"] for e in data["events"] if e["false_approval"]}

    stream_ids = set(_run(tmp_path, "--policy", "frozen")[0]["run"]["stream_ids"])
    chosen = {i for i in stream_ids if learn.carelessly_approved(i, 0.5)}
    assert chosen and chosen != stream_ids
    assert approved("raw") <= chosen and approved("rules") <= chosen  # only wrong answers can be approved by mistake


def test_start_shots_seeds_the_store_with_the_seed_split_examples(world, tmp_path):
    out = tmp_path / "learn.json"
    assert learn.main(["--db", "shop", "--start", "shots", "--policy", "frozen", "--checkpoint-every", "100", "--yes",
                       "--json", str(out)], llm=Model(), learner=User()) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    seed_n = len(bird.split(bird.load_questions("shop"))[0])
    assert data["checkpoints"][0]["items"] == {"draft": 0, "reviewed": seed_n, "certified": 0}
    assert "seed" in data["run"]["store"]


def test_approve_wrong_must_be_a_share(world):
    with pytest.raises(SystemExit):
        learn.main(["--db", "shop", "--approve-wrong", "1.5", "--yes"], llm=Model(), learner=User())


class Copier(Model):
    """Writes the revenue query right only when an example shown already holds the right query."""

    def generate(self, question, schema_text, items):
        self.seen.append(question)
        shown = any(i.kind == "example" and i.sql == GOLD["total revenue"] for i in items)
        sql = GOLD["number of sales"] if "total revenue" not in question else GOLD["total revenue"] if shown else WRONG
        return Draft(sql=sql, items_used=[i.id for i in items], assumptions="")


def test_sql_policy_keeps_the_right_query_for_a_wrong_answer_and_calls_no_model(world, tmp_path):
    data, user = _run(tmp_path, "--policy", "sql", llm=Copier())
    assert user.corrected == [] and user.distilled == 0  # the user hands over the query; nobody writes prose
    assert [e for e in data["events"] if not e["correct"]]
    assert all(len(e["added"]) <= 1 for e in data["events"]) and data["summary"]["rules_added"] >= 2
    items = data["checkpoints"][-1]["items"]  # drafts, some promoted since by good answers that cited them
    assert items["draft"] + items["reviewed"] == data["summary"]["rules_added"]
    assert data["checkpoints"][-1]["ex"] == 1.0 > data["checkpoints"][0]["ex"]


def test_sql_policy_with_a_careless_user_keeps_the_wrong_query_instead(world, tmp_path):
    data, _ = _run(tmp_path, "--policy", "sql", "--approve-wrong", "1", llm=Copier())
    wrong = [e for e in data["events"] if not e["correct"]]
    assert wrong and data["summary"]["false_approvals"] == len(wrong)
    assert data["checkpoints"][-1]["ex"] == data["checkpoints"][0]["ex"] < 1.0  # no right query ever reached the store


def test_solved_policy_adds_every_stream_question_as_a_seed_style_example(world, tmp_path):
    data, user = _run(tmp_path, "--policy", "solved", "--approve-wrong", "1", llm=Copier())
    assert user.corrected == [] and user.distilled == 0
    assert [e["added"] for e in data["events"]] == [[f"shot:{i}"] for i in data["run"]["stream_ids"]]
    assert data["checkpoints"][-1]["items"] == {"draft": 0, "reviewed": len(data["events"]), "certified": 0}
    assert data["summary"]["false_approvals"] == 0  # there is no verdict to get wrong
    assert data["checkpoints"][-1]["ex"] == 1.0 > data["checkpoints"][0]["ex"]


def test_a_solved_example_looks_like_a_seed_example(world):
    q = evaluate.eval_questions("shop")[0]
    item = fewshot.shot(q)
    assert (item.id, item.kind, item.title, item.sql) == (f"shot:{q.question_id}", "example", q.question, q.sql)
    assert item.body == f"Hint: {q.evidence}"
    assert fewshot.load_shots("shop")[0] == fewshot.shot(sorted(bird.split(bird.load_questions("shop"))[0],
                                                               key=lambda s: s.question_id)[0])


class Metered(Model):
    """A model that reports token counts the way the real backends do."""

    def __init__(self):
        super().__init__()
        self.usage_log = []

    def generate(self, question, schema_text, items):
        self.usage_log.append({"prompt_tokens": 100, "completion_tokens": 7})
        return super().generate(question, schema_text, items)


def test_the_result_file_says_what_every_held_out_question_was_shown(world, tmp_path):
    data, _ = _run(tmp_path, "--policy", "raw", user=User(TELLING))
    first, last = data["checkpoints"][0]["questions"], data["checkpoints"][-1]["questions"]
    assert all(q["items_shown"] == [] and q["sql"] for q in first)  # the store was empty
    learned = {i for e in data["events"] for i in e["added"]}
    assert any(set(q["items_shown"]) & learned for q in last)
    assert all(set(q["items_used"]) <= set(q["items_shown"]) for q in last)


def test_the_result_file_says_what_every_stream_question_was_shown_and_answered(world, tmp_path):
    data, _ = _run(tmp_path, "--policy", "raw", user=User(TELLING))
    assert all(isinstance(e["items_shown"], list) and e["sql"] for e in data["events"])
    assert any(e["items_shown"] for e in data["events"][1:])


def test_the_result_file_holds_the_items_the_run_learned(world, tmp_path):
    data, _ = _run(tmp_path, "--start", "shots", "--policy", "raw", user=User(TELLING))
    items = {i["id"]: i for i in data["learned_items"]}
    assert set(items) == {i for e in data["events"] for i in e["added"]}  # the seed examples are not repeated here
    note = next(i for i in items.values() if i["kind"] == "convention")
    assert TELLING in note["body"] and note["title"].startswith("What is the")
    assert note["status"] in ("draft", "reviewed")  # as it stood at the end: good answers citing it promote it
    assert {"id", "kind", "title", "terms", "body", "sql", "status", "provenance"} <= set(note)


def test_the_result_file_counts_every_model_call_and_its_tokens(world, tmp_path):
    llm = Metered()
    data, _ = _run(tmp_path, "--policy", "frozen", llm=llm)
    usage = data["summary"]["usage"]
    assert usage == {"calls": len(llm.usage_log), "prompt_tokens": 100 * len(llm.usage_log),
                     "completion_tokens": 7 * len(llm.usage_log)}
    assert usage["calls"] == len(data["events"]) + 3 * len(data["run"]["test_ids"])  # stream, baseline, 2 checkpoints


def test_a_model_and_a_separate_user_are_both_counted_and_a_shared_one_only_once(world, tmp_path):
    llm, user = Metered(), User(TELLING)
    user.usage_log = [{"prompt_tokens": 50, "completion_tokens": 5}]
    data, _ = _run(tmp_path, "--policy", "raw", llm=llm, user=user)
    assert data["summary"]["usage"]["prompt_tokens"] == 100 * len(llm.usage_log) + 50
    assert learn.usage_totals(llm, llm) == learn.usage_totals(llm)


def test_usage_is_left_out_when_the_backend_reports_none(world, tmp_path):
    data, _ = _run(tmp_path, "--policy", "frozen")
    assert data["summary"]["usage"] is None
