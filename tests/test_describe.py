import sqlite3

import pytest

from app import describe
from app.describe import (ColumnDraft, ModelDescriber, OtherColumn, Refined, RuleDescriber, TableDraft, column_id,
                          table_id)
from app.llm import LLMTransient
from app.memory import Item, Store
from app.profile import profile
from app.retrieve import retrieve
from app.schema import schema_text
from app.seed import dump_yaml, load_items

DB = "shop"


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, seg TEXT, is_active INTEGER, k REAL);"
        "CREATE TABLE sale (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customer(id), qty INTEGER, "
        "status INTEGER, seg TEXT);"
        "INSERT INTO customer VALUES (1, 'Ada', 'A', 1, 0.05), (2, 'Bao', 'B', 0, 0.13), (3, 'Chidi', 'A', 1, 0.05);"
        "INSERT INTO sale VALUES (1, 1, 2, 1, 'x'), (2, 1, 1, 2, 'y'), (3, 2, 3, 3, 'x'), (4, 3, 1, 1, 'y');")
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def tables(db):
    return {t.name: t for t in profile(db)}


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "mem.db") as s:
        describe.ensure_tables(s)
        yield s


class Backend:
    """Stands in for a model backend: hands out the scripted replies in order and keeps what it was sent."""

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def structured(self, system, user_text, output):
        self.calls.append((system, user_text, output))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        assert isinstance(reply, output)
        return reply


def _model(*replies):
    backend = Backend(*replies)
    return ModelDescriber(backend, name="fake"), backend


CUSTOMER_DRAFT = TableDraft(table_description="People who buy from the shop.", columns=[
    ColumnDraft(column="id", description="Customer number.", terms=["customer"], confidence="high",
                question="A question on a sure column is dropped"),
    ColumnDraft(column="NAME", description="Full name.", terms=["Name ", ""], confidence="high"),
    ColumnDraft(column="seg", terms=[], description="Probably a customer segment.", confidence="medium",
                question="In customer.seg, what do 'A' and 'B' stand for?"),
    ColumnDraft(column="seg", terms=[], description="Listed twice.", confidence="low", question="again?"),
    ColumnDraft(column="k", terms=[], description="Unknown number.", confidence="low", question="What is  customer.k?"),
    ColumnDraft(column="is_active", terms=[], description="  ", confidence="high"),
    ColumnDraft(column="made_up", terms=[], description="Not a column.", confidence="low", question="?"),
])


def _body(store, table, column=None):
    item = store.get(table_id(DB, table) if column is None else column_id(DB, table, column))
    return item.body if item else None


# ---- drafting ----

def test_rule_drafts_say_what_is_plain_and_ask_about_the_rest(tables):
    draft = RuleDescriber().draft(tables["customer"])
    by_name = {c.column: c for c in draft.columns}
    assert [c.column for c in draft.columns] == ["id", "name", "seg", "is_active", "k"]
    assert by_name["id"].confidence == "high" and by_name["id"].question is None
    assert by_name["seg"].confidence == "low"
    assert by_name["seg"].question == "In customer.seg, what do the values 'A' and 'B' stand for?"
    assert by_name["k"].question == "What does customer.k hold? Sample values: 0.05 and 0.13."
    assert by_name["is_active"].question is None  # a 0/1 flag with a telling name is not a code
    sale = {c.column: c for c in RuleDescriber().draft(tables["sale"]).columns}
    assert sale["customer_id"].description == "Points at customer.id (foreign key)."
    assert sale["qty"].question is None  # a quantity is a measure however few values it has
    assert sale["status"].question == "In sale.status, what do the values 1, 2 and 3 stand for?"


def test_draft_table_stores_descriptions_and_opens_questions(store, tables, db):
    describer, backend = _model(CUSTOMER_DRAFT)
    counts = describe.draft_table(store, describer, DB, tables["customer"], schema_text(db))
    assert counts == {"added": 5, "replaced": 0, "kept": 0, "questions": 2}  # the table, id, name, seg and k
    system, text, _ = backend.calls[0]
    assert system == describe.DRAFT_PROMPT and "Table to document:\nTable customer (3 rows)" in text
    assert 'CREATE TABLE "sale"' in text  # the rest of the schema is there for context
    item = store.get(column_id(DB, "customer", "name"))
    assert (item.kind, item.title, item.body, item.terms) == ("glossary", "customer.name", "Full name.", ["name"])
    assert (item.status, item.provenance, item.db_id) == ("draft", "llm", DB)
    assert _body(store, "customer") == "People who buy from the shop."
    assert _body(store, "customer", "seg") == "Probably a customer segment."  # the first of the two wins
    assert _body(store, "customer", "is_active") is None and store.get(column_id(DB, "customer", "made_up")) is None
    assert [(q.column, q.confidence, q.text) for q in describe.open_questions(store, DB)] == [
        ("k", "low", "What is customer.k?"), ("seg", "medium", "In customer.seg, what do 'A' and 'B' stand for?")]


def test_drafting_again_keeps_what_is_there_and_redo_spares_what_a_person_touched(store, tables):
    rules = RuleDescriber()
    first = describe.draft_table(store, rules, DB, tables["customer"], "")
    assert first == {"added": 6, "replaced": 0, "kept": 0, "questions": 2}
    assert describe.draft_table(store, rules, DB, tables["customer"], "") == {
        "added": 0, "replaced": 0, "kept": 6, "questions": 0}
    assert len(describe.open_questions(store, DB)) == 2  # no question asked twice

    describe.save_description(store, DB, "customer", "seg", "A = wholesale, B = retail.", ["user"], status="reviewed")
    store.update(column_id(DB, "customer", "k"), status="reviewed")  # approved as it stands
    redo, _ = _model(CUSTOMER_DRAFT)
    redo.draft_provenance = rules.draft_provenance  # the same kind of draft, so untouched ones may be replaced
    counts = describe.draft_table(store, redo, DB, tables["customer"], "", redo=True)
    assert counts == {"added": 0, "replaced": 3, "kept": 2, "questions": 0}
    assert _body(store, "customer", "name") == "Full name."
    assert _body(store, "customer", "seg") == "A = wholesale, B = retail."
    assert _body(store, "customer", "k").startswith("Meaning not recorded yet.")
    assert store.get(column_id(DB, "customer", "name")).version == 2


def test_questions_come_asked_first_then_least_certain_then_oldest(store, tables):
    describe.draft_table(store, _model(CUSTOMER_DRAFT)[0], DB, tables["customer"], "")
    describe.draft_table(store, RuleDescriber(), DB, tables["sale"], "")
    describe.ask_about(store, DB, tables["customer"], "NAME")
    order = [(q.table, q.column, q.confidence) for q in describe.open_questions(store, DB)]
    assert order == [("customer", "name", "asked"), ("customer", "k", "low"), ("sale", "status", "low"),
                     ("sale", "seg", "low"), ("customer", "seg", "medium")]
    with pytest.raises(KeyError):
        describe.ask_about(store, DB, tables["customer"], "nope")
    describe.ask_about(store, DB, tables["customer"], "k")  # replaces the draft's own question about k
    assert [(q.column, q.text) for q in describe.open_questions(store, DB)][:2] == [
        ("name", "What should I know about customer.name?"), ("k", "What should I know about customer.k?")]


# ---- the interview ----

def _asked(store, table, column):
    return next(q for q in describe.open_questions(store, DB) if (q.table, q.column) == (table, column))


def test_an_answer_becomes_a_reviewed_version_and_closes_the_question(store, tables):
    describe.draft_table(store, _model(CUSTOMER_DRAFT)[0], DB, tables["customer"], "")
    q = _asked(store, "customer", "seg")
    describer, backend = _model(Refined(
        known=True, description="Customer segment: 'A' is wholesale, 'B' is retail.", terms=["Segment", "wholesale"],
        reply="Noted the two segments.", other_columns=[OtherColumn(column="K", description="Sales tax rate as a fraction."),
                       OtherColumn(column="seg", description="ignored: it is the column in question"),
                       OtherColumn(column="made_up", description="ignored")]))
    turn = describe.answer(store, describer, DB, tables["customer"], q.id, " A is wholesale, B retail; k is the tax rate ")
    assert turn.reply == "Noted the two segments." and turn.question.state == "answered"
    assert turn.changed == [column_id(DB, "customer", "seg"), column_id(DB, "customer", "k")]
    seg = store.get(column_id(DB, "customer", "seg"))
    assert (seg.body, seg.status, seg.provenance, seg.version) == (
        "Customer segment: 'A' is wholesale, 'B' is retail.", "reviewed", "llm+user", 2)
    assert seg.terms == ["segment", "wholesale"]
    assert store.history(seg.id)[0].body == "Probably a customer segment."
    k = store.get(column_id(DB, "customer", "k"))
    assert (k.body, k.status) == ("Sales tax rate as a fraction.", "reviewed")
    assert describe.open_questions(store, DB) == []  # the other column's question was settled by the same answer
    system, text, _ = backend.calls[0]
    assert system == describe.REFINE_PROMPT and "Column in question: customer.seg" in text
    assert "- seg: Probably a customer segment." in text and "- is_active: (no description yet)" in text
    assert text.endswith("You: In customer.seg, what do 'A' and 'B' stand for?\n"
                         "Owner: A is wholesale, B retail; k is the tax rate")
    assert [(m["role"], m["text"]) for m in describe.chat_log(store, DB)] == [
        ("bot", "In customer.seg, what do 'A' and 'B' stand for?"),
        ("user", "A is wholesale, B retail; k is the tax rate"), ("bot", "Noted the two segments.")]
    # the description is an ordinary item of the store the pipeline retrieves from
    assert seg.id in [r.item.id for r in retrieve("how many wholesale customers are there", store, DB)]


def test_a_follow_up_keeps_the_question_open_until_the_limit(store, tables):
    describe.draft_table(store, RuleDescriber(), DB, tables["sale"], "")
    q = _asked(store, "sale", "status")
    more = Refined(known=True, description="1 is paid.", terms=[], other_columns=[],
                   follow_up="And what are 2 and 3?", reply="Got 1.")
    describer, backend = _model(more, more, more)
    turn = describe.answer(store, describer, DB, tables["sale"], q.id, "1 is paid")
    assert (turn.question.state, turn.question.text, turn.question.follow_ups) == ("open", "And what are 2 and 3?", 1)
    turn = describe.answer(store, describer, DB, tables["sale"], q.id, "2 is shipped")
    assert turn.question.state == "open" and turn.question.follow_ups == describe.MAX_FOLLOW_UPS
    assert "You: In sale.status, what do the values 1, 2 and 3 stand for?\nOwner: 1 is paid\nYou: Got 1.\n" \
           "You: And what are 2 and 3?\nOwner: 2 is shipped" in backend.calls[1][1]  # the talk so far goes along
    turn = describe.answer(store, describer, DB, tables["sale"], q.id, "that is all I know")
    assert turn.question.state == "answered"  # a third follow-up is not asked
    with pytest.raises(ValueError, match="already closed"):
        describe.answer(store, describer, DB, tables["sale"], q.id, "more")


def test_an_owner_who_does_not_know_changes_nothing(store, tables):
    describe.draft_table(store, RuleDescriber(), DB, tables["customer"], "")
    q = _asked(store, "customer", "k")
    before = store.get(q.item_id)
    for words in ("I don't know", "not sure", "no idea", " ? "):
        assert RuleDescriber().refine(tables["customer"], "k", {"k": "old"}, [("bot", "?"), ("user", words)]).known is False
    turn = describe.answer(store, RuleDescriber(), DB, tables["customer"], q.id, "I don't know")
    assert (turn.reply, turn.changed, turn.question.state) == ("Left as it is.", [], "skipped")
    assert store.get(q.item_id) == before
    unsure = Refined(known=False, description="Something else entirely.", terms=[], other_columns=[],
                     follow_up="Sure?", reply="")
    q2 = _asked(store, "customer", "seg")
    turn = describe.answer(store, _model(unsure)[0], DB, tables["customer"], q2.id, "pass")
    assert (turn.reply, turn.changed, turn.question.state) == ("Left as it is.", [], "skipped")


def test_the_rule_describer_records_the_answer_as_given(store, tables):
    describe.draft_table(store, RuleDescriber(), DB, tables["customer"], "")
    q = _asked(store, "customer", "seg")
    turn = describe.answer(store, RuleDescriber(), DB, tables["customer"], q.id, "a is wholesale,\n b is retail")
    item = store.get(q.item_id)
    assert (item.body, item.status, item.provenance) == ("A is wholesale, b is retail.", "reviewed", "schema+data+user")
    assert turn.reply == "Saved for customer.seg."


def test_a_failed_model_call_records_nothing(store, tables):
    describe.draft_table(store, RuleDescriber(), DB, tables["customer"], "")
    q = _asked(store, "customer", "seg")
    before = store.get(q.item_id)
    with pytest.raises(LLMTransient):
        describe.answer(store, _model(LLMTransient("down"))[0], DB, tables["customer"], q.id, "A is wholesale")
    assert store.get(q.item_id) == before and describe.chat_log(store, DB) == []
    assert describe.question(store, q.id).state == "open"
    for bad in ("", "   "):
        with pytest.raises(ValueError, match="type an answer"):
            describe.answer(store, RuleDescriber(), DB, tables["customer"], q.id, bad)
    with pytest.raises(KeyError):
        describe.answer(store, RuleDescriber(), DB, tables["customer"], 999, "x")
    with pytest.raises(ValueError, match="not in this database"):
        describe.answer(store, RuleDescriber(), DB, tables["sale"], q.id, "x")


def test_skip_closes_a_question_once(store, tables):
    describe.draft_table(store, RuleDescriber(), DB, tables["customer"], "")
    q = _asked(store, "customer", "seg")
    assert describe.skip(store, q.id).state == "skipped"
    assert describe.skip(store, q.id).state == "skipped"
    assert [x.column for x in describe.open_questions(store, DB)] == ["k"]
    with pytest.raises(KeyError):
        describe.skip(store, 999)


# ---- writing by hand, export, related rules ----

def test_save_description_adds_sources_and_never_lowers_a_status(store):
    item = describe.save_description(store, DB, "sale", "qty", " Units sold. ", ["llm"])
    assert (item.id, item.body, item.status, item.provenance, item.terms) == (
        "col:shop/sale.qty", "Units sold.", "draft", "llm", ["qty"])
    item = describe.save_description(store, DB, "sale", "qty", "Units sold in the sale.", ["user", "user"],
                                     status="certified")
    assert (item.status, item.provenance, item.version) == ("certified", "llm+user", 2)
    item = describe.save_description(store, DB, "sale", "qty", "Units sold, never zero.", ["user"], status="reviewed")
    assert (item.status, item.provenance, item.version) == ("certified", "llm+user", 3)
    table = describe.save_description(store, DB, "sale", None, "One row per sale.", ["user"], status="reviewed")
    assert (table.id, table.title, table.terms) == ("tbl:shop/sale", "Table sale", ["sale"])
    with pytest.raises(ValueError, match="cannot be empty"):
        describe.save_description(store, DB, "sale", "qty", "  ", ["user"])


def test_descriptions_can_leave_out_drafts_and_survive_the_knowledge_file(store, tables, tmp_path):
    describe.draft_table(store, RuleDescriber(), DB, tables["sale"], "")
    describe.save_description(store, DB, "sale", "status", "1 paid, 2 shipped, 3 returned.", ["user"], status="reviewed")
    everything = describe.descriptions(store, DB, list(tables.values()))
    assert ("sale", None) in everything and len(everything) == 6
    assert describe.descriptions(store, DB, list(tables.values()), reviewed_only=True) == {
        ("sale", "status"): "1 paid, 2 shipped, 3 returned."}
    path = tmp_path / "shop.yaml"
    path.write_text(dump_yaml(DB, store.list(DB)), encoding="utf-8")
    loaded = {i.id: i for i in load_items(path)}  # llm and user are sources the file format accepts
    assert loaded["col:shop/sale.status"].provenance == "schema+data+user" and len(loaded) == 6


def test_related_items_finds_rules_that_name_a_column(tables):
    def rule(item_id, body, sql=None):
        return Item(id=item_id, db_id=DB, kind="convention", title=item_id, body=body, sql=sql, provenance="user")

    items = [rule("r1", "Revenue counts sale.QTY times price."), rule("r2", "customer.k is the tax rate; a bare k is too short to go by."),
             rule("r3", "seg is ambiguous here; id too."), rule("r4", "x", sql="SELECT is_active FROM customer"),
             rule("r5", "Nothing about asking or risk."), rule(column_id(DB, "customer", "k"), "customer.k itself")]
    found = {key: [i.id for i in hits] for key, hits in describe.related_items(items, list(tables.values())).items()}
    assert found == {("sale", "qty"): ["r1"], ("customer", "k"): ["r2"], ("customer", "is_active"): ["r4"]}
    items.append(rule("r6", "A bare k names no column."))
    assert "r6" not in [i.id for hits in describe.related_items(items, list(tables.values())).values() for i in hits]
