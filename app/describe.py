"""Schema knowledge: what each table and column means, drafted from the schema and the data, then settled with a
person in a short interview.

A description is an ordinary glossary item in the knowledge store with a fixed id (one per table, one per column), so
retrieval, versions, review status and the YAML file treat it like any other rule. A draft that could not tell what a
column means carries a question for the owner of the database. The interview asks those questions, least certain
first, and writes each answer back into the description as a new version.

Two describers do the wording. ModelDescriber asks the configured model (one call per table to draft, one per answer).
RuleDescriber uses no model at all: it drafts from names, keys and values and records an answer as the owner gave it,
so the editor and the interview also work without a key, and the tests need no fake network.
"""
import re
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import BaseModel

from app.config import settings
from app.memory import STATUSES, Item, Store, _now
from app.profile import ColumnProfile, TableProfile, profile_text

MAX_FOLLOW_UPS = 2  # follow-up questions on one column before the interview moves on
_RANK = {"asked": 0, "low": 1, "medium": 2}  # which open question comes first; ties go to the older one


def table_id(db_id: str, table: str) -> str:
    return f"tbl:{db_id}/{table}"


def column_id(db_id: str, table: str, column: str) -> str:
    return f"col:{db_id}/{table}.{column}"


def is_description(item_id: str) -> bool:
    return item_id.startswith(("tbl:", "col:"))


# ---- what a describer returns -----------------------------------------------------------------------------------

# Lists are required and only a lone string may be left out, as in app.llm: the fields a structured-output schema
# is known to take from every backend.
class ColumnDraft(BaseModel):
    column: str
    description: str
    terms: list[str]
    confidence: Literal["high", "medium", "low"]
    question: str | None = None


class TableDraft(BaseModel):
    table_description: str
    columns: list[ColumnDraft]


class OtherColumn(BaseModel):
    column: str
    description: str


class Refined(BaseModel):
    known: bool  # False when the owner did not know, so nothing was learned
    description: str
    terms: list[str]
    other_columns: list[OtherColumn]
    follow_up: str | None = None
    reply: str


DRAFT_PROMPT = """You document a database for a text-to-SQL system. For the one table described under "Table to
document", say what the table holds and what each of its columns means, judging from names, types, keys and the
values shown.

- description: one or two sentences a query writer can rely on: the meaning, the unit, and what stored codes or values
  stand for when you can tell. Mention storage quirks that change how a query is written, such as numbers stored as
  text or a date format.
- Do not pass a guess off as a fact. confidence is high when the name and the values make the meaning plain, medium
  when it is likely but unconfirmed, and low when you cannot tell (an opaque name such as A11, bare codes such as
  'A', 'B', 'C', a number with no unit).
- For a medium or low column whose meaning would change how a query is written, put one short, specific question to
  the owner of the database in question, quoting the stored values, for example: In loan.status, what do 'A', 'B',
  'C' and 'D' stand for? Leave question empty for high confidence.
- terms: the lowercase words a business question would use for this column.
- Cover every column of the table exactly once, under its exact name. Do not describe other tables."""

REFINE_PROMPT = """You are setting up the documentation of a database together with its owner. You asked about one
column and the owner answered. Rewrite that column's description from the answer.

- Keep what the old description had right, replace what the owner corrected, and state the owner's facts plainly,
  without hedging. Spell codes and stored values exactly as they are stored. One or two sentences.
- known is false when the owner did not know or did not answer the question; then return the old description
  unchanged.
- If the owner also stated facts about other columns of the same table, give those columns' full new descriptions in
  other_columns. Never touch a column the owner did not speak about.
- If the answer still leaves part of the column unexplained (only some of the codes, say), ask one follow_up question
  about the rest. Otherwise leave follow_up empty.
- terms: the lowercase words a business question would use for this column.
- reply: one short sentence to the owner saying what you wrote down."""


def build_draft_text(table: TableProfile, schema_text: str) -> str:
    return f"Schema of the whole database:\n{schema_text}\n\nTable to document:\n{profile_text(table)}"


def build_refine_text(table: TableProfile, column: str, descriptions: dict[str, str],
                      exchange: list[tuple[str, str]]) -> str:
    current = "\n".join(f"- {c.name}: {descriptions.get(c.name) or '(no description yet)'}" for c in table.columns)
    talk = "\n".join(f"{'You' if role == 'bot' else 'Owner'}: {text}" for role, text in exchange)
    return (f"{profile_text(table)}\n\nCurrent descriptions:\n{current}\n\n"
            f"Column in question: {table.name}.{column}\n\nConversation:\n{talk}")


class Describer(Protocol):
    name: str  # shown in the editor
    draft_provenance: str  # what a draft rests on
    wording_source: str | None  # added to the provenance of a description this describer reworded

    def draft(self, table: TableProfile, schema_text: str) -> TableDraft: ...

    def refine(self, table: TableProfile, column: str, descriptions: dict[str, str],
               exchange: list[tuple[str, str]]) -> Refined: ...


class ModelDescriber:
    """Drafts and rewords with the configured model. backend is anything with structured(system, text, output)."""

    draft_provenance = "llm"
    wording_source = "llm"

    def __init__(self, backend, name: str | None = None):
        self.backend = backend
        self.name = name or f"{settings.llm_model} ({settings.llm_provider})"

    def draft(self, table: TableProfile, schema_text: str) -> TableDraft:
        return self.backend.structured(DRAFT_PROMPT, build_draft_text(table, schema_text), TableDraft)

    def refine(self, table: TableProfile, column: str, descriptions: dict[str, str],
               exchange: list[tuple[str, str]]) -> Refined:
        return self.backend.structured(REFINE_PROMPT, build_refine_text(table, column, descriptions, exchange), Refined)


_OPAQUE_NAME = re.compile(r"[A-Za-z]{1,2}\d*")  # A11, k, x2: a name that says nothing
_FLAG_NAME = re.compile(r"(?:is|has|was|can)_?[A-Za-z]", re.I)
# a number under one of these names is a measure, not a code, however few different values it has
_MEASURE_NAME = re.compile(r"(?:^|_)(?:qty|quantity|count|cnt|num|number|amount|amt|price|cost|total|sum|pct|percent|"
                           r"rate|ratio|disc|discount|age|year|month|day|size|score|rank|weight|height|length)(?:_|$)",
                           re.I)
_UNKNOWN = re.compile(r"\s*(?:i\s+)?(?:do\s*n[o']?t\s+know|not\s+sure|no\s+idea|unknown|idk|\?+)\W*", re.I)


def _label(name: str) -> str:
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name).replace("_", " ").split()
    return " ".join(w.lower() for w in words)


def _sentence(text: str) -> str:
    text = " ".join(text.split())
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".!?" else text + "."


def _listed(shown: list[str]) -> str:
    return shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]


class RuleDescriber:
    """No model: a draft says what the schema and the values show and asks about the rest, and an answer is recorded
    in the owner's own words."""

    name = "no model (drafts from names and values)"
    draft_provenance = "schema+data"
    wording_source = None

    def _column(self, table: TableProfile, c: ColumnProfile) -> ColumnDraft:
        where, label = f"{table.name}.{c.name}", _label(c.name)
        values = [v for v, _ in c.top]
        every, some = _listed([c.shown(v) for v in sorted(values)]), _listed([c.shown(v) for v in values[:3]])
        if c.pk and sum(col.pk for col in table.columns) == 1:
            return ColumnDraft(column=c.name, description=f"Identifies one {_label(table.name)} row (primary key).",
                               terms=[label], confidence="high")
        if c.ref:
            return ColumnDraft(column=c.name, description=f"Points at {c.ref} (foreign key).", terms=[label],
                               confidence="high")
        if _OPAQUE_NAME.fullmatch(c.name):
            sample = f" Sample values: {some}." if values else ""
            return ColumnDraft(column=c.name, confidence="low", terms=[],
                               description=f"Meaning not recorded yet.{sample}",
                               question=f"What does {where} hold?{sample}")
        flag = _FLAG_NAME.match(c.name) and set(values) <= {"0", "1"}
        measure = c.numeric and _MEASURE_NAME.search(c.name)
        codes = c.all_values_shown and c.distinct >= 2 and all(len(v) <= 3 for v in values)
        if codes and not flag and not measure:
            return ColumnDraft(
                column=c.name, confidence="low", terms=[label],
                description=f"{_sentence(label)[:-1]} code. Stored values: {every}. "
                            "What each one stands for is not recorded yet.",
                question=f"In {where}, what do the values {every} stand for?")
        kind = (c.type or "value").lower()
        sample = f", for example {some}" if values else ""
        return ColumnDraft(column=c.name, confidence="medium", terms=[label],
                           description=f"{_sentence(label)[:-1]} ({kind}{sample}).")

    def draft(self, table: TableProfile, schema_text: str = "") -> TableDraft:
        return TableDraft(
            table_description=f"One row per {_label(table.name)} ({table.row_count} rows).",
            columns=[self._column(table, c) for c in table.columns])

    def refine(self, table: TableProfile, column: str, descriptions: dict[str, str],
               exchange: list[tuple[str, str]]) -> Refined:
        answer = exchange[-1][1] if exchange else ""
        if not answer.strip() or _UNKNOWN.fullmatch(answer):
            return Refined(known=False, description=descriptions.get(column, ""), terms=[], other_columns=[],
                           reply="Left as it is.")
        return Refined(known=True, description=_sentence(answer), terms=[], other_columns=[],
                       reply=f"Saved for {table.name}.{column}.")


# ---- writing descriptions into the store ------------------------------------------------------------------------

def _merge_sources(provenance: str, sources: list[str]) -> str:
    parts = provenance.split("+") if provenance else []
    return "+".join(parts + [s for s in dict.fromkeys(sources) if s not in parts])


def _clean_terms(terms: list[str]) -> list[str]:
    return list(dict.fromkeys(t.strip().lower() for t in terms if t.strip()))


def save_description(store: Store, db_id: str, table: str, column: str | None, body: str, sources: list[str],
                     terms: list[str] | None = None, status: str | None = None) -> Item:
    """Write what a table (column None) or a column means: a new item, or a new version of the one that is there.
    sources are added to its provenance. status only ever raises the stored one (certified > reviewed > draft)."""
    body = body.strip()
    if not body:
        raise ValueError("a description cannot be empty")
    item_id = table_id(db_id, table) if column is None else column_id(db_id, table, column)
    old = store.get(item_id)
    if old is None:
        default_terms = [_label(table)] if column is None else [_label(column)]
        return store.add(Item(
            id=item_id, db_id=db_id, kind="glossary", title=f"Table {table}" if column is None else f"{table}.{column}",
            terms=_clean_terms(terms if terms is not None else default_terms), body=body,
            provenance=_merge_sources("", sources), status=status or "draft"))
    changes: dict = {"body": body, "provenance": _merge_sources(old.provenance, sources)}
    if terms is not None and _clean_terms(terms):
        changes["terms"] = _clean_terms(terms)
    if status and STATUSES.index(status) > STATUSES.index(old.status):
        changes["status"] = status
    return store.update(item_id, **changes)


def descriptions(store: Store, db_id: str, tables: list[TableProfile],
                 reviewed_only: bool = False) -> dict[tuple[str, str | None], str]:
    """(table, column) -> description and (table, None) -> table description, for everything that has one."""
    found = {}
    for t in tables:
        for column in [None, *[c.name for c in t.columns]]:
            item = store.get(table_id(db_id, t.name) if column is None else column_id(db_id, t.name, column))
            if item is not None and not (reviewed_only and item.status == "draft"):
                found[t.name, column] = item.body
    return found


# ---- the interview's own tables ---------------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS setup_questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, db_id TEXT NOT NULL, item_id TEXT NOT NULL, tbl TEXT NOT NULL,
    col TEXT NOT NULL, question TEXT NOT NULL, confidence TEXT NOT NULL, state TEXT NOT NULL,
    follow_ups INTEGER NOT NULL DEFAULT 0, created TEXT NOT NULL, closed TEXT
);
CREATE TABLE IF NOT EXISTS setup_chat (
    id INTEGER PRIMARY KEY AUTOINCREMENT, db_id TEXT NOT NULL, question_id INTEGER, role TEXT NOT NULL,
    text TEXT NOT NULL, created TEXT NOT NULL
);
"""


@dataclass
class Question:
    id: int
    db_id: str
    item_id: str
    table: str
    column: str
    text: str
    confidence: str  # low or medium from a draft, asked when the person raised the column themselves
    state: str  # open, answered or skipped
    follow_ups: int = 0


@dataclass
class Turn:
    """What one answer did: the chatbot's reply, the items it changed and the question's state afterwards."""
    reply: str
    changed: list[str]
    question: Question


def ensure_tables(store: Store) -> None:
    store.conn.executescript(_SCHEMA)


def _question(row) -> Question:
    return Question(id=row["id"], db_id=row["db_id"], item_id=row["item_id"], table=row["tbl"], column=row["col"],
                    text=row["question"], confidence=row["confidence"], state=row["state"], follow_ups=row["follow_ups"])


def question(store: Store, question_id: int) -> Question | None:
    row = store.conn.execute("SELECT * FROM setup_questions WHERE id = ?", (question_id,)).fetchone()
    return _question(row) if row else None


def open_questions(store: Store, db_id: str) -> list[Question]:
    """The questions still to ask, in the order the interview asks them: columns the person raised, then the ones
    the draft was least sure of, oldest first."""
    rows = store.conn.execute(
        "SELECT * FROM setup_questions WHERE db_id = ? AND state = 'open' ORDER BY id", (db_id,)).fetchall()
    return sorted((_question(r) for r in rows), key=lambda q: (_RANK.get(q.confidence, 9), q.id))


def _close(store: Store, question_id: int, state: str) -> None:
    store.conn.execute("UPDATE setup_questions SET state = ?, closed = ? WHERE id = ?", (state, _now(), question_id))


def _open(store: Store, db_id: str, table: str, column: str, text: str, confidence: str) -> Question:
    """Open a question about a column, replacing one that is still open for it."""
    item_id = column_id(db_id, table, column)
    with store.conn:
        store.conn.execute(
            "UPDATE setup_questions SET state = 'replaced', closed = ? WHERE db_id = ? AND item_id = ? AND state = 'open'",
            (_now(), db_id, item_id))
        cur = store.conn.execute(
            "INSERT INTO setup_questions (db_id, item_id, tbl, col, question, confidence, state, created) "
            "VALUES (?, ?, ?, ?, ?, ?, 'open', ?)", (db_id, item_id, table, column, text, confidence, _now()))
    return question(store, cur.lastrowid)


def ask_about(store: Store, db_id: str, table: TableProfile, column: str) -> Question:
    """The person wants to tell the chatbot about a column: it goes to the front of the queue."""
    col = table.column(column)
    if col is None:
        raise KeyError(f"{table.name}.{column}")
    return _open(store, db_id, table.name, col.name, f"What should I know about {table.name}.{col.name}?", "asked")


def skip(store: Store, question_id: int) -> Question:
    q = question(store, question_id)
    if q is None:
        raise KeyError(question_id)
    if q.state == "open":
        with store.conn:
            _close(store, question_id, "skipped")
    return question(store, question_id)


def close_for_item(store: Store, db_id: str, item_id: str) -> None:
    """A person rewrote the description by hand, so an open question about it is settled."""
    with store.conn:
        store.conn.execute(
            "UPDATE setup_questions SET state = 'answered', closed = ? WHERE db_id = ? AND item_id = ? AND state = 'open'",
            (_now(), db_id, item_id))


def chat_log(store: Store, db_id: str) -> list[dict]:
    rows = store.conn.execute(
        "SELECT id, question_id, role, text, created FROM setup_chat WHERE db_id = ? ORDER BY id", (db_id,)).fetchall()
    return [dict(r) for r in rows]


def _say(store: Store, db_id: str, question_id: int, role: str, text: str) -> None:
    store.conn.execute("INSERT INTO setup_chat (db_id, question_id, role, text, created) VALUES (?, ?, ?, ?, ?)",
                       (db_id, question_id, role, text, _now()))


# ---- drafting and the interview ---------------------------------------------------------------------------------

def _untouched_draft(item: Item, describer: Describer) -> bool:
    """A draft nobody has edited, approved or answered a question about: safe to draft again."""
    return item.status == "draft" and item.provenance == describer.draft_provenance


def draft_table(store: Store, describer: Describer, db_id: str, table: TableProfile, schema_text: str,
                redo: bool = False) -> dict[str, int]:
    """Draft the description of one table and of each of its columns. A description that is already there is kept;
    with redo, a draft nobody has touched is replaced. Returns how many descriptions were added, replaced and kept,
    and how many questions were opened."""
    ensure_tables(store)
    draft = describer.draft(table, schema_text)
    counts = {"added": 0, "replaced": 0, "kept": 0, "questions": 0}

    def write(column: str | None, body: str, terms: list[str] | None) -> bool:
        old = store.get(table_id(db_id, table.name) if column is None else column_id(db_id, table.name, column))
        if not body.strip():
            return False
        if old is not None and not (redo and _untouched_draft(old, describer)):
            counts["kept"] += 1
            return False
        if old is None:
            save_description(store, db_id, table.name, column, body, describer.draft_provenance.split("+"), terms)
            counts["added"] += 1
        else:
            changed = store.update(old.id, body=body.strip(), terms=_clean_terms(terms or []) or old.terms)
            counts["replaced" if changed.version != old.version else "kept"] += 1
        return True

    write(None, draft.table_description, None)
    seen = set()
    for d in draft.columns:
        col = table.column(d.column)
        if col is None or col.name in seen:  # a column the model made up, or one it listed twice
            continue
        seen.add(col.name)
        written = write(col.name, d.description, d.terms)
        if written and d.confidence != "high" and d.question and d.question.strip():
            _open(store, db_id, table.name, col.name, " ".join(d.question.split()), d.confidence)
            counts["questions"] += 1
    return counts


def answer(store: Store, describer: Describer, db_id: str, table: TableProfile, question_id: int, text: str) -> Turn:
    """Take the person's answer to an open question, write it into the description and say what was recorded.

    Nothing is stored when the describer fails, so the same answer can be sent again."""
    ensure_tables(store)
    q = question(store, question_id)
    if q is None:
        raise KeyError(question_id)
    if q.state != "open":
        raise ValueError("that question is already closed")
    if not text.strip():
        raise ValueError("type an answer, or skip the question")
    col = table.column(q.column)
    if table.name != q.table or col is None:
        raise ValueError(f"{q.table}.{q.column} is not in this database any more")

    current = descriptions(store, db_id, [table])
    by_column = {c.name: current.get((table.name, c.name), "") for c in table.columns}
    earlier = store.conn.execute(
        "SELECT role, text FROM setup_chat WHERE question_id = ? ORDER BY id", (question_id,)).fetchall()
    exchange = [(r["role"], r["text"]) for r in earlier] + [("bot", q.text), ("user", text.strip())]
    refined = describer.refine(table, col.name, by_column, exchange)

    sources = ["user"] + ([describer.wording_source] if describer.wording_source else [])
    changed = []
    if refined.known and refined.description.strip():
        changed.append(save_description(store, db_id, table.name, col.name, refined.description, sources,
                                        refined.terms or None, status="reviewed").id)
    if refined.known:
        for other in refined.other_columns:
            target = table.column(other.column)
            if target is None or target.name == col.name or not other.description.strip():
                continue
            item = save_description(store, db_id, table.name, target.name, other.description, sources,
                                    status="reviewed")
            changed.append(item.id)
            close_for_item(store, db_id, item.id)

    follow_up = " ".join((refined.follow_up or "").split())
    more = bool(follow_up) and refined.known and q.follow_ups < MAX_FOLLOW_UPS
    reply = " ".join(refined.reply.split()) or ("Saved." if changed else "Left as it is.")
    with store.conn:
        _say(store, db_id, question_id, "bot", q.text)
        _say(store, db_id, question_id, "user", text.strip())
        _say(store, db_id, question_id, "bot", reply)
        if more:
            store.conn.execute("UPDATE setup_questions SET question = ?, follow_ups = follow_ups + 1 WHERE id = ?",
                               (follow_up, question_id))
        else:
            _close(store, question_id, "answered" if refined.known else "skipped")
    return Turn(reply=reply, changed=changed, question=question(store, question_id))


# ---- which other rules speak about a column ---------------------------------------------------------------------

def related_items(items: list[Item], tables: list[TableProfile]) -> dict[tuple[str, str], list[Item]]:
    """For every column, the stored rules (other than its own description) that name it: as table.column anywhere,
    or by the bare column name when no other table has a column of that name."""
    owners: dict[str, int] = {}
    for t in tables:
        for c in t.columns:
            owners[c.name] = owners.get(c.name, 0) + 1
    texts = [(i, " ".join([i.title, i.body, i.sql or ""])) for i in items if not is_description(i.id)]
    found = {}
    for t in tables:
        for c in t.columns:
            dotted = re.compile(rf"(?<![\w.]){re.escape(t.name)}\.{re.escape(c.name)}(?!\w)", re.I)
            bare = re.compile(rf"(?<![\w.]){re.escape(c.name)}(?!\w)") if owners[c.name] == 1 and len(c.name) > 1 else None
            hits = [i for i, text in texts if dotted.search(text) or (bare is not None and bare.search(text))]
            if hits:
                found[t.name, c.name] = hits
    return found
