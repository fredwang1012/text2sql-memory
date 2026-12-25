"""What the data in each column looks like: how many values, how many are empty, the most common ones and the range.

The setup chatbot drafts a column's description from this, and the editor shows it beside the description, so a
person can judge a draft without opening the database. Tables are read read-only, and only the first SCAN_ROWS rows of
each, so a large table costs the same as a small one.
"""
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from app.schema import _quote

SCAN_ROWS = 50_000  # rows read per table; counts on a longer table are for this many rows
TOP_VALUES = 8
MAX_VALUE_LEN = 40


@dataclass
class ColumnProfile:
    name: str
    type: str
    pk: bool
    ref: str | None = None  # "table.column" this column points at, when a foreign key is declared
    rows: int = 0  # rows looked at
    nulls: int = 0
    distinct: int = 0
    top: list[tuple[str, int]] = field(default_factory=list)  # most common values with how often they occur
    low: str | None = None
    high: str | None = None
    numeric: bool = False  # every value seen is a number, so values are written without quotes

    def shown(self, value: str) -> str:
        """A stored value as it is written in a description or a question."""
        return value if self.numeric else repr(value)

    @property
    def all_values_shown(self) -> bool:
        """True when top lists every distinct value, so the column is a small set of codes or labels."""
        return 0 < self.distinct <= len(self.top)


@dataclass
class TableProfile:
    name: str
    row_count: int
    columns: list[ColumnProfile]

    @property
    def sampled(self) -> bool:
        return self.row_count > SCAN_ROWS

    def column(self, name: str) -> ColumnProfile | None:
        """The column with this name, ignoring case (SQLite column names are case-insensitive)."""
        return next((c for c in self.columns if c.name.lower() == name.lower()), None)


def _show(value) -> str:
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    text = " ".join(str(value).split())
    return text if len(text) <= MAX_VALUE_LEN else text[: MAX_VALUE_LEN - 1] + "…"


def profile(db_path: Path) -> list[TableProfile]:
    conn = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    try:
        names = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
        tables = []
        for name in names:
            q = _quote(name)
            refs = {r[3]: f"{r[2]}.{r[4]}" if r[4] else r[2]
                    for r in conn.execute(f"PRAGMA foreign_key_list({q})").fetchall()}  # id, seq, table, from, to
            row_count = conn.execute(f"SELECT COUNT(*) FROM {q}").fetchone()[0]
            columns = []
            for _, cname, ctype, _, _, pk in conn.execute(f"PRAGMA table_info({q})").fetchall():
                sample = f"(SELECT {_quote(cname)} AS v FROM {q} LIMIT {SCAN_ROWS})"
                rows, filled, distinct, low, high = conn.execute(
                    f"SELECT COUNT(*), COUNT(v), COUNT(DISTINCT v), MIN(v), MAX(v) FROM {sample}").fetchone()
                top = conn.execute(
                    f"SELECT v, COUNT(*) FROM {sample} WHERE v IS NOT NULL GROUP BY v ORDER BY COUNT(*) DESC, v LIMIT ?",
                    (TOP_VALUES,)).fetchall()
                seen = [v for v, _ in top] + [v for v in (low, high) if v is not None]
                columns.append(ColumnProfile(
                    name=cname, type=ctype or "", pk=bool(pk), ref=refs.get(cname), rows=rows, nulls=rows - filled,
                    distinct=distinct, top=[(_show(v), n) for v, n in top],
                    low=None if low is None else _show(low), high=None if high is None else _show(high),
                    numeric=bool(seen) and all(isinstance(v, (int, float)) for v in seen)))
            tables.append(TableProfile(name, row_count, columns))
        return tables
    finally:
        conn.close()


def profile_text(table: TableProfile) -> str:
    """One table as the drafting model sees it: every column with its type, keys and what its values look like."""
    scope = f"the first {SCAN_ROWS} of {table.row_count} rows" if table.sampled else f"{table.row_count} rows"
    lines = [f"Table {table.name} ({scope})"]
    for c in table.columns:
        tags = [c.type or "no declared type"]
        if c.pk:
            tags.append("primary key")
        if c.ref:
            tags.append(f"references {c.ref}")
        facts = [f"{c.distinct} distinct"]
        if c.nulls:
            facts.append(f"{c.nulls} empty")
        if c.top and all(n == 1 for _, n in c.top):
            facts.append("for example " + ", ".join(c.shown(v) for v, _ in c.top))
        elif c.top:
            values = ", ".join(f"{c.shown(v)} x{n}" for v, n in c.top)
            facts.append(("all values: " if c.all_values_shown else "most common: ") + values)
        if not c.all_values_shown and c.low is not None:
            facts.append(f"range {c.shown(c.low)} to {c.shown(c.high)}")
        lines.append(f"- {c.name} ({', '.join(tags)}): {'; '.join(facts)}")
    return "\n".join(lines)
