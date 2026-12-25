import sqlite3

import pytest

from app import profile as profile_mod
from app.profile import profile, profile_text
from app.schema import schema_text


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "shop.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        "CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT);"
        "CREATE TABLE sale (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customer(id), amount REAL, "
        "status TEXT, note TEXT);"
        "INSERT INTO customer VALUES (1, 'Ada'), (2, 'Bao');"
        "INSERT INTO sale VALUES (1, 1, 2.5, 'ok', NULL), (2, 1, 4, 'void', NULL), (3, 2, 9.75, 'ok', 'gift'),"
        " (4, 2, 1, 'ok', NULL);")
    conn.commit()
    conn.close()
    return path


def test_profile_counts_values_keys_and_ranges(db):
    customer, sale = profile(db)
    assert (customer.name, customer.row_count, sale.row_count) == ("customer", 2, 4)
    status = sale.column("STATUS")  # names match whatever the case
    assert (status.rows, status.nulls, status.distinct) == (4, 0, 2)
    assert status.top == [("ok", 3), ("void", 1)] and status.all_values_shown and not status.numeric
    note = sale.column("note")
    assert (note.nulls, note.distinct, note.top) == (3, 1, [("gift", 1)])
    amount = sale.column("amount")
    assert amount.numeric and (amount.low, amount.high) == ("1.0", "9.75")
    assert sale.column("customer_id").ref == "customer.id" and sale.column("id").pk and not sale.column("id").ref
    assert sale.column("missing") is None


def test_only_the_first_rows_of_a_long_table_are_read(db, monkeypatch):
    monkeypatch.setattr(profile_mod, "SCAN_ROWS", 2)
    sale = profile(db)[1]
    assert sale.row_count == 4 and sale.sampled
    assert sale.column("status").rows == 2 and sale.column("status").top == [("ok", 1), ("void", 1)]
    assert "the first 2 of 4 rows" in profile_text(sale)


def test_long_values_are_cut_and_blobs_are_not_shown(tmp_path):
    path = tmp_path / "x.sqlite"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (body TEXT, raw BLOB)")
    conn.execute("INSERT INTO t VALUES (?, ?)", ("word " * 30, b"\x00\x01\x02"))
    conn.commit()
    conn.close()
    t = profile(path)[0]
    assert len(t.column("body").top[0][0]) == profile_mod.MAX_VALUE_LEN and t.column("body").top[0][0].endswith("…")
    assert t.column("raw").top == [("<3 bytes>", 1)]


def test_profile_text_says_what_the_model_needs(db):
    text = profile_text(profile(db)[1])
    assert text.splitlines()[0] == "Table sale (4 rows)"
    assert "- customer_id (INTEGER, references customer.id)" in text
    assert "- status (TEXT): 2 distinct; all values: 'ok' x3, 'void' x1" in text
    assert "- id (INTEGER, primary key): 4 distinct; for example 1, 2, 3, 4" in text
    assert "- amount (REAL): 4 distinct; for example 1.0, 2.5, 4.0, 9.75" in text
    assert "- note (TEXT): 1 distinct; 3 empty; for example 'gift'" in text


def test_schema_text_carries_descriptions_only_when_given(db):
    plain = schema_text(db)
    described = schema_text(db, {("sale", None): "One row per sale.\nVoided ones stay in.",
                                 ("sale", "status"): "ok or void", ("sale", "amount"): "price paid, in dollars"})
    assert "-- One row per sale. Voided ones stay in.\nCREATE TABLE \"sale\"" in described
    assert '"status" TEXT,  -- ok or void e.g. \'ok\', \'void\'' in described
    assert '"amount" REAL,  -- price paid, in dollars' in described
    assert schema_text(db, {}) == plain and "ok or void" not in plain
    assert described.replace("-- One row per sale. Voided ones stay in.\n", "").count("\n") == plain.count("\n")
