import json
import sqlite3
import threading
import urllib.error
import urllib.request

import pytest

from app import describe, editor
from app.config import settings
from app.describe import ColumnDraft, ModelDescriber, RuleDescriber, TableDraft
from app.editor import App, build_demo_db, serve
from app.llm import LLMTransient, LLMUnavailable
from app.memory import Item, Store
from app.seed import load_items


@pytest.fixture
def app(tmp_path):
    return App("demo", build_demo_db(tmp_path / "demo.sqlite"), tmp_path / "mem.db", RuleDescriber())


def _post(app, path, body):
    response = app.handle("POST", path, body)
    return response.status, response.json()


def _state(app):
    return app.handle("GET", "/api/state").json()


def _column(state, table, column):
    t = next(t for t in state["tables"] if t["name"] == table)
    return next(c for c in t["columns"] if c["name"] == column)


def _draft_all(app):
    for table in ("customer", "order_line", "orders", "product"):
        status, data = _post(app, "/api/draft", {"table": table})
        assert status == 200
    return data["state"]


@pytest.fixture
def server(app):
    srv = serve(app, 0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()
    thread.join(timeout=5)


def _http(server, path, body=None, headers=None, raw=None):
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", data=data,
                                     headers=headers if headers is not None else {"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy: it is this machine
    try:
        with opener.open(request, timeout=10) as response:
            return response.status, response.read(), response.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


def test_the_demo_database_is_the_same_every_time(tmp_path):
    def rows(path, sql):
        conn = sqlite3.connect(path)
        try:
            return conn.execute(sql).fetchall()
        finally:
            conn.close()

    a, b = build_demo_db(tmp_path / "a.sqlite"), build_demo_db(tmp_path / "b.sqlite")
    orders = [rows(p, "SELECT * FROM orders ORDER BY id") for p in (a, b)]
    assert orders[0] == orders[1] and len(orders[0]) == 200
    build_demo_db(a)  # building over an existing file starts again instead of failing
    assert rows(a, "SELECT COUNT(*) FROM customer") == [(40,)]


def test_state_of_an_empty_store_shows_every_column_undescribed(app):
    state = _state(app)
    assert state["db_id"] == "demo" and state["uses_model"] is False and "no model" in state["describer"]
    assert [t["name"] for t in state["tables"]] == ["customer", "order_line", "orders", "product"]
    assert state["counts"] == {"columns": 22, "described": 0, "reviewed": 0, "questions": 0}
    status = _column(state, "orders", "status")
    assert status["item"] is None and status["question"] is None and status["related"] == []
    assert status["all_values_shown"] and [v for v, _ in status["top"]] == ["2", "1", "3", "4"]
    assert _column(state, "orders", "customer_id")["ref"] == "customer.id"
    assert state["rules"] == [] and state["chat"] == [] and "example" in state["kinds"]


def test_draft_then_interview_then_export(app):
    status, data = _post(app, "/api/draft", {"table": "orders"})
    assert status == 200 and data["result"] == {"added": 7, "replaced": 0, "kept": 0, "questions": 2}
    state = _draft_all(app)
    assert state["counts"] == {"columns": 22, "described": 22, "reviewed": 0, "questions": 6}
    asked = [(q["table"], q["column"]) for q in state["questions"]]
    assert asked == [("orders", "status"), ("orders", "chan"), ("customer", "seg"), ("customer", "region_cd"),
                     ("product", "cat"), ("product", "k")]
    first = state["questions"][0]
    assert _column(state, "orders", "status")["question"]["id"] == first["id"]

    status, data = _post(app, "/api/chat/answer", {"question_id": first["id"], "text": "1 placed, 2 shipped, 3 cancelled, 4 refunded"})
    assert status == 200 and data["result"] == {"reply": "Saved for orders.status.", "changed": ["col:demo/orders.status"]}
    column = _column(data["state"], "orders", "status")
    assert column["item"]["body"] == "1 placed, 2 shipped, 3 cancelled, 4 refunded." and column["question"] is None
    assert column["item"]["status"] == "reviewed" and data["state"]["counts"]["reviewed"] == 1
    assert [m["role"] for m in data["state"]["chat"]] == ["bot", "user", "bot"]

    status, data = _post(app, "/api/chat/skip", {"question_id": data["state"]["questions"][0]["id"]})
    assert status == 200 and data["state"]["counts"]["questions"] == 4
    status, data = _post(app, "/api/chat/ask", {"table": "orders", "column": "total"})
    assert data["state"]["questions"][0]["text"] == "What should I know about orders.total?"

    reviewed = app.handle("GET", "/api/export/schema.sql?reviewed=1")
    assert reviewed.headers["Content-Disposition"] == 'attachment; filename="demo-schema.sql"'
    text = reviewed.body.decode()
    assert '"status" INTEGER,  -- 1 placed, 2 shipped, 3 cancelled, 4 refunded.' in text
    assert "Points at customer.id" not in text  # still a draft
    assert "Points at customer.id" in app.handle("GET", "/api/export/schema.sql").body.decode()
    yaml_out = app.handle("GET", "/api/export/knowledge.yaml?reviewed=1")
    assert yaml_out.headers["Content-Disposition"] == 'attachment; filename="demo-knowledge.yaml"'
    path = app.store_path.parent / "out.yaml"
    path.write_bytes(yaml_out.body)
    assert [i.id for i in load_items(path)] == ["col:demo/orders.status"]
    path.write_bytes(app.handle("GET", "/api/export/knowledge.yaml").body)
    assert len(load_items(path)) == 26  # 22 columns and 4 tables


def test_describing_by_hand_marks_reviewed_and_settles_the_question(app):
    _draft_all(app)
    status, data = _post(app, "/api/describe", {"table": "orders", "column": "CHAN", "body": "W web, S store, P phone.",
                                                "terms": ["Channel"]})
    assert status == 200
    column = _column(data["state"], "orders", "chan")
    assert (column["item"]["body"], column["item"]["status"], column["item"]["provenance"], column["item"]["terms"]) == (
        "W web, S store, P phone.", "reviewed", "schema+data+user", ["channel"])
    assert column["question"] is None and data["state"]["counts"]["questions"] == 5
    status, data = _post(app, "/api/describe", {"table": "orders", "column": None, "body": "One row per order."})
    assert status == 200 and data["state"]["tables"][2]["item"]["body"] == "One row per order."
    assert _post(app, "/api/describe", {"table": "orders", "column": "chan", "body": " "})[0] == 400
    assert _post(app, "/api/describe", {"table": "orders", "column": "nope", "body": "x"})[0] == 404
    assert _post(app, "/api/describe", {"table": "nope", "column": None, "body": "x"})[0] == 404
    assert _post(app, "/api/describe", {"table": "orders", "column": "chan", "body": "x", "terms": "web"})[0] == 400

    history = app.handle("GET", "/api/history?id=col:demo/orders.chan").json()["versions"]
    assert [v["version"] for v in history] == [1, 2] and history[0]["status"] == "draft"


def test_rules_can_be_added_edited_approved_and_removed(app):
    status, data = _post(app, "/api/rule", {"kind": "metric", "title": " Revenue ", "terms": ["revenue", " "],
                                            "body": "Sum of orders.total for status 1 or 2.",
                                            "sql": "SELECT SUM(total) FROM orders WHERE status IN (1, 2)"})
    assert status == 200
    rule = data["state"]["rules"][0]
    assert (rule["id"], rule["kind"], rule["title"], rule["terms"], rule["provenance"], rule["status"]) == (
        "ed-demo-1", "metric", "Revenue", ["revenue"], "user", "reviewed")
    related = _column(data["state"], "orders", "total")["related"]
    assert related == [{"id": "ed-demo-1", "kind": "metric", "title": "Revenue", "status": "reviewed"}]

    status, data = _post(app, "/api/rule", {"id": "ed-demo-1", "body": "Sum of orders.total, cancelled left out.", "sql": ""})
    rule = data["state"]["rules"][0]
    assert (rule["body"], rule["sql"], rule["version"], rule["title"]) == (
        "Sum of orders.total, cancelled left out.", None, 2, "Revenue")
    assert _post(app, "/api/status", {"id": "ed-demo-1", "status": "certified"})[1]["state"]["rules"][0]["status"] == "certified"
    assert _post(app, "/api/status", {"id": "ed-demo-1", "status": "done"})[0] == 400
    assert _post(app, "/api/rule", {"title": "No body"})[0] == 400
    assert _post(app, "/api/rule", {"id": "ed-demo-1", "title": " "})[0] == 400
    assert _post(app, "/api/rule", {"kind": "nonsense", "title": "t", "body": "b"})[0] == 400
    assert _post(app, "/api/rule", {"id": "ed-demo-1", "terms": "revenue"})[0] == 400
    assert _post(app, "/api/rule", {"id": "missing", "body": "b"})[0] == 404

    status, data = _post(app, "/api/reject", {"id": "ed-demo-1"})
    assert status == 200 and data["state"]["rules"] == []
    _post(app, "/api/rule", {"title": "Second", "body": "b"})
    assert _state(app)["rules"][0]["id"] == "ed-demo-2"  # a removed rule's id is not handed out again


def test_descriptions_are_not_edited_as_rules_and_removing_one_closes_its_question(app):
    _draft_all(app)
    assert _post(app, "/api/rule", {"id": "col:demo/orders.chan", "title": "x"})[0] == 400
    status, data = _post(app, "/api/reject", {"id": "col:demo/orders.chan"})
    column = _column(data["state"], "orders", "chan")
    assert column["item"] is None and column["question"] is None and data["state"]["counts"]["described"] == 21
    status, data = _post(app, "/api/draft", {"table": "orders"})  # drafting fills the gap again
    assert data["result"]["added"] == 1 and _column(data["state"], "orders", "chan")["item"]["version"] == 2


def test_another_databases_items_and_questions_are_out_of_reach(app):
    with Store(app.store_path) as store:
        describe.ensure_tables(store)
        store.add(Item(id="other-1", db_id="other", kind="glossary", title="t", body="b", provenance="user"))
        store.conn.execute("INSERT INTO setup_questions (db_id, item_id, tbl, col, question, confidence, state, created)"
                           " VALUES ('other', 'x', 'orders', 'chan', 'q', 'low', 'open', '')")
        store.conn.commit()
    assert _state(app)["rules"] == [] and _state(app)["questions"] == []
    assert _post(app, "/api/status", {"id": "other-1", "status": "certified"})[0] == 404
    assert _post(app, "/api/reject", {"id": "other-1"})[0] == 404
    assert app.handle("GET", "/api/history?id=other-1").status == 404
    assert _post(app, "/api/chat/answer", {"question_id": 1, "text": "x"})[0] == 404
    assert _post(app, "/api/chat/skip", {"question_id": 1})[0] == 404
    assert _post(app, "/api/chat/skip", {"question_id": "1"})[0] == 404


def test_model_trouble_is_reported_and_saves_nothing(app):
    class Down:
        def __init__(self, error):
            self.error = error

        def structured(self, *a):
            raise self.error

    app.describer = ModelDescriber(Down(LLMUnavailable("no key")), name="fake model")
    status, data = _post(app, "/api/draft", {"table": "orders"})
    assert status == 503 and "--no-model" in data["error"]
    app.describer = ModelDescriber(Down(LLMTransient("the API answered HTTP 529")), name="fake model")
    status, data = _post(app, "/api/draft", {"table": "orders"})
    assert status == 502 and data["error"] == "the API answered HTTP 529. Nothing was saved; try again."
    state = _state(app)
    assert state["counts"]["described"] == 0 and state["uses_model"] is True and state["describer"] == "fake model"


def test_an_unreadable_reply_and_an_unexpected_error_still_answer_in_json(app, server, capsys):
    class Garbled:
        def structured(self, system, text, output):
            return output.model_validate_json('{"table_description": "cut off')

    app.describer = ModelDescriber(Garbled(), name="fake model")
    status, data = _post(app, "/api/draft", {"table": "orders"})
    assert status == 502 and "could not be read" in data["error"]

    class Broken:
        def structured(self, system, text, output):
            raise RuntimeError("boom")

    app.describer = ModelDescriber(Broken(), name="fake model")
    status, body, _ = _http(server, "/api/draft", {"table": "orders"})
    assert status == 500 and "RuntimeError" in json.loads(body)["error"]
    assert "boom" in capsys.readouterr().err  # the traceback goes to the terminal
    assert _http(server, "/api/state")[0] == 200  # and the server carries on


def test_a_model_draft_goes_through_the_same_door(app):
    class Scripted:
        def structured(self, system, text, output):
            return TableDraft(table_description="Goods on sale.", columns=[
                ColumnDraft(column="k", description="Unclear.", terms=[], confidence="low",
                            question="What is product.k?")])

    app.describer = ModelDescriber(Scripted(), name="fake model")
    status, data = _post(app, "/api/draft", {"table": "product"})
    assert data["result"] == {"added": 2, "replaced": 0, "kept": 0, "questions": 1}
    assert _column(data["state"], "product", "k")["item"]["provenance"] == "llm"


def test_unknown_paths_and_bad_bodies(app):
    assert app.handle("GET", "/api/nope").status == 404
    assert app.handle("GET", "/../config.py").status == 404
    assert app.handle("POST", "/api/draft", None).status == 400
    assert app.handle("POST", "/api/draft", ["orders"]).status == 400
    assert _post(app, "/api/draft", {"table": "nope"})[0] == 404
    assert _post(app, "/api/chat/ask", {"table": "orders", "column": "nope"})[0] == 404
    for path in ("/", "/app.js", "/style.css"):
        page = app.handle("GET", path)
        assert page.status == 200 and len(page.body) > 500


def test_the_page_and_a_change_work_over_http(server):
    status, body, headers = _http(server, "/")
    assert status == 200 and b"Knowledge editor" in body and headers["Content-Type"].startswith("text/html")
    assert headers["X-Content-Type-Options"] == "nosniff"
    status, body, _ = _http(server, "/api/draft", {"table": "orders"})
    assert status == 200 and json.loads(body)["result"]["added"] == 7
    status, body, _ = _http(server, "/api/state")
    assert json.loads(body)["counts"]["described"] == 6


def test_requests_from_elsewhere_are_refused(server):
    port = server.server_port
    own = {"Content-Type": "application/json"}
    assert _http(server, "/api/state", headers={"Host": "evil.example"})[0] == 403  # a rebound name
    assert _http(server, "/api/state", headers={"Host": f"localhost:{port}"})[0] == 200
    draft = {"table": "orders"}
    assert _http(server, "/api/draft", draft, {**own, "Origin": "http://evil.example"})[0] == 403
    assert _http(server, "/api/draft", draft, {**own, "Host": "evil.example"})[0] == 403
    assert _http(server, "/api/draft", draft, {**own, "Origin": f"http://127.0.0.1:{port}"})[0] == 200
    assert _http(server, "/api/draft", draft, {"Content-Type": "text/plain"})[0] == 415  # what a plain form can send
    assert _http(server, "/api/draft", raw=b"{not json", headers=own)[0] == 400
    too_long = {**own, "Content-Length": str(editor.MAX_BODY + 1)}  # refused on the header, before anything is read
    assert _http(server, "/api/draft", raw=b"{}", headers=too_long)[0] == 413


def test_main_says_when_the_database_is_missing(capsys, tmp_path):
    assert editor.main(["--db-id", "shop"]) == 1
    assert "BIRD data not found" in capsys.readouterr().err
    assert editor.main(["--db-file", str(tmp_path / "nope.sqlite")]) == 1
    assert "Check --db-file" in capsys.readouterr().err


def test_main_serves_the_demo_from_its_own_store(monkeypatch, capsys):
    served = {}

    class Server:
        server_port = 4321

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            served["closed"] = True

    def fake_serve(app, port):
        served.update(app=app, port=port)
        return Server()

    monkeypatch.setattr(editor, "serve", fake_serve)
    assert editor.main(["--demo", "--port", "4321"]) == 0
    app = served["app"]
    assert app.db_id == "demo" and isinstance(app.describer, RuleDescriber) and served["closed"]
    assert app.store_path == settings.data_dir / "demo" / "memory.db" != settings.memory_db
    assert app.db_file.is_file() and "http://127.0.0.1:4321/" in capsys.readouterr().out
