"""The knowledge editor: a page on this computer for reading and fixing what the model is told about a database, with
a setup chatbot that drafts the table and column descriptions and asks about the ones it could not work out.

    python -m app.editor                 # the BIRD database named by DB_ID, the configured model
    python -m app.editor --no-model      # the same without a model: drafts from names and values, no key, no cost
    python -m app.editor --demo          # a small made-up shop database, no model, its own store

The server listens on 127.0.0.1 only and has no sign-in, so it answers nothing that was not addressed to this
computer by name and refuses changes sent from another site's page.
"""
import argparse
import json
import random
import sqlite3
import sys
import traceback
import webbrowser
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from pydantic import ValidationError

from app import bird, describe
from app.config import settings
from app.describe import Describer, ModelDescriber, RuleDescriber
from app.llm import LLMRefusal, LLMTransient, LLMUnavailable, make_llm, unavailable_hint
from app.memory import KINDS, STATUSES, Item, Store
from app.profile import TableProfile, profile
from app.schema import schema_text
from app.seed import dump_yaml

WEB = Path(__file__).resolve().parent / "web"
STATIC = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}
MAX_BODY = 1_000_000
DEFAULT_PORT = 8765


@dataclass
class Response:
    status: int
    body: bytes
    content_type: str = "application/json"
    headers: dict[str, str] = field(default_factory=dict)

    def json(self):
        return json.loads(self.body)


def _json(data, status: int = 200) -> Response:
    return Response(status, json.dumps(data, ensure_ascii=False).encode("utf-8"))


def _error(status: int, message: str) -> Response:
    return _json({"error": message}, status)


class App:
    """Everything the page can ask for, as plain calls: handle() takes a request and returns a Response, so the
    tests need no socket."""

    def __init__(self, db_id: str, db_file: Path, store_path: Path, describer: Describer):
        self.db_id, self.db_file, self.store_path, self.describer = db_id, Path(db_file), Path(store_path), describer
        self._profiled: tuple[float, list[TableProfile], str] | None = None

    def _database(self) -> tuple[list[TableProfile], str]:
        """The tables with their value profiles and the schema text, read again only when the file changed."""
        stamp = self.db_file.stat().st_mtime
        if self._profiled is None or self._profiled[0] != stamp:
            self._profiled = (stamp, profile(self.db_file), schema_text(self.db_file))
        return self._profiled[1], self._profiled[2]

    def _store(self) -> Store:
        store = Store(self.store_path)
        describe.ensure_tables(store)
        return store

    def _table(self, name) -> TableProfile:
        table = next((t for t in self._database()[0] if t.name == name), None)
        if table is None:
            raise KeyError(f"table {name}")
        return table

    def _own(self, store: Store, item_id) -> Item:
        item = store.get(item_id) if isinstance(item_id, str) else None
        if item is None or item.db_id != self.db_id:
            raise KeyError(f"item {item_id}")
        return item

    # ---- reading ----

    def state(self, store: Store) -> dict:
        tables, _ = self._database()
        items = store.list(self.db_id)
        by_id = {i.id: i for i in items}
        related = describe.related_items(items, tables)
        questions = describe.open_questions(store, self.db_id)
        asked = {q.item_id: q for q in questions}
        out, described, reviewed, total = [], 0, 0, 0
        for t in tables:
            columns = []
            for c in t.columns:
                item = by_id.get(describe.column_id(self.db_id, t.name, c.name))
                total += 1
                described += item is not None
                reviewed += item is not None and item.status != "draft"
                q = asked.get(describe.column_id(self.db_id, t.name, c.name))
                columns.append({
                    **asdict(c), "all_values_shown": c.all_values_shown,
                    "item": asdict(item) if item else None,
                    "question": asdict(q) if q else None,
                    "related": [{"id": i.id, "kind": i.kind, "title": i.title, "status": i.status}
                                for i in related.get((t.name, c.name), [])]})
            table_item = by_id.get(describe.table_id(self.db_id, t.name))
            out.append({"name": t.name, "row_count": t.row_count, "sampled": t.sampled,
                        "item": asdict(table_item) if table_item else None, "columns": columns})
        return {
            "db_id": self.db_id, "db_file": self.db_file.name, "describer": self.describer.name,
            "uses_model": self.describer.wording_source is not None,
            "tables": out,
            "rules": [asdict(i) for i in items if not describe.is_description(i.id)],
            "kinds": list(KINDS), "statuses": list(STATUSES),
            "counts": {"columns": total, "described": described, "reviewed": reviewed, "questions": len(questions)},
            "questions": [asdict(q) for q in questions],
            "chat": describe.chat_log(store, self.db_id),
        }

    def _export(self, store: Store, name: str, reviewed_only: bool) -> Response:
        tables, _ = self._database()
        if name == "knowledge.yaml":
            items = [i for i in store.list(self.db_id) if not (reviewed_only and i.status == "draft")]
            text, kind = dump_yaml(self.db_id, items), "application/yaml"
        else:
            found = describe.descriptions(store, self.db_id, tables, reviewed_only)
            text, kind = schema_text(self.db_file, found) + "\n", "application/sql"
        filename = f"{self.db_id}-{name}"
        return Response(200, text.encode("utf-8"), f"{kind}; charset=utf-8",
                        {"Content-Disposition": f'attachment; filename="{filename}"'})

    # ---- changing ----

    def _draft(self, store: Store, body: dict) -> dict:
        _, schema = self._database()
        return describe.draft_table(store, self.describer, self.db_id, self._table(body.get("table")), schema,
                                    redo=bool(body.get("redo")))

    def _describe(self, store: Store, body: dict) -> None:
        table, column = self._table(body.get("table")), body.get("column")
        if column is not None:
            col = table.column(column) if isinstance(column, str) else None
            if col is None:
                raise KeyError(f"column {table.name}.{column}")
            column = col.name
        terms = body.get("terms")
        if terms is not None and not (isinstance(terms, list) and all(isinstance(t, str) for t in terms)):
            raise ValueError("terms must be a list of words")
        item = describe.save_description(store, self.db_id, table.name, column, str(body.get("body") or ""),
                                         ["user"], terms, status="reviewed")
        describe.close_for_item(store, self.db_id, item.id)

    def _new_rule_id(self, store: Store) -> str:
        n = 1
        while store.get(f"ed-{self.db_id}-{n}") is not None or store.is_archived(f"ed-{self.db_id}-{n}"):
            n += 1
        return f"ed-{self.db_id}-{n}"

    def _rule(self, store: Store, body: dict) -> None:
        """Add a rule a person wrote, or save their edit of one. Descriptions are edited in the table view."""
        fields = {}
        for key in ("kind", "title", "body", "status"):
            if key in body:
                fields[key] = str(body[key]).strip()
        if "terms" in body:
            if not (isinstance(body["terms"], list) and all(isinstance(t, str) for t in body["terms"])):
                raise ValueError("terms must be a list of words")
            fields["terms"] = [t.strip() for t in body["terms"] if t.strip()]
        if "sql" in body:
            fields["sql"] = str(body["sql"] or "").strip() or None
        for key in ("title", "body"):
            if key in fields and not fields[key]:
                raise ValueError(f"the {key} cannot be empty")
        if body.get("id"):
            old = self._own(store, body["id"])
            if describe.is_description(old.id):
                raise ValueError("edit a table or column description in the table view")
            store.update(old.id, **fields, provenance=describe._merge_sources(old.provenance, ["user"]))
            return
        if not fields.get("title") or not fields.get("body"):
            raise ValueError("a rule needs a title and a body")
        store.add(Item(id=self._new_rule_id(store), db_id=self.db_id, kind=fields.get("kind", "convention"),
                       title=fields["title"], terms=fields.get("terms", []), body=fields["body"],
                       sql=fields.get("sql"), provenance="user", status=fields.get("status", "reviewed")))

    def _status(self, store: Store, body: dict) -> None:
        item = self._own(store, body.get("id"))
        if body.get("status") not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}")
        store.update(item.id, status=body["status"])

    def _reject(self, store: Store, body: dict) -> None:
        item = self._own(store, body.get("id"))
        store.archive(item.id)
        describe.close_for_item(store, self.db_id, item.id)

    def _answer(self, store: Store, body: dict) -> dict:
        q = describe.question(store, body.get("question_id")) if isinstance(body.get("question_id"), int) else None
        if q is None or q.db_id != self.db_id:
            raise KeyError("question")
        turn = describe.answer(store, self.describer, self.db_id, self._table(q.table), q.id, str(body.get("text") or ""))
        return {"reply": turn.reply, "changed": turn.changed}

    def _skip(self, store: Store, body: dict) -> None:
        q = describe.question(store, body.get("question_id")) if isinstance(body.get("question_id"), int) else None
        if q is None or q.db_id != self.db_id:
            raise KeyError("question")
        describe.skip(store, q.id)

    def _ask(self, store: Store, body: dict) -> None:
        describe.ask_about(store, self.db_id, self._table(body.get("table")), str(body.get("column") or ""))

    def handle(self, method: str, target: str, body: dict | None = None) -> Response:
        url = urlsplit(target)
        query = parse_qs(url.query)
        path = url.path
        if method == "GET" and path in STATIC:
            name, kind = STATIC[path]
            return Response(200, (WEB / name).read_bytes(), f"{kind}; charset=utf-8", {"Cache-Control": "no-store"})
        posts = {"/api/draft": self._draft, "/api/describe": self._describe, "/api/rule": self._rule,
                 "/api/status": self._status, "/api/reject": self._reject, "/api/chat/answer": self._answer,
                 "/api/chat/skip": self._skip, "/api/chat/ask": self._ask}
        try:
            with self._store() as store:
                if method == "GET" and path == "/api/state":
                    return _json(self.state(store))
                if method == "GET" and path == "/api/history":
                    item = self._own(store, (query.get("id") or [None])[0])
                    return _json({"versions": [asdict(v) for v in store.history(item.id)] + [asdict(item)]})
                if method == "GET" and path in ("/api/export/knowledge.yaml", "/api/export/schema.sql"):
                    return self._export(store, path.rsplit("/", 1)[1], (query.get("reviewed") or ["0"])[0] == "1")
                if method == "POST" and path in posts:
                    if not isinstance(body, dict):
                        return _error(400, "send a JSON object")
                    result = posts[path](store, body)
                    return _json({"result": result, "state": self.state(store)})
        except KeyError as e:
            return _error(404, f"not found: {e.args[0] if e.args else ''}")
        except ValidationError:  # a reply that broke off or did not fit what was asked for; it is a ValueError too
            return _error(502, "The model's reply could not be read. Nothing was saved; try again.")
        except ValueError as e:
            return _error(400, str(e))
        except LLMUnavailable:
            return _error(503, unavailable_hint() + " Or start the editor with --no-model.")
        except (LLMTransient, LLMRefusal) as e:
            return _error(502, f"{e}. Nothing was saved; try again.")
        return _error(404, "not found")


def make_handler(app: App, port: int) -> type[BaseHTTPRequestHandler]:
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {f"http://{h}" for h in hosts}

    class Handler(BaseHTTPRequestHandler):
        server_version = "knowledge-editor"

        def log_message(self, format, *args):  # noqa: A002  (the base class names it)
            pass

        def _send(self, response: Response) -> None:
            self.send_response(response.status)
            self.send_header("Content-Type", response.content_type)
            self.send_header("Content-Length", str(len(response.body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in response.headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(response.body)

        def _answer(self, method: str, body=None) -> Response:
            try:
                return app.handle(method, self.path, body)
            except Exception as e:  # the page gets a reason it can show; the terminal gets the traceback
                traceback.print_exc()
                return _error(500, f"The editor hit an error ({type(e).__name__}). The terminal it runs in has the details.")

        def _addressed_here(self) -> bool:
            # a page on another site can reach 127.0.0.1 under a name of its own (DNS rebinding); it cannot fake Host
            return self.headers.get("Host") in hosts

        def do_GET(self):  # noqa: N802
            if not self._addressed_here():
                return self._send(_error(403, "this editor only answers on 127.0.0.1"))
            self._send(self._answer("GET"))

        def do_POST(self):  # noqa: N802
            origin = self.headers.get("Origin")
            if not self._addressed_here() or (origin is not None and origin not in origins):
                return self._send(_error(403, "this editor only takes changes from its own page"))
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                return self._send(_error(415, "send JSON"))
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 <= length <= MAX_BODY:
                return self._send(_error(413, "request too large"))
            try:
                body = json.loads(self.rfile.read(length) or b"null")
            except ValueError:
                return self._send(_error(400, "that is not JSON"))
            self._send(self._answer("POST", body))

    return Handler


def serve(app: App, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    """A server for the app on 127.0.0.1. port 0 picks a free one (see server.server_port)."""
    server = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    server.RequestHandlerClass = make_handler(app, server.server_port)
    return server


# ---- the demo database ------------------------------------------------------------------------------------------

def build_demo_db(path: Path) -> Path:
    """A small made-up shop database whose column names and codes need explaining, like a real one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    rng = random.Random(7)
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, seg TEXT, region_cd TEXT, joined TEXT,
                               is_active INTEGER);
        CREATE TABLE product (id INTEGER PRIMARY KEY, sku TEXT, title TEXT, cat INTEGER, price INTEGER, k REAL);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customer(id), placed TEXT,
                             status INTEGER, chan TEXT, total INTEGER);
        CREATE TABLE order_line (order_id INTEGER REFERENCES orders(id), product_id INTEGER REFERENCES product(id),
                                 qty INTEGER, disc INTEGER);
    """)
    first = ["Ada", "Bao", "Chidi", "Dana", "Emeka", "Farah", "Goran", "Hana", "Ivo", "Jun"]
    last = ["Okafor", "Lindqvist", "Marchetti", "Novak", "Tanaka", "Reyes"]
    for i in range(1, 41):
        conn.execute("INSERT INTO customer VALUES (?, ?, ?, ?, ?, ?)",
                     (i, f"{rng.choice(first)} {rng.choice(last)}", rng.choice("AABBBC"), rng.choice("NSEW"),
                      f"20{rng.randint(19, 25)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}", rng.choice((1, 1, 1, 0))))
    goods = ["Oolong tea", "Filter coffee", "Oat biscuits", "Dark chocolate", "Olive oil", "Sea salt", "Rye bread",
             "Honey", "Green tea", "Espresso beans", "Almonds", "Fig jam"]
    for i, title in enumerate(goods, start=1):
        conn.execute("INSERT INTO product VALUES (?, ?, ?, ?, ?, ?)",
                     (i, f"SKU-{1000 + i * 7}", title, rng.randint(1, 4), rng.randrange(199, 1999, 50), rng.choice((0.05, 0.13))))
    for i in range(1, 201):
        lines = [(i, rng.randint(1, len(goods)), rng.randint(1, 5), rng.choice((0, 0, 0, 10, 25)))
                 for _ in range(rng.randint(1, 4))]
        conn.executemany("INSERT INTO order_line VALUES (?, ?, ?, ?)", lines)
        conn.execute("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)",
                     (i, rng.randint(1, 40), f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
                      rng.choice((1, 2, 2, 2, 3, 4)), rng.choice("WWSP"), rng.randrange(500, 20000, 25)))
    conn.commit()
    conn.close()
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.editor", description=__doc__.split("\n\n")[0])
    parser.add_argument("--db-id", default=settings.db_id, help="the BIRD database to describe")
    parser.add_argument("--db-file", type=Path, default=None,
                        help="any SQLite file instead of a BIRD database; its name becomes the database id")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-model", action="store_true",
                        help="draft from names and values and record answers as typed: no model, no key, no cost")
    parser.add_argument("--demo", action="store_true",
                        help="a small made-up shop database with its own store, without a model")
    parser.add_argument("--open", action="store_true", help="open the page in the browser")
    args = parser.parse_args(argv)

    if args.demo:
        db_id, store_path = "demo", settings.data_dir / "demo" / "memory.db"
        db_file = settings.data_dir / "demo" / "demo.sqlite"
        if not db_file.is_file():  # kept from run to run, so the descriptions in its store still fit it
            build_demo_db(db_file)
    elif args.db_file is not None:
        db_id, db_file, store_path = args.db_file.stem, args.db_file, settings.memory_db
    else:
        db_id, db_file, store_path = args.db_id, bird.db_path(args.db_id), settings.memory_db
    if not db_file.is_file():
        print(f"No database at {db_file}. " + ("Check --db-file." if args.db_file else bird.MISSING_MESSAGE),
              file=sys.stderr)
        return 1
    describer = RuleDescriber() if args.demo or args.no_model else ModelDescriber(make_llm())
    try:
        server = serve(App(db_id, db_file, store_path, describer), args.port)
    except OSError as e:
        print(f"Could not listen on port {args.port}: {e}. Try --port with another number.", file=sys.stderr)
        return 1
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Knowledge editor for {db_id} at {url}  (Ctrl+C stops it)")
    print(f"Descriptions are written by: {describer.name}")
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
