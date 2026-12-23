import json
import sqlite3

import pytest

from app import bird, evaluate
from app.config import settings
from app.fewshot import DocsWithShots, load_corpus, load_shots
from app.llm import Draft
from app.memory import Item
from app.pipeline import answer


def _seed_and_eval(db_id, bird_dir=None):
    return bird.split(bird.load_questions(db_id, bird_dir))


def test_one_shot_per_seed_question_and_none_from_the_eval_split(bird_dir):
    seed_qs, eval_qs = _seed_and_eval("shop", bird_dir)
    shots = load_shots("shop", bird_dir)
    assert [s.id for s in shots] == [f"shot:{q.question_id}" for q in sorted(seed_qs, key=lambda q: q.question_id)]
    assert not {s.id for s in shots} & {f"shot:{q.question_id}" for q in eval_qs}
    by_id = {q.question_id: q for q in seed_qs}
    for s in shots:
        s.validate()
        q = by_id[int(s.id.split(":")[1])]
        assert (s.kind, s.title, s.sql, s.provenance) == ("example", q.question, q.sql, f"seed:{q.question_id}")


def test_shot_body_is_the_seed_evidence_when_there_is_any(bird_dir):
    shots = {int(s.id.split(":")[1]): s for s in load_shots("shop", bird_dir)}
    with_hint = next(s for i, s in shots.items() if i % 2)  # the fixture gives odd questions an evidence string
    without = next(s for i, s in shots.items() if not i % 2)
    assert with_hint.body == f"Hint: evidence {with_hint.id.split(':')[1]}"
    assert without.body and "evidence" not in without.body


def _shot(n, question, sql="SELECT 1"):
    return Item(id=f"shot:{n}", db_id="shop", kind="example", title=question, body="No hint.", sql=sql,
                provenance=f"seed:{n}")


def _chunk(column, text):
    return Item(id=f"doc:sale.{column}", db_id="shop", kind="glossary", title=f"sale.{column}", body=text,
                provenance="docs")


def test_docs_with_shots_keeps_one_example_even_when_doc_chunks_score_higher():
    chunks = [_chunk(f"c{n}", f"average salary of the district, part {n}") for n in range(4)]
    corpus = DocsWithShots(chunks + [_shot(7, "How many loans were approved?"), _shot(8, "List the salary bands.")])
    picked = corpus.retrieve("average salary of the district", k=3)
    assert len(picked) == 3
    assert [i.id for i in picked if i.kind == "example"] == ["shot:8"]  # the closer of the two examples
    assert [i.id for i in picked[:2]] == ["doc:sale.c0", "doc:sale.c1"]


def test_docs_with_shots_does_not_add_a_second_example_or_answer_a_blank_question():
    corpus = DocsWithShots([_chunk("amount", "amount of the sale"), _shot(7, "What is the amount of the sale?")])
    assert [i.id for i in corpus.retrieve("amount of the sale", k=2)].count("shot:7") == 1
    assert corpus.retrieve("   ", k=2) == []


def test_load_corpus_builds_each_baseline_from_its_own_sources(bird_dir):
    folder = bird.db_path("shop", bird_dir).parent / "database_description"
    folder.mkdir(parents=True)
    (folder / "sale.csv").write_text(
        "original_column_name,column_name,column_description,data_format,value_description\namount,,amount,real,\n",
        encoding="utf-8")
    n_shots = len(load_shots("shop", bird_dir))
    kinds = {mode: [i.kind for i in load_corpus(mode, "shop", bird_dir=bird_dir).chunks]
             for mode in ("docs", "fewshot", "docs+shots")}
    assert kinds["docs"] == ["glossary"]
    assert kinds["fewshot"] == ["example"] * n_shots
    assert kinds["docs+shots"] == ["glossary"] + ["example"] * n_shots
    assert isinstance(load_corpus("docs+shots", "shop", bird_dir=bird_dir), DocsWithShots)
    with pytest.raises(ValueError):
        load_corpus("memory", "shop", bird_dir=bird_dir)


class EchoLLM:
    """Answers every question with a fixed query and records the items it was shown."""

    def __init__(self):
        self.seen = []

    def generate(self, question, schema_text, items):
        self.seen.append(items)
        return Draft(sql="SELECT COUNT(*) FROM sale", items_used=[i.id for i in items], assumptions="")

    def repair(self, question, schema_text, items, sql, error):
        return self.generate(question, schema_text, items)


@pytest.fixture
def shop(tmp_path):
    """data/bird with 30 'shop' questions, each with its own evidence string, plus the sqlite file and one doc chunk."""
    bird_dir = settings.data_dir / "bird"
    db_dir = bird_dir / "dev_databases" / "shop"
    (db_dir / "database_description").mkdir(parents=True)
    conn = sqlite3.connect(db_dir / "shop.sqlite")
    conn.executescript("CREATE TABLE sale (id INTEGER PRIMARY KEY, amount REAL); INSERT INTO sale VALUES (1,2.5),(2,4);")
    conn.commit()
    conn.close()
    (db_dir / "database_description" / "sale.csv").write_text(
        "original_column_name,column_name,column_description,data_format,value_description\n"
        "amount,,amount of the sale,real,\n", encoding="utf-8")
    rows = [{"question_id": i, "db_id": "shop", "question": f"How many sales are there ({i})?",
             "evidence": f"EVIDENCE-{i}-END", "SQL": "SELECT COUNT(*) FROM sale", "difficulty": "simple"}
            for i in range(30)]
    (bird_dir / "dev.json").write_text(json.dumps(rows), encoding="utf-8")
    knowledge = tmp_path / "shop.yaml"
    knowledge.write_text("db_id: shop\nitems:\n  - id: n\n    kind: metric\n    title: Sales\n    terms: [sales]\n"
                         "    body: count rows of sale\n    provenance: schema\n", encoding="utf-8")
    return knowledge


def test_fewshot_mode_shows_only_seed_examples_and_never_opens_the_store(shop):
    llm = EchoLLM()
    res = answer("How many sales are there?", "shop", "fewshot", llm=llm)
    assert res.error is None and res.rows == [(2,)]
    assert res.shown and all(i.kind == "example" and i.id.startswith("shot:") for i in res.shown)
    assert not settings.memory_db.exists()


def test_eval_questions_and_their_evidence_never_reach_the_seed_baselines(shop, monkeypatch, tmp_path):
    monkeypatch.setattr(evaluate, "knowledge_path", lambda db_id: shop)
    seed_qs, eval_qs = _seed_and_eval("shop")
    llm = EchoLLM()
    out = tmp_path / "r.json"
    assert evaluate.main(["--db", "shop", "--yes", "--modes", "fewshot", "docs+shots", "--json", str(out)], llm=llm) == 0
    shown = [i for items in llm.seen for i in items]
    text = " ".join(f"{i.title} {i.body}" for i in shown)
    assert any(f"EVIDENCE-{q.question_id}-END" in text for q in seed_qs)  # seed hints are the baseline's input
    assert not any(f"EVIDENCE-{q.question_id}-END" in text or f"({q.question_id})" in text for q in eval_qs)


def test_new_baselines_are_opt_in_and_compared_with_memory(shop, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(evaluate, "knowledge_path", lambda db_id: shop)
    out = tmp_path / "r.json"
    modes = ["schema", "fewshot", "docs+shots", "memory"]
    assert evaluate.main(["--db", "shop", "--yes", "--modes", *modes, "--json", str(out)], llm=EchoLLM()) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert list(data["results"]) == modes
    assert set(data["comparisons"]) == {"memory vs schema", "fewshot vs schema", "docs+shots vs schema",
                                        "memory vs fewshot", "memory vs docs+shots"}
    seed_n = len(_seed_and_eval("shop")[0])
    assert data["run"]["shots"] == seed_n and data["run"]["docs_chunks"] == 1
    for mode in ("fewshot", "docs+shots"):
        rows = data["results"][mode]["questions"]
        assert all(any(i.startswith("shot:") for i in r["items_shown"]) for r in rows)
        assert all(len(r["items_shown"]) <= evaluate.DEFAULT_K for r in rows)
    shown = capsys.readouterr().out
    lines = {line.split()[0]: line for line in shown.splitlines() if line.split() and line.split()[0] in modes}
    assert set(lines) == set(modes)  # every mode has its own row, long names included
    assert "memory vs docs+shots" in shown
    assert evaluate.DEFAULT_MODES == ("schema", "docs", "memory")


def test_fewshot_mode_without_seed_questions_stops_early(shop, monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "knowledge_path", lambda db_id: shop)
    monkeypatch.setattr(bird, "split", lambda questions, *a, **k: ([], questions))
    assert evaluate.main(["--db", "shop", "--yes", "--modes", "fewshot"], llm=EchoLLM()) == 1
    assert "seed" in capsys.readouterr().err


def test_alldocs_shows_the_whole_data_dictionary_whatever_the_question(bird_dir):
    folder = bird.db_path("shop", bird_dir).parent / "database_description"
    folder.mkdir(parents=True)
    (folder / "sale.csv").write_text(
        "original_column_name,column_name,column_description,data_format,value_description\n"
        "id,,sale id,integer,\namount,,amount of the sale,real,\nday,,day of the sale,date,\n", encoding="utf-8")
    corpus = load_corpus("alldocs", "shop", bird_dir=bird_dir)
    everything = ["doc:sale.id", "doc:sale.amount", "doc:sale.day"]
    assert [i.id for i in corpus.retrieve("a question that names no column", k=1)] == everything
    assert [i.id for i in corpus.retrieve("amount")] == everything  # file order, not ranked


def test_alldocs_is_compared_with_schema_and_memory_and_needs_the_description_files(shop, monkeypatch, tmp_path, capsys):
    import shutil

    monkeypatch.setattr(evaluate, "knowledge_path", lambda db_id: shop)
    out = tmp_path / "r.json"
    assert evaluate.main(["--db", "shop", "--yes", "--modes", "schema", "alldocs", "memory", "--json", str(out)],
                         llm=EchoLLM()) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert set(data["comparisons"]) == {"memory vs schema", "alldocs vs schema", "memory vs alldocs"}
    assert all(r["items_shown"] == ["doc:sale.amount"] for r in data["results"]["alldocs"]["questions"])
    assert data["run"]["docs_chunks"] == 1
    shutil.rmtree(bird.db_path("shop").parent / "database_description")
    capsys.readouterr()
    assert evaluate.main(["--db", "shop", "--yes", "--modes", "alldocs"], llm=EchoLLM()) == 1
    assert "database_description" in capsys.readouterr().err
