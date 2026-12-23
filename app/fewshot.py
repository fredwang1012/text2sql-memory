"""Baselines built from the raw seed split: the same questions, evidence and SQL the hand-written knowledge was
allowed to read, used as they are with no curation.

fewshot shows the model the seed questions closest to the one asked, each with its evidence and gold SQL (dynamic
few-shot). docs+shots searches the data-dictionary chunks and those examples together. If typed memory does not beat
these, its gain comes from having seen the seed split, not from typing or curating what it saw.
"""
from pathlib import Path

from app import bird
from app.config import settings
from app.docs import AllDocs, Docs, load_chunks
from app.memory import Item
from app.retrieve import DEFAULT_K

FEWSHOT = "fewshot"
DOCS_SHOTS = "docs+shots"
ALL_DOCS = "alldocs"
CORPUS_MODES = ("docs", ALL_DOCS, FEWSHOT, DOCS_SHOTS)  # modes whose items come from a fixed set built from files
CHUNK_MODES = ("docs", ALL_DOCS, DOCS_SHOTS)  # those that need the data-dictionary files
SHOT_MODES = (FEWSHOT, DOCS_SHOTS)  # those that need seed-split questions


def shot(q: bird.Question) -> Item:
    """A solved question as an example: the question, its evidence as a hint and its gold SQL."""
    return Item(id=f"shot:{q.question_id}", db_id=q.db_id, kind="example", title=q.question,
                body=f"Hint: {q.evidence}" if q.evidence else "No hint.", sql=q.sql,
                provenance=f"seed:{q.question_id}")


def load_shots(db_id: str, bird_dir: Path | None = None) -> list[Item]:
    """One example per seed-split question, ordered by question id. Eval-split questions are never read."""
    seed_qs, _ = bird.split(bird.load_questions(db_id, bird_dir))
    return [shot(q) for q in sorted(seed_qs, key=lambda q: q.question_id)]


class DocsWithShots(Docs):
    """Doc chunks and seed examples in one index. Like memory retrieval, a result always holds an example when any
    exist, so this baseline is never left without one where memory would have one."""

    def retrieve(self, question: str, k: int = DEFAULT_K) -> list[Item]:
        picked = super().retrieve(question, k)
        if not question.strip() or k <= 0 or any(i.kind == "example" for i in picked):
            return picked
        scores = self.index.scores(question)
        shots = [(-float(scores[n]), n) for n, i in enumerate(self.chunks) if i.kind == "example"]
        if not shots:
            return picked
        return picked[:k - 1] + [self.chunks[min(shots)[1]]]


def build_corpus(mode: str, chunks: list[Item], shots: list[Item], embedder=None) -> Docs:
    """The items a corpus mode draws on: doc chunks searched (docs) or all shown (alldocs), seed examples (fewshot)
    or chunks and examples together (docs+shots)."""
    if mode == "docs":
        return Docs(chunks, embedder)
    if mode == ALL_DOCS:
        return AllDocs(chunks)  # nothing is searched, so nothing is embedded
    if mode == FEWSHOT:
        return Docs(shots, embedder)
    if mode == DOCS_SHOTS:
        return DocsWithShots(chunks + shots, embedder)
    raise ValueError(f"mode must be one of {CORPUS_MODES}, got {mode!r}")


def load_corpus(mode: str, db_id: str, embedder=None, bird_dir: Path | None = None) -> Docs:
    """build_corpus from the BIRD files, reading only what the mode uses."""
    bird_dir = bird_dir or settings.bird_dir
    chunks = load_chunks(db_id, bird_dir) if mode in CHUNK_MODES else []
    shots = load_shots(db_id, bird_dir) if mode in SHOT_MODES else []
    return build_corpus(mode, chunks, shots, embedder)
