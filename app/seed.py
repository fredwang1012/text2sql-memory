"""YAML import/export for the knowledge store. knowledge/<db_id>.yaml is the human-edited source of truth;
importing upserts items by id, so an edited item gets a new version and an unchanged one is left alone."""
import argparse
from dataclasses import replace
from pathlib import Path

import yaml

from app.config import ROOT, settings
from app.embedder import get_embedder
from app.memory import CONTENT_FIELDS, STATUSES, Item, Store

KNOWLEDGE_DIR = ROOT / "knowledge"


def knowledge_path(db_id: str) -> Path:
    return KNOWLEDGE_DIR / f"{db_id}.yaml"


def load_items(path: Path) -> list[Item]:
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    db_id = doc.get("db_id")
    items, seen = [], set()
    for raw in doc.get("items") or []:
        raw = dict(raw)
        raw.setdefault("db_id", db_id)
        unknown = set(raw) - set(CONTENT_FIELDS) - {"id"}
        if unknown:
            raise ValueError(f"{raw.get('id')}: unknown fields {sorted(unknown)}")
        if raw.get("id") in seen:
            raise ValueError(f"duplicate id {raw.get('id')}")
        seen.add(raw.get("id"))
        raw["terms"] = [str(t) for t in raw.get("terms") or []]
        for key in ("title", "body", "sql"):
            if isinstance(raw.get(key), str):
                raw[key] = raw[key].strip()
        item = Item(**raw)
        item.validate()
        items.append(item)
    return items


def import_yaml(store: Store, path: Path, include_rejected: bool = False, reset_status: bool = False) -> dict[str, int]:
    """Upsert every item in the file. Returns counts of added, updated, unchanged and rejected items, and of items
    whose stored status was kept (kept_status).

    An item that was rejected (archived) in this store is left out and counted as rejected, so a reject survives the
    next import. With include_rejected it is added again; its version numbers continue from its history.

    A status raised in the store (a rule certified or approved by a person, or promoted by good answers) outranks a
    lower status in the file (certified > reviewed > draft), so a re-import never downgrades it; the item's other
    fields are still taken from the file. With reset_status the file's status wins."""
    counts = {"added": 0, "updated": 0, "unchanged": 0, "rejected": 0, "kept_status": 0}
    for item in load_items(path):
        if not include_rejected and store.is_archived(item.id):
            counts["rejected"] += 1
            continue
        if not reset_status:
            old = store.get(item.id)
            if old is not None and STATUSES.index(old.status) > STATUSES.index(item.status):
                item = replace(item, status=old.status)
                counts["kept_status"] += 1
        _, outcome = store.upsert(item)
        counts[outcome] += 1
    return counts


class _Dumper(yaml.SafeDumper):
    pass


def _str(dumper: yaml.SafeDumper, s: str):
    return dumper.represent_scalar("tag:yaml.org,2002:str", s, style="|" if "\n" in s else None)


_Dumper.add_representer(str, _str)


def dump_yaml(db_id: str, items: list[Item]) -> str:
    """The knowledge file for these items, as text."""
    rows = []
    for item in items:
        d = {"id": item.id}
        d.update({f: getattr(item, f) for f in CONTENT_FIELDS if f != "db_id"})
        if d["sql"] is None:
            del d["sql"]
        if d["scope"] == "global":
            del d["scope"]
        rows.append(d)
    return yaml.dump({"db_id": db_id, "items": rows}, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=120)


def export_yaml(store: Store, db_id: str, path: Path) -> int:
    """Write the current version of every item for db_id. Returns the number of items written."""
    items = store.list(db_id)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dump_yaml(db_id, items), encoding="utf-8")
    return len(items)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import or export knowledge YAML")
    parser.add_argument("action", choices=["import", "export"])
    parser.add_argument("--db-id", default=settings.db_id)
    parser.add_argument("--file", type=Path, default=None)
    parser.add_argument("--reset-status", action="store_true",
                        help="take each item's status from the file even if the store has a higher one")
    args = parser.parse_args()
    path = args.file or knowledge_path(args.db_id)
    with Store(settings.memory_db, embedder=get_embedder()) as store:
        if args.action == "import":
            print(import_yaml(store, path, reset_status=args.reset_status))
        else:
            print(f"wrote {export_yaml(store, args.db_id, path)} items to {path}")


if __name__ == "__main__":
    main()
