"""Load the synthetic operational history into Hindsight."""
from __future__ import annotations

import json
import pathlib
import sys

from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from faultline.memory import Memory  # noqa: E402

DATA_PATH = ROOT / "data" / "incidents.json"


def format_record(record: dict) -> str:
    """Format a single operational record into a searchable Hindsight memory string."""
    return (
        f"[{record['id']}] ({record['kind']}, {record['date']}) {record['title']}. "
        f"Services: {', '.join(record['services'])}. {record['narrative']}"
    )


def load_records(only_ids: set[str] | None = None) -> list[dict]:
    """Read operational records from data/incidents.json, optionally filtered by ID."""
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    if not only_ids:
        return records
    return [r for r in records if r["id"] in only_ids]


def seed(
    memory: Memory | None = None,
    only_ids: set[str] | None = None,
    bank_id: str | None = None,
    force: bool = False,
) -> int:
    """Ensure the bank exists and retain missing historical records idempotently."""
    memory = memory or Memory()
    target_bank = memory.ensure_bank(bank_id=bank_id)
    records = load_records(only_ids)
    existing_ids = set() if force else memory.list_document_ids(bank_id=target_bank)
    missing = [r for r in records if r["id"] not in existing_ids]
    if not missing:
        return 0
    items = [
        {
            "content": format_record(r),
            "context": f"{r['kind']} record for {', '.join(r['services'])}",
            "document_id": r["id"],
            "tags": [r["kind"]],
        }
        for r in missing
    ]
    count = memory.retain_batch(items, bank_id=target_bank)
    for r in missing:
        print(f"retained {r['id']}: {r['title']}")
    return count


if __name__ == "__main__":
    print(f"Seeded {seed()} records")
