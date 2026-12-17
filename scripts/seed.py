"""Load the synthetic incident history into Hindsight (the 'memory ingestion' demo step)."""
import json, sys, pathlib
from dotenv import load_dotenv

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from faultline.memory import Memory  # noqa: E402


def format_record(r: dict) -> str:
    return (
        f"[{r['id']}] ({r['kind']}, {r['date']}) {r['title']}. "
        f"Services: {', '.join(r['services'])}. {r['narrative']}"
    )


def seed(memory: Memory | None = None, only_ids: set[str] | None = None) -> int:
    memory = memory or Memory()
    memory.ensure_bank()
    records = json.loads((ROOT / "data" / "incidents.json").read_text())
    n = 0
    for r in records:
        if only_ids and r["id"] not in only_ids:
            continue
        memory.retain(
            content=format_record(r),
            context=f"{r['kind']} record for {', '.join(r['services'])}",
            document_id=r["id"],
            tags=[r["kind"]],
        )
        n += 1
        print(f"retained {r['id']}: {r['title']}")
    return n


if __name__ == "__main__":
    print(f"Seeded {seed()} records")
