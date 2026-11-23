import json
from pathlib import Path

CASES_DIR = Path(__file__).resolve().parents[1] / "testcases"
EXAMPLES = CASES_DIR / "examples"


def main() -> None:
    wanted = set(EXAMPLES.joinpath("ids.txt").read_text().split())
    for split in ("dev", "test"):
        for line in (CASES_DIR / "tasks" / f"{split}.jsonl").open():
            task = json.loads(line)
            if task["id"] in wanted:
                EXAMPLES.joinpath(f"{task['id']}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
                wanted.discard(task["id"])
    if wanted:
        raise SystemExit(f"missing example ids: {sorted(wanted)}")


if __name__ == "__main__":
    main()
