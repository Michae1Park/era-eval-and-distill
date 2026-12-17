import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

FUNCTION = re.compile(r"<function=([^>\n]+)>")


def kind(text: str) -> str:
    names = FUNCTION.findall(text)
    return "answer" if "answer" in names else "call" if names else "text"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("fixes", type=Path, help="filtered teacher-fix pairs from build_dpo.py / filter_dpo.py")
    ap.add_argument("--replay", type=Path, help="SFT conversations to mix in (e.g. sft-core.jsonl)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-task", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pairs = [json.loads(line) for line in args.fixes.open()]
    funnel = [("Teacher fixes", len(pairs))]
    kept = [p for p in pairs if not (kind(p["rejected"]) == "answer" and kind(p["chosen"]) != "answer")]
    funnel.append(("Student answered, teacher did not (dropped)", len(kept)))

    rng = random.Random(args.seed)
    by_task = defaultdict(list)
    for p in kept:
        by_task[p["task_id"]].append(p)
    capped = []
    for task in sorted(by_task):
        rng.shuffle(by_task[task])
        capped += by_task[task][:args.per_task]
    funnel.append((f"At most {args.per_task} per task", len(capped)))

    rows = [{"task_id": p["task_id"], "sample": p["sample"], "mode": p["mode"], "source": "teacher_fix",
             "reason": p["reason"], "kind": kind(p["chosen"]), "prompt": p["prompt"], "completion": p["chosen"]}
            for p in capped]
    replay = [r | {"source": "replay"} for r in map(json.loads, args.replay.open())] if args.replay else []
    rng.shuffle(rows := rows + replay)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    fixes = [r for r in rows if r["source"] == "teacher_fix"]
    for name, n in funnel:
        print(f"{name}: {n}")
    print(f"-> {len(fixes)} fix steps from {len({r['task_id'] for r in fixes})} tasks + {len(replay)} replay conversations"
          f" -> {args.out}")
    print("fixes by kind:", dict(Counter(r["kind"] for r in fixes)))
    print("fixes by reason:", dict(Counter(r["reason"] for r in fixes)))
    print("fixes by mode:", dict(Counter(r["mode"] for r in fixes)))


if __name__ == "__main__":
    main()
