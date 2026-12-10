import argparse
import json
import re
from collections import Counter
from pathlib import Path

CALL = re.compile(r"<function=([^>\n]+)>(.*?)</function>", re.S)
PARAMETER = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)


def calls(text: str) -> list[tuple[str, dict]]:
    return [(name, dict(PARAMETER.findall(body))) for name, body in CALL.findall(text)]


def drops_arguments(pair: dict) -> bool:
    chosen, rejected = calls(pair["chosen"]), calls(pair["rejected"])
    if len(chosen) != 1 or len(rejected) != 1 or chosen[0][0] != rejected[0][0]:
        return False
    kept, original = chosen[0][1], rejected[0][1]
    return kept != original and all(original.get(k) == v for k, v in kept.items())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    pairs = [json.loads(line) for line in args.data.open()]
    kept = [p for p in pairs if not drops_arguments(p)]
    with args.out.open("w") as f:
        for p in kept:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    dropped = Counter(p["task_id"] for p in pairs if drops_arguments(p))
    print(f"{len(pairs)} -> {len(kept)} pairs; dropped {len(pairs) - len(kept)} where the chosen call only drops "
          f"arguments of the rejected one; top tasks {dropped.most_common(3)} -> {args.out}")


if __name__ == "__main__":
    main()
