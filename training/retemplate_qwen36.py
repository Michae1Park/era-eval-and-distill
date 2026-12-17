import argparse
import json
import re
from pathlib import Path

LITERAL = re.compile(r"(<parameter=[^>\n]+>\n)(True|False|None)(\n</parameter>)")
JSON_LITERAL = {"True": "true", "False": "false", "None": "null"}


def retemplate(text: str) -> str:
    return LITERAL.sub(lambda m: m.group(1) + JSON_LITERAL[m.group(2)] + m.group(3), text)


def convert(row: dict) -> dict:
    return {k: retemplate(v) if isinstance(v, str) else v for k, v in row.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [json.loads(line) for line in args.data.open()]
    converted = [convert(r) for r in rows]
    changed = sum(a != b for a, b in zip(rows, converted))
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in converted))
    print(f"{changed} of {len(rows)} rows rewritten -> {args.out}")


if __name__ == "__main__":
    main()
