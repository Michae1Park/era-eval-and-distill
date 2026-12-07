import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ("eval/freeze.py", "eval/harness", "eval/scoring", "eval/bench/testcases", "training/data")
MANIFEST = ROOT / "eval" / "bench" / "testcases" / "manifest.json"


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout.strip()


def require_frozen() -> None:
    dirty = _git("status", "--porcelain", "--untracked-files=no", "--", *FROZEN)
    if dirty:
        raise SystemExit(f"frozen eval files have uncommitted changes; commit or revert them first:\n{dirty}")


def eval_stamp() -> dict:
    trees = _git("rev-parse", *(f"HEAD:{p}" for p in FROZEN))
    manifest = json.loads(MANIFEST.read_text())
    return {"eval_sha256_16": hashlib.sha256(trees.encode()).hexdigest()[:16], "eval_commit": _git("rev-parse", "--short", "HEAD"),
            "bench_version": manifest["version"], "bench_sha256_16": manifest["sha256_16"]}


def require_same(old: dict, new: dict, keys: tuple[str, ...], what: str) -> None:
    changed = {k: (old.get(k), new.get(k)) for k in keys if old.get(k) != new.get(k)}
    if changed:
        raise SystemExit(f"{what}: " + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in changed.items()))
