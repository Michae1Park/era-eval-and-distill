import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SUFFIX_A = ".lora_A.weight"
SUFFIX_B = ".lora_B.weight"
PREFIX = "base_model.model."


def lora_deltas(adapter: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float]:
    config = json.loads((adapter / "adapter_config.json").read_text())
    scale = config["lora_alpha"] / config["r"]
    pairs = {}
    with safe_open(adapter / "adapter_model.safetensors", "pt") as f:
        for key in f.keys():
            if key.endswith(SUFFIX_A):
                module = key[len(PREFIX):-len(SUFFIX_A)]
                pairs[f"{module}.weight"] = (f.get_tensor(key), f.get_tensor(key[:-len(SUFFIX_A)] + SUFFIX_B))
    return pairs, scale


def merge(base: Path, adapter: Path, out: Path) -> int:
    pairs, scale = lora_deltas(adapter)
    index = json.loads((base / "model.safetensors.index.json").read_text())
    missing = set(pairs) - set(index["weight_map"])
    if missing:
        raise SystemExit(f"{len(missing)} adapter modules not in the base, e.g. {sorted(missing)[0]}")
    out.mkdir(parents=True, exist_ok=True)
    merged = 0
    for shard in sorted(set(index["weight_map"].values())):
        tensors = {}
        with safe_open(base / shard, "pt") as f:
            metadata = f.metadata()
            for key in f.keys():
                weight = f.get_tensor(key)
                if key in pairs:
                    a, b = pairs[key]
                    delta = (b.float() @ a.float()) * scale
                    weight = (weight.float() + delta).to(weight.dtype)
                    merged += 1
                tensors[key] = weight
        save_file(tensors, out / shard, metadata=metadata or {"format": "pt"})
        del tensors
    for path in base.iterdir():
        if path.is_file() and not path.name.endswith(".safetensors") and not (out / path.name).exists():
            shutil.copy(path, out / path.name)
    if merged != len(pairs):
        raise SystemExit(f"merged {merged} of {len(pairs)} adapter modules")
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    print(f"merged {merge(args.base, args.adapter, args.out)} modules -> {args.out}")


if __name__ == "__main__":
    main()
