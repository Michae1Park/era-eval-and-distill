import argparse
import json
import shutil
from pathlib import Path

from datasets import load_dataset
from llmcompressor import oneshot
from llmcompressor.modifiers.awq import AWQModifier
from transformers import AutoModelForImageTextToText, AutoTokenizer

IGNORE = ["lm_head", "re:.*visual.*", "re:.*linear_attn\\.in_proj_a$", "re:.*linear_attn\\.in_proj_b$", "re:^mtp.*"]
SCHEME = {"group_0": {"targets": ["Linear"], "weights": {"num_bits": 4, "type": "int", "symmetric": False,
                                                         "strategy": "group", "group_size": 32, "observer": "mse"}}}


def with_dict_arguments(messages: list[dict]) -> list[dict]:
    for message in messages:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if isinstance(function.get("arguments"), str):
                function["arguments"] = json.loads(function["arguments"])
    return messages


def calibration(tokenizer, samples: int, max_len: int):
    data = load_dataset("cyankiwi/calibration", split="train").shuffle(seed=0)
    data = data.select(range(min(samples, len(data))))

    def render(row):
        text = tokenizer.apply_chat_template(with_dict_arguments(row["conversations"]), tokenize=False)
        return tokenizer(text, max_length=max_len, truncation=True, add_special_tokens=False)

    return data.map(render, remove_columns=data.column_names)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=384)
    ap.add_argument("--max-len", type=int, default=2048)
    args = ap.parse_args()
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    oneshot(model=model, processor=tokenizer, dataset=calibration(tokenizer, args.samples, args.max_len),
            recipe=[AWQModifier(ignore=IGNORE, config_groups=SCHEME, offload_device="cpu")],
            max_seq_length=args.max_len, num_calibration_samples=args.samples)
    model.save_pretrained(args.out, save_compressed=True)
    for path in args.model.iterdir():
        if path.is_file() and not path.name.startswith(("model", "config.json")) and not (args.out / path.name).exists():
            shutil.copy(path, args.out / path.name)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
