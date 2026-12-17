import argparse
import json
import shutil
from pathlib import Path

GENERATION_START = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
TURN_END = "<|im_end|>"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                  "in_proj_qkv", "in_proj_z", "out_proj"]
SERVING_FILES = ("preprocessor_config.json", "video_preprocessor_config.json", "chat_template.jinja")


def generated_spans(text: str) -> list[tuple[int, int]]:
    spans, at = [], 0
    while (start := text.find(GENERATION_START, at)) != -1:
        begin = start + len(GENERATION_START)
        end = text.index(TURN_END, begin) + len(TURN_END)
        spans.append((begin, end))
        at = end
    return spans


def encode(tokenizer, row: dict) -> dict:
    if "completion" in row:
        prompt = tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
        completion = tokenizer(row["completion"], add_special_tokens=False)["input_ids"]
        return {"input_ids": prompt + completion, "labels": [-100] * len(prompt) + completion}
    text = tokenizer.apply_chat_template(row["messages"], tools=row["tools"] or None, tokenize=False,
                                         enable_thinking=False)
    spans = generated_spans(text)
    encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    labels = [token if end > start and any(a <= start and end <= b for a, b in spans) else -100
              for token, (start, end) in zip(encoded["input_ids"], encoded["offset_mapping"])]
    return {"input_ids": encoded["input_ids"], "labels": labels}


def serving_source(base: str) -> Path:
    from huggingface_hub import snapshot_download

    if Path(base).is_dir():
        return Path(base)
    return Path(snapshot_download(base, allow_patterns=list(SERVING_FILES)))


def collate(batch: list[dict]) -> dict:
    import torch

    width = max(len(b["input_ids"]) for b in batch)
    pad = lambda seq, value: seq + [value] * (width - len(seq))
    return {
        "input_ids": torch.tensor([pad(b["input_ids"], 0) for b in batch]),
        "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
        "attention_mask": torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path, help="jsonl from build_sft.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--no-merge", action="store_true")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    model, processor = FastLanguageModel.from_pretrained(args.base, max_seq_length=args.max_len,
                                                         load_in_4bit=args.load_in_4bit, dtype=torch.bfloat16)
    tokenizer = getattr(processor, "tokenizer", processor)
    rows = [encode(tokenizer, r) for r in map(json.loads, args.data.open())]
    kept = [r for r in rows if len(r["input_ids"]) <= args.max_len and any(x != -100 for x in r["labels"])]
    lengths = sorted(len(r["input_ids"]) for r in kept)
    stats = {"conversations": len(rows), "kept": len(kept), "dropped_too_long": len(rows) - len(kept),
             "tokens": sum(lengths), "target_tokens": sum(sum(x != -100 for x in r["labels"]) for r in kept),
             "median_len": lengths[len(lengths) // 2], "max_len": lengths[-1]}
    print(json.dumps(stats))

    model = FastLanguageModel.get_peft_model(model, r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0,
                                             target_modules=TARGET_MODULES, use_gradient_checkpointing="unsloth",
                                             random_state=args.seed)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(kept),
        data_collator=collate,
        args=SFTConfig(
            output_dir=str(args.out / "checkpoints"),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.accum,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=2,
            logging_steps=1,
            save_strategy="no",
            bf16=True,
            seed=args.seed,
            report_to="none",
            remove_unused_columns=False,
            dataset_kwargs={"skip_prepare_dataset": True},
        ),
    )
    result = trainer.train()
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out / "adapter")
    if not args.no_merge:
        model.save_pretrained_merged(str(args.out / "merged"), processor, save_method="merged_16bit")
        base = serving_source(args.base)
        for name in SERVING_FILES:
            if (base / name).exists() and not (args.out / "merged" / name).exists():
                shutil.copy(base / name, args.out / "merged" / name)
    log = {"args": {k: str(v) for k, v in vars(args).items()}, "data": stats,
           "train_loss": result.training_loss, "history": trainer.state.log_history}
    (args.out / "train_log.json").write_text(json.dumps(log, indent=1))
    print(f"train loss {result.training_loss:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
