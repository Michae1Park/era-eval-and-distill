import argparse
import json
import math
import shutil
from pathlib import Path

from sft import SERVING_FILES, TARGET_MODULES


def preference_loss(margin: float) -> float:
    return math.log1p(math.exp(-margin))


def converged(losses: list[float], window: int, stop_loss: float, min_gain: float) -> tuple[bool, float, float]:
    if len(losses) < 2 * window:
        return False, float("nan"), float("nan")
    current = sum(losses[-window:]) / window
    previous = sum(losses[-2 * window:-window]) / window
    return current <= stop_loss and previous - current < min_gain, current, previous


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path, help="jsonl from build_dpo.py")
    ap.add_argument("--base", type=Path, required=True, help="merged SFT model; also the reference model")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-len", type=int, default=14000)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft-weight", type=float, default=1.0)
    ap.add_argument("--pref-weight", type=float, default=1.0, help="0 trains the SFT term alone on the chosen side (ablation)")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stop-loss", type=float, default=0.3, help="stop once the windowed preference loss, log(1 + e^-margin), is below this and flat")
    ap.add_argument("--stop-window", type=int, default=16, help="steps per loss window")
    ap.add_argument("--stop-min-gain", type=float, default=0.01, help="smaller window-to-window drop counts as flat")
    args = ap.parse_args()

    import torch
    from datasets import Dataset
    from unsloth import FastLanguageModel, PatchDPOTrainer

    PatchDPOTrainer()
    from trl import DPOConfig, DPOTrainer

    model, processor = FastLanguageModel.from_pretrained(str(args.base), max_seq_length=args.max_len,
                                                         load_in_4bit=False, dtype=torch.bfloat16)
    tokenizer = getattr(processor, "tokenizer", processor)
    rows = [json.loads(line) for line in args.data.open()]
    fits = lambda r: max(len(tokenizer(r["prompt"] + r[k]).input_ids) for k in ("chosen", "rejected")) <= args.max_len
    kept = [{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in rows if fits(r)]
    stats = {"pairs": len(rows), "kept": len(kept), "dropped_too_long": len(rows) - len(kept)}
    print(json.dumps(stats))
    if not kept:
        raise SystemExit(f"no usable pairs in {args.data}: nothing to train")

    model = FastLanguageModel.get_peft_model(model, r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0,
                                             target_modules=TARGET_MODULES, use_gradient_checkpointing="unsloth",
                                             random_state=args.seed)
    from transformers import TrainerCallback

    class StopWhenConverged(TrainerCallback):
        def __init__(self):
            self.losses, self.stopped_at = [], None

        def on_log(self, args_, state, control, logs=None, **kwargs):
            if not logs or "rewards/margins" not in logs:
                return
            self.losses.append(preference_loss(float(logs["rewards/margins"])))
            stop, current, previous = converged(self.losses, args.stop_window, args.stop_loss, args.stop_min_gain)
            if stop:
                self.stopped_at = state.global_step
                control.should_training_stop = True
                print(f"early stop at step {state.global_step}: preference loss {current:.4f} (previous window {previous:.4f})")

    stopper = StopWhenConverged()
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(kept),
        args=DPOConfig(
            output_dir=str(args.out / "checkpoints"),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=args.accum,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_steps=2,
            beta=args.beta,
            loss_type=["sigmoid", "sft"],
            loss_weights=[args.pref_weight, args.sft_weight],
            max_steps=args.max_steps,
            max_length=args.max_len,
            precompute_ref_log_probs=True,
            logging_steps=1,
            save_strategy="no",
            bf16=True,
            seed=args.seed,
            report_to="none",
        ),
        callbacks=[stopper],
    )
    result = trainer.train()
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out / "adapter")
    model.save_pretrained_merged(str(args.out / "merged"), processor, save_method="merged_16bit")
    for name in SERVING_FILES:
        if (args.base / name).exists() and not (args.out / "merged" / name).exists():
            shutil.copy(args.base / name, args.out / "merged" / name)
    log = {"args": {k: str(v) for k, v in vars(args).items()}, "data": stats,
           "train_loss": result.training_loss, "early_stop_step": stopper.stopped_at, "history": trainer.state.log_history}
    (args.out / "train_log.json").write_text(json.dumps(log, indent=1))
    print(f"train loss {result.training_loss:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
