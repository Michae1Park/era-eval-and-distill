# era-eval-and-distill

Evaluate the [equity-research-agent](https://github.com/Michae1Park/equity-research-agent) (ERA), then distill its teacher model (Qwen3.6-27B) into a student of 8B or smaller with SFT and DPO, and show where the student closes the gap and at what cost.

The agent repo is the system under test and is never modified here. All eval code, results and docs live in this repo.

## Plan

The high-level TODO list is in [`docs/plan.md`](docs/plan.md): judge → teacher rollouts → SFT → DPO → final eval → shift and cost analysis → write-up, plus a forecasts-vs-consensus side study. Day-to-day progress is in [`docs/action_items.md`](docs/action_items.md).

## Docs

Each fact lives in one doc; the others link to it.

| Doc | Answers | Owns |
|---|---|---|
| [`docs/plan.md`](docs/plan.md) | What are we doing? | One ordered checklist to the write-up |
| [`docs/action_items.md`](docs/action_items.md) | Where are we now? | Current state, next tasks, decisions, done log |
| [`docs/bench.md`](docs/bench.md) | What do we test on? | Sources, splits and eval sets (incl. debug slices), schema, gold rules |
| [`docs/bench-coverage.md`](docs/bench-coverage.md) | How many of each? | Generated counts; never edited by hand |
| [`docs/evaluation.md`](docs/evaluation.md) | How do we measure? | Checks, metrics, judge calibration, shift signals, cost |
| [`docs/distillation.md`](docs/distillation.md) | How do we train? | SFT and DPO method |
| [`docs/harness.md`](docs/harness.md) | How do I run it? | Every command; harness behavior |
| [`docs/results.md`](docs/results.md) | What did we find? | Every number |

```
eval/       bench, harness, scoring, judge (never imports training/)
training/   rollouts, filtering, SFT, DPO
results/    run outputs (gitignored, never committed)
docs/
```
