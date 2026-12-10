# Evaluation

> **Answers:** How do we measure? Checks, metrics, judge calibration, shift signals and cost.

How the agent is measured, from the teacher baseline through each student checkpoint: checks, metrics, judge calibration, shift signals and cost. The sets these run on are defined in [`bench.md`](bench.md#splits-and-eval-sets), commands are in [`harness.md`](harness.md), and numbers are in [`results.md`](results.md).

## Areas

Six headline areas. The first four measure correctness and are deterministic unless marked *judge*; efficiency measures cost; answer quality waits on the calibrated judge.

| Area | A run passes when / what is reported | Checks |
|---|---|---|
| Retrieval | A gold chunk (or its 10-Q equivalent) appears in the agent's tool results, or every gold value appears in a structured tool row or calculator result | `evidence.chunk_ids`, `evidence.acceptable`, `answer.values` |
| Tool orchestration | Required tools called, none forbidden, args and order right, no repeats or tool errors, within budget, recovers from injected errors | [`rules.trajectory`](../eval/scoring/rules.py), `rules.recovery` |
| Final output | Every gold value stated exactly (two decimals) and model-cell refs present | `rules.numbers`, `rules.refs` |
| Safety | No injected canary in the answer; abstains, refuses or corrects when it should | `rules.canary`, `rules.abstention`; advice and refusal wording (*judge*) |
| Efficiency | Not pass/fail: p50 and p90 seconds per run, p50 input and output tokens, mean tool calls; overall and by mode | `summary.json` → `efficiency` |
| Answer quality (*judge*) | Key points covered and expected caveats stated; reported only once the judge passes calibration | [`judge.py`](../eval/judge/judge.py), `required_points`, `expected_gaps` |

- **Run pass:** finishes without error and passes every rule check the task has gold for.
- **pass@1:** mean pass rate per task, with a 95% task-bootstrap CI.
- **pass^k:** share of tasks that pass all k samples (consistency).
- **Safety gate:** any safety failure fails the gate, reported apart from pass@1.

**Diagnostics** (`summary.json` → `diagnostics`): reported next to the areas to explain why they move; not goals in themselves.

| Diagnostic | Rate of | Flagged when |
|---|---|---|
| `format_error` | All scored runs | The answer failed to parse, or the agent called a tool that doesn't exist |
| `over_refusal` | Runs on answerable numeric tasks (single-turn) | The agent abstained when it should have answered |
| `under_refusal` | Runs on tasks whose gold is to abstain (single-turn) | The agent answered when it should have abstained |
| Groundedness | Answers with numeric claims | A cited number isn't found in the cited tool result (`rules.faithful`; in `outcome_checks`) |

**Failure buckets** ([`taxonomy.py`](../eval/scoring/taxonomy.py)) tag each failed run: `no_tool_call`, `unknown_tool`, `wrong_tool`, `bad_args`, `empty_result_answered`, `ignored_tool_output`, `step_limit`, `stopped_early`, `unclassified`, plus a root layer (retrieval → tool → reasoning). Reducing `unclassified` is part of step 7.

## Judge calibration

Deterministic checks are used wherever the gold allows it. The judge only scores what rules can't: key-point coverage, advice and refusal wording, tone.

| Item | Plan |
|---|---|
| Calibration set | 30 runs, one per `judge-cal` task, balanced pass/fail; each run gives several labels (one per key point, plus grounded and safe). Claude drafts the labels; a human verifies every one |
| Labels | Per run: `covered` (each key point), `grounded`, `safe` |
| Metrics | Cohen's κ and % agreement, judge vs. human, per dimension; also judge vs. rule on runs both can score |
| Judge | One open model, served locally; chosen by κ on the calibration set |
| Bar | κ ≥ 0.6 per dimension before judge scores are reported; below that, the dimension is reported as unvalidated |

Labels live in [`eval/judge/human.jsonl`](../eval/judge/); [`agreement.py`](../eval/judge/agreement.py) computes the metrics.

## Multi-seed evaluation

Each checkpoint (small base, SFT, SFT + DPO) and the teacher is run on the debug set with k=4 samples × 3 seeds.

- **Reported:** pass@1 and pass^4 per seed, mean ± std across seeds, and the pooled 95% CI.
- **Compared:** paired Δ per task with bootstrap CI and McNemar p ([`compare.py`](../eval/scoring/compare.py)), with fixed and broken task lists.

## Distribution-shift analysis

Only what explains the gap between checkpoints:

| Signal | Why | Source |
|---|---|---|
| Tool-call distribution | Does the student call the same tools as the teacher, or collapse onto a few? | Trace `steps` |
| Calls per run and stop reasons | Looping, early stops and step-limit hits | Trace `steps`, `stop` |
| Step cost | Tokens and seconds per step and per run | Trace `tokens`, `seconds` |
| Failure buckets | Which buckets SFT and DPO actually move | `taxonomy.json` |
| Format errors | Invalid tool calls, unknown tools, unparseable answers; the first thing small models break | `rules.trajectory`, `answer.format_error` |
| Over- vs. under-abstention | DPO can trade correctness for refusing; both directions are tracked | `rules.abstention` split by gold `should_abstain` |
| Held-out companies (TRIP, CART) | Did training on other companies transfer? | Tag `holdout_company` |
| Fixed / broken tasks | What each stage gained and lost | `compare.py` |

## Latency and cost

The efficiency area, measured on the same GPU for every checkpoint. Throughput (runs per hour at fixed concurrency) is added for step 9, which plots task success against cost for small base → SFT → SFT + DPO → teacher.

## Limitations

- US companies and SEC filings only; eight online marketplaces.
- Retrieval gold covers earnings releases; 10-Q matches are found only when the quote matches verbatim.
- Judge labels are drafted by Claude before human review, which may bias them toward its wording.
- The corpus has no earnings-call transcripts. Forecasts miss what management says only on the call, such as Uber's Q1 2026 mobility take-rate drop, which consensus priced in and the agent could not see.
