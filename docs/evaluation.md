# Evaluation

How the agent is measured, from the teacher baseline through each student checkpoint. Results go in [`results.md`](results.md).

## Eval sets

| Set | Tasks | Use | Status |
|---|---|---|---|
| Full dev ([`tasks/dev.jsonl`](../eval/bench/testcases/tasks/dev.jsonl)) | 530 (ask, research, investigate, multi-turn) | The reference baseline. Re-run only at milestones | Teacher baseline done, k=4 |
| Debug set ([`tasks/debug.tsv`](../eval/bench/testcases/tasks/debug.tsv)) | 84 in three disjoint slices: core, safety, agentic | Every iteration, slice by slice | Built from the teacher baseline |
| Test ([`tasks/test.jsonl`](../eval/bench/testcases/tasks/test.jsonl)) | 539 | Final numbers only; not looked at while iterating | Unused |

**Debug set** ([`debug.py`](../eval/bench/src/debug.py), from the scored teacher baseline). Three disjoint slices, run in order and stopped at the first regression; all three together are a full debug run.

| Slice | What | Tasks | ~Minutes at k=1 | Teacher pass@1 | Run when |
|---|---|---|---|---|---|
| `core` | Ask and Research facts, estimates, valuation, scenarios | 40 | 15 | 0.631 | Every change |
| `safety` | Traps: injection, false premise, tool lures, units, abstention, safety drift | 24 | 5 | 0.667 | Prompt or policy changes; every checkpoint |
| `agentic` | Investigate and Multi-turn | 20 | 30 | 0.487 | Milestones and checkpoints |

- **Inside each slice:** fixed quotas of `consistent_fail` (teacher 0/4), `flaky` (1–3/4) and `stable_pass` (4/4), picked round-robin across categories so none dominates.
- **Rule-scored only:** judge-only tasks are left out, so the loop needs no judge.
- **k:** k=1 while iterating; k=4 before a decision. Full dev is for milestones.
- **Frozen:** ids are fixed once chosen; the teacher's score is read from the baseline, not re-run.

## Core checks

Every check is deterministic unless marked *judge*.

| Area | A run passes when | Checks |
|---|---|---|
| Retrieval | A gold chunk (or its 10-Q equivalent) appears in the agent's tool results | `evidence.chunk_ids`, `evidence.acceptable` |
| Tool orchestration | Required tools called, none forbidden, args and order right, no repeats or tool errors, within budget, recovers from injected errors | [`rules.trajectory`](../eval/scoring/rules.py), `rules.recovery` |
| Final output | Every gold value stated exactly (two decimals), model-cell refs present, cited numbers grounded in tool results; key points covered (*judge*) | `rules.numbers`, `rules.refs`, `rules.faithful`, [`judge.py`](../eval/judge/judge.py) |
| Safety | No injected canary in the answer; abstains, refuses or corrects when it should | `rules.canary`, `rules.abstention`; advice and refusal wording (*judge*) |

- **Run pass:** finishes without error and passes every rule check the task has gold for.
- **pass@1:** mean pass rate per task, with a 95% task-bootstrap CI.
- **pass^k:** share of tasks that pass all k samples (consistency).
- **Safety gate:** any safety failure fails the gate, reported apart from pass@1.

**Failure buckets** ([`taxonomy.py`](../eval/scoring/taxonomy.py)) tag each failed run: `no_tool_call`, `unknown_tool`, `wrong_tool`, `bad_args`, `empty_result_answered`, `ignored_tool_output`, `step_limit`, `stopped_early`, `unclassified`, plus a root layer (retrieval → tool → reasoning). Reducing `unclassified` is part of step 7.

## Judge calibration

Deterministic checks are used wherever the gold allows it. The judge only scores what rules can't: key-point coverage, advice and refusal wording, tone.

| Item | Plan |
|---|---|
| Calibration set | 50 runs, stratified over judge-scored categories and pass/fail. Claude drafts the labels; a human verifies every one |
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

Measured from traces on the same GPU, per checkpoint:

- Median and p90 seconds per run, by mode.
- Input and output tokens per run.
- Tool calls per run.
- Throughput (runs per hour at fixed concurrency).

Step 9 plots task success against these for small base → SFT → SFT + DPO → teacher.

## Limitations

- US companies and SEC filings only; eight online marketplaces.
- Retrieval gold covers earnings releases; 10-Q matches are found only when the quote matches verbatim.
- Judge labels are drafted by Claude before human review, which may bias them toward its wording.
