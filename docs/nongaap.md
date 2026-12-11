# Non-GAAP EPS forecasts (design, 2026-12-10)

An optional forecast target, added on a separate path so the revenue and GAAP EPS forecasts and their results stay valid.

## What it is

- **A forecast toggle, not a mode.** Ask and Research are unchanged. Forecasting runs in Research with a forecast question; the toggle adds a target:
  - default: revenue + GAAP EPS;
  - toggle on: also non-GAAP EPS, with the bridge from GAAP.
- **Built on the GAAP model (mean ensemble).** Non-GAAP EPS = GAAP net income + adjustments − tax effect of the adjustments, over diluted shares. This is how analysts build it from a company's reconciliation table. Revenue and operations aren't re-researched; the bridge is.

## Separation from the GAAP path

| | Toggle off (default) | Toggle on |
|---|---|---|
| Model | Today's model, unchanged; no non-GAAP lines | Overlay template (e.g. `nongaap.yaml`) layered on `statements.yaml`: `adj_eps` and bridge drivers |
| What the agent sees | Identical to today | Also `adj_eps` and the bridge |
| Prompt | Current GAAP research prompt | Its own non-GAAP prompt |
| Drivers the agent may change | GAAP drivers | Bridge drivers only; GAAP drivers frozen at the base values |
| Outputs | `results/forecast/` | `results/forecast-nongaap/`; `agentic.py` and current results untouched |

Check: with the toggle off, regenerated defaults and the agent's tool outputs are byte-identical to before.

## The bridge (as built, agent `219c37c`)

Top-down from the GAAP model, so the bridge never reads GAAP other income (investment gains and revaluations swing the GAAP-to-non-GAAP gap by hundreds of millions a quarter):

| Line | Forecast | History |
|---|---|---|
| `ng_other` | mean of the last two quarters + `@ng_other_adj` | non-GAAP pre-tax − (adj. EBITDA − D&A), implied at `@ng_tax_rate` |
| `adj_pretax` | adj. EBITDA − D&A + `ng_other` | non-GAAP net income / (1 − `@ng_tax_rate`) |
| `ng_tax` | `adj_pretax` × `@ng_tax_rate` | |
| `adj_net_income` | `adj_pretax` − `ng_tax` | `adj_eps` × diluted shares |
| `adj_eps` | `adj_net_income` / diluted shares | company-reported (`kpi:adj_eps`) |
| `gaap_other_income`, `ng_bridge` | shown for the item-by-item bridge to GAAP net income | |

- **Agent drivers (toggle on, only these):** `ng_tax_rate` (bounds 10–35%) and `ng_other_adj` (± 2 × the largest `ng_other` in 8 quarters).
- **Defaults:** `ng_tax_rate` = 1 − the slope of non-GAAP net income on adj. EBITDA − D&A over the last 8 quarters (≥ 4 points; else the GAAP default); `ng_other_adj` = 0. Changing the tax rate re-derives `ng_other`'s history at the new rate, so the two stay consistent.
- `ng_other` is stable (BKNG about −20 to −75, EXPE −10 to −30, TRIP −5 to −20, UBER about −450 to −550 USD M a quarter), while non-GAAP minus GAAP net income swings from −740 to +1,290 (UBER).
- **Data gaps:** Q4 uses Q3's diluted shares, and a quarter whose D&A isn't filed yet (Q4, or the latest quarter before its 10-Q) uses the latest earlier D&A.
- **Toggle off:** byte-identical models, drivers, `model_view` review and `run_scenario` for all 8 companies at two as-of dates. Unit tests show the same 19 failures as before the change.

**Baseline (GAAP mean ensemble + default bridge, no LLM): 7/11 within the band.** The big misses come from the frozen GAAP base: EXPE Q1 −35%, UBER Q2 +31%, TRIP Q1 (actual −0.11).

**Sets** (seed 20261210, `eval/forecast/corpus/nongaap-*.tsv`): tune BKNG Q3, EXPE Q2, TRIP Q1, UBER Q3; validate BKNG Q2, EXPE Q3, TRIP Q2, UBER Q2.

## Scope

- **Companies:** only those that report non-GAAP EPS. Option 3 (user): BKNG, EXPE and TRIP (16 quarters of `adj_eps`), and UBER (since 2025Q4).
- **Left out:** ABNB, CART, DASH and LYFT report no non-GAAP EPS; the street's figure is each analyst's own, so there's no actual to anchor or score against.
- **History rule (same for every company):** at least 2 prior quarters of non-GAAP history. UBER 2026Q1 has one, so it's excluded.
- **Full set:** 11 forecasts (BKNG, EXPE, TRIP × 2026 Q1–Q3, plus UBER Q2–Q3).

## Run design

- **Votes and combiner:** 3 votes on the bridge, combined by the mean ensemble (each driver averaged; a vote that didn't change it counts as the default). The reconciler was dropped on 2026-12-10. Each case is combined as soon as its own 3 votes finish.
- **Budget:** the harness's 20 tool calls per vote (`eval/harness/config.yaml`); 12 until 2026-12-10, which cut votes short.
- **Context:** the non-GAAP votes see the GAAP changes in the base (driver, default → value), not the GAAP traces.
- **GAAP base, reused:** the mean-ensemble changes saved in `results/forecast/full24-eb4a438/forecasts.csv` (`mean_changes`).
  - Rebuild = defaults at the as-of + kept changes (deterministic, no LLM).
  - Each case first checks that the rebuilt revenue and GAAP EPS match the saved `mean_ensemble` values exactly; on a mismatch, GAAP reruns fresh.
  - The base stays frozen through the non-GAAP iterations. It is regenerated once after any GAAP-path change.
- **Order:** non-GAAP first, then the GAAP post-mortem fix (unanimous cost-cut loophole), then regenerate the non-GAAP base once.

## Iteration plan

1. **Tune:** 4 cases, one random 2026 quarter per company (seeded, UBER from Q2–Q3). Iterate until reasonable.
2. **Validate:** 4 more cases, a different quarter per company. One more iteration if issues show.
3. **Full:** all 11.

## Scoring and pass criteria

- **Actual:** the company-reported non-GAAP diluted EPS (`kpi:adj_eps`).
- **Baseline:** the mean-ensemble GAAP model + the default bridge (no LLM).
- **Consensus:** compared only where Alpha Vantage's reported EPS is within 5% of the company's non-GAAP actual. Published only as aggregates and graded marks ([`results.md`](results.md) §8.1 data policy).
- **Pass:**
  - ballpark hits (within 10% or 0.05) ≥ same-basis consensus;
  - median % error ≤ the default bridge's;
  - no new big misses where the default bridge was in the band.
- **Reading a miss (user, 2026-12-10, same as GAAP):** closeness to the actual first, parity with consensus second. A large miss is acceptable when it is on par with or better than the same-basis consensus miss for that quarter: a miss shared with the street points to an unforecastable quarter, not to the agent. Where consensus is not same-basis, a miss is judged against the default bridge only.
- **Answer:** reports revenue, GAAP EPS, non-GAAP EPS and the bridge item by item.

## Results (full 11, agent `1520e32`, 2026-12-11)

Run `full1-1520e32` (`eval/forecast/nongaap.py --subset eval/forecast/corpus/nongaap-full.tsv`): 33 votes, 4 workers, median 9 tool calls per vote, 14 of 33 votes changed a driver.

| Forecast | Agent error | Default bridge | vs. consensus | Meets target |
|---|---|---|---|---|
| BKNG Q1 | −8.4% ✓ | −6.9% ✓ | small loss | ✓ |
| BKNG Q2 | −6.8% ✓ | −6.8% ✓ | small loss | ✓ |
| BKNG Q3 | −3.7% ✓ | −3.7% ✓ | tie | ✓ |
| EXPE Q1 | −30.0% | −35.1% | tie | ✓ (on par with consensus) |
| EXPE Q2 | −6.2% ✓ | −5.1% ✓ | basis differs | ✓ |
| EXPE Q3 | −6.7% ✓ | −5.3% ✓ | basis differs | ✓ |
| TRIP Q1 | +172% | +172% | big loss | ✗ |
| TRIP Q2 | −18.5% | −18.5% | basis differs | ✗ |
| TRIP Q3 | +16.4% | +13.6% | basis differs | ✗ |
| UBER Q2 | +25.6% | +25.9% | basis differs | ✗ |
| UBER Q3 | +0.2% ✓ | +0.5% ✓ | basis differs | ✓ |

✓ = within the ballpark band (10% or 0.05). Marks are consensus's absolute error minus the agent's, in bands (§8.1 of `results.md`).

| | Agent | Default bridge | Consensus |
|---|---|---|---|
| Within the band (all 11) | 6 | 6 | |
| Median % error (all 11) | 8.4% | 6.9% | |
| Within the band (5 same-basis) | 3 | 3 | 4 |
| Median % error (5 same-basis) | 8.4% | 6.9% | 5.3% |

**Against the bars:**

| Bar | Result | |
|---|---|---|
| User's bar: ≥ 6/11 within the band, or on par with or better than same-basis consensus | 7/11 | ✓ |
| Ballpark hits ≥ same-basis consensus | 3 vs. 4 of 5 | ✗ |
| Median % error ≤ the default bridge | 8.4% vs. 6.9% | ✗ |
| No new big misses | none | ✓ |

**Reading:**
- **The misses come from the frozen GAAP base, not the bridge.**
  - **TRIP Q1:** the base forecasts a profit against an adjusted loss.
  - **TRIP Q2:** the base is −38.7% on GAAP EPS.
  - **UBER Q2:** the base's adjusted EBITDA is about 17% above Uber's guidance, because the GAAP mean ensemble overrode the guidance-solved cost driver (`cost_to_gb.shift0`).
  - In every one of these, the votes kept the bridge defaults, which is right: moving the bridge to cover a GAAP miss would be overfitting.
- **The agent's changes are evidence-led, but add no accuracy over the default bridge.**
  - **Stated tax rates (good reasoning):**
    - EXPE: every vote replaced the fitted ~18% with the 20% long-term rate Expedia states. It was slightly worse on all three EXPE quarters (about 1 point).
    - UBER Q3: votes used Uber's reported 24%, landing within 0.2% of the actual.
  - **Two `ng_other` changes misfired:**
    - **BKNG Q1 v1:** attributed a drop to an excluded item (convertible debt-discount amortization), which by construction doesn't move `ng_other`.
    - **TRIP Q3 v1:** treated a quarter as an outlier.
- **Side effect of the tax-rate driver:** changing `ng_tax_rate` re-derives the `ng_other` history. In a seasonally small quarter (EXPE Q1) a higher rate therefore raises the forecast.

**Bugs found and fixed in the iterations:**
- **7 in tune:** overlay coverage, the share and D&A fallbacks, dropped answer fields, the tax-rate fallback (21% statutory), and 3 prompt fixes.
- **1 in validate:** `financials` dropped requested periods with no value; agent `1520e32`.
- **None in the full run.**
- The tool-call budget went from 12 to 20.

**Open, for the GAAP post-mortem:**
- UBER Q2's override of the guidance-solved cost driver.
- TRIP's GAAP-base misses.
- Once the GAAP path changes, regenerate the base and rerun the full 11.

