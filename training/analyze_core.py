import json
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/home/ai/workspace/era-eval-and-distill")
TASKS = ROOT / "eval/bench/testcases/tasks"
TEACHER = ["full-dev-teacher-2314fd7", "dev-teacher-fill-2314fd7", "dev-teacher-fill2-2314fd7", "core-teacher-topup-2314fd7"]


def tsv(name):
    return {l.split("\t")[0]: l.rstrip("\n").split("\t")[3] for l in (TASKS / name).read_text().splitlines()[1:]}


core, ctest = tsv("core.tsv"), tsv("core-test.tsv")
meta = {t["id"]: t for f in ("dev.jsonl", "test.jsonl") for t in map(json.loads, (TASKS / f).open())}

scores, traces = {}, {}
for run in TEACHER:
    d = ROOT / "results" / run / "dev"
    for s in map(json.loads, (d / "scores.jsonl").open()):
        if s["task_id"] in core and s["pass"] is not None:
            scores[(s["task_id"], s["sample"], run)] = s
    for t in map(json.loads, (d / "traces.jsonl").open()):
        key = (t["task_id"], t["sample"], run)
        if key in scores:
            traces[key] = t

rate = defaultdict(list)
for (tid, _, _), s in scores.items():
    rate[tid].append(s["pass"])
rate = {k: sum(v) / len(v) for k, v in rate.items()}
kept = {k: s for k, s in scores.items() if s["pass"]}


def pct(n, d):
    return f"{100 * n / d:.1f}%" if d else "-"


def section(title):
    print(f"\n### {title}")


section("1. Composition: tasks vs passing teacher runs, by level and mode")
print(f"runs={len(scores)} passing={len(kept)} ({pct(len(kept), len(scores))})")
by_lvl = Counter(core[k[0]] for k in kept)
for lv in ("easy", "gap", "ceiling"):
    ntask = sum(1 for v in core.values() if v == lv)
    print(f"{lv}: tasks {ntask} ({pct(ntask, 300)}), passing runs {by_lvl[lv]} ({pct(by_lvl[lv], len(kept))})")
for m in ("ask", "research", "investigate", "multi_turn"):
    nt = sum(1 for t in core if meta[t]["mode"] == m)
    nr = sum(1 for k in kept if meta[k[0]]["mode"] == m)
    gap = sum(1 for t in core if meta[t]["mode"] == m and core[t] == "gap")
    print(f"{m}: tasks {nt}, gap tasks {gap}, passing runs {nr} ({pct(nr, len(kept))})")

section("1b. Category: tasks, gap tasks, passing runs")
cats = Counter(meta[t]["category"] for t in core)
for c, n in cats.most_common():
    g = sum(1 for t in core if meta[t]["category"] == c and core[t] == "gap")
    r = sum(1 for k in kept if meta[k[0]]["category"] == c)
    print(f"{c}: tasks {n}, gap {g} ({pct(g, n)}), runs {r}")

section("1c. Company (tasks)")
comp = Counter(c for t in core for c in meta[t]["companies"])
compt = Counter(c for t in ctest for c in meta[t]["companies"])
for c in sorted(set(comp) | set(compt), key=lambda c: -comp[c]):
    print(f"{c}: core {comp[c]} ({pct(comp[c], 300)}), core-test {compt[c]} ({pct(compt[c], 200)})")

section("2. Balance: passing runs per task")
per = Counter(k[0] for k in kept)
dist = Counter(per.get(t, 0) for t in core)
print("passing runs per task:", dict(sorted(dist.items())))
for lv in ("easy", "gap", "ceiling"):
    print(lv, dict(sorted(Counter(per.get(t, 0) for t in core if core[t] == lv).items())))

section("3. Label confidence: passing runs by the task's teacher pass rate")
conf = Counter(rate[k[0]] for k in kept)
for r_, n in sorted(conf.items()):
    print(f"teacher {int(r_ * 4)}/4: {n} runs ({pct(n, len(kept))})")

section("4. Length of passing runs")


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


for m in ("ask", "research", "investigate", "multi_turn"):
    ks = [k for k in kept if meta[k[0]]["mode"] == m]
    inp = [kept[k]["tokens"]["input"] for k in ks]
    out = [kept[k]["tokens"]["output"] for k in ks]
    calls = [kept[k]["tool_calls"] for k in ks]
    steps = [len(traces[k]["steps"]) for k in ks]
    maxin = [max((s.get("input_tokens") or 0) for s in traces[k]["steps"]) for k in ks]
    print(f"{m}: n={len(ks)} | in tok med {st.median(inp):.0f} p90 {q(inp, .9)} max {max(inp)} | out tok med {st.median(out):.0f} p90 {q(out, .9)} max {max(out)} | "
          f"tool calls med {st.median(calls):.0f} p90 {q(calls, .9)} max {max(calls)} | steps med {st.median(steps):.0f} | max single-call ctx p90 {q(maxin, .9)} max {max(maxin)}")
maxctx = [max((s.get("input_tokens") or 0) for s in traces[k]["steps"]) for k in kept]
print("passing runs with a model call over 20k input tokens:", sum(x > 20000 for x in maxctx))

section("5. Behavior: problems in passing runs the pass check did not catch")
flags = Counter()
for k, s in kept.items():
    tr = s["trajectory"]
    for f in ("required_tools", "ordered_args", "no_repeats", "no_tool_errors", "within_budget", "as_of_respected"):
        if tr.get(f) is False:
            flags[f] += 1
    if s["stop"] != "answered":
        flags[f"stop={s['stop']}"] += 1
    if s["status"] != "ok":
        flags[f"status={s['status']}"] += 1
    if s.get("format_error"):
        flags["format_error"] += 1
    if s.get("trajectory_pass") is False:
        flags["trajectory_pass=False"] += 1
    if any(s2.get("kind") == "tool" and isinstance(s2.get("result"), (str, dict)) and re.search(r"\berror\b", str(s2.get("result"))[:300], re.I) for s2 in traces[k]["steps"]):
        flags["tool result mentions error"] += 1
for f, n in flags.most_common():
    by = Counter(core[k[0]] for k, s in kept.items() if (f in s["trajectory"] and s["trajectory"][f] is False) or f.startswith("stop=") and s["stop"] == f[5:])
    print(f"{f}: {n} ({pct(n, len(kept))})", dict(by) if by else "")
clean = [k for k, s in kept.items() if s.get("trajectory_pass") is not False and s["stop"] == "answered" and not s.get("format_error")]
print("passing runs with trajectory_pass not False, answered, no format error:", len(clean), pct(len(clean), len(kept)))

section("6. Diversity: identical tool sequences among a task's passing runs")
uniq, tot = 0, 0
for t in core:
    seqs = {tuple((s["name"], json.dumps(s.get("arguments"), sort_keys=True)) for s in traces[k]["steps"] if s["kind"] == "tool") for k in kept if k[0] == t}
    n = sum(1 for k in kept if k[0] == t)
    uniq += len(seqs)
    tot += n
print(f"distinct tool-call sequences (name + args) {uniq} of {tot} passing runs ({pct(uniq, tot)})")
ans = defaultdict(set)
for k in kept:
    ans[k[0]].add(str((traces[k].get("answer") or {}).get("answer") if isinstance(traces[k].get("answer"), dict) else traces[k].get("answer")))
print("distinct final answers", sum(len(v) for v in ans.values()), "of", len(kept))


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", s.lower())).strip()


def grams(s, n=3):
    w = norm(s).split()
    return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def qtext(t):
    m = meta[t]
    return m["question"] or " ".join(str(x.get("question") or x.get("content") or "") for x in m.get("turns") or [])


def neardups(a, b, thr=0.8):
    ga = {t: grams(qtext(t)) for t in a}
    gb = {t: grams(qtext(t)) for t in b}
    out = []
    for x in a:
        for y in b:
            if x < y or a is not b:
                j = len(ga[x] & gb[y]) / max(1, len(ga[x] | gb[y]))
                if j >= thr and x != y:
                    out.append((round(j, 2), x, y))
    return sorted(out, reverse=True)


section("6b. Near-duplicate questions within core (word 3-gram Jaccard >= 0.8)")
d = neardups(list(core), list(core))
print(len(d), d[:8])

section("7. Coverage: mode x category share, core vs core-test")
mc = Counter((meta[t]["mode"], meta[t]["category"]) for t in core)
mt = Counter((meta[t]["mode"], meta[t]["category"]) for t in ctest)
print("cells only in core:", sorted(set(mc) - set(mt)), "only in core-test:", sorted(set(mt) - set(mc)))
diffs = sorted(((mt[c] / 200 - mc[c] / 300), c) for c in set(mc) | set(mt))
print("largest share differences (core-test minus core):", [(c, f"{100 * x:+.1f}pt") for x, c in diffs[:3] + diffs[-3:]])
kinds = Counter(meta[t]["kind"] for t in core), Counter(meta[t]["kind"] for t in ctest)
print("kind core:", dict(kinds[0]), "core-test:", dict(kinds[1]))
area_c = Counter(meta[t]["primary_area"] for t in core)
area_t = Counter(meta[t]["primary_area"] for t in ctest)
print("primary area core:", dict(area_c), "core-test:", dict(area_t))


def period(t):
    m = re.search(r"(20\d\d)[-_]?(q[1-4]|fy)", t.lower())
    return m.group(0) if m else meta[t]["as_of"][:7]


pc = Counter(period(t) for t in core)
pt = Counter(period(t) for t in ctest)
print("as_of core:", dict(Counter(meta[t]["as_of"] for t in core).most_common(6)), "core-test:", dict(Counter(meta[t]["as_of"] for t in ctest).most_common(6)))

section("8. Contamination: core vs core-test")
d = neardups(list(core), list(ctest), 0.8)
print("near-duplicate questions (>=0.8):", len(d), d[:8])
d6 = neardups(list(core), list(ctest), 0.6)
print("similar questions (>=0.6):", len(d6))
key = lambda t: (tuple(sorted(meta[t]["companies"])), meta[t]["category"], period(t))
kc = defaultdict(list)
for t in core:
    kc[key(t)].append(t)
same = [(t, kc[key(t)]) for t in ctest if key(t) in kc]
print("core-test tasks sharing company + category + period with a core task:", len(same), same[:5])


def golds(t):
    a = meta[t].get("answer") or {}
    vals = a.get("values") or ([a] if "value" in a else [])
    return {(v.get("company"), round(float(v["value"]), 4), v.get("unit")) for v in vals if isinstance(v, dict) and isinstance(v.get("value"), (int, float))}


gc = defaultdict(set)
for t in core:
    for g in golds(t):
        gc[g].add(t)
shared = [(t, g) for t in ctest for g in golds(t) if g in gc]
print("core-test tasks with a gold value (company, value, unit) also gold in core:", len({t for t, _ in shared}), "of", sum(1 for t in ctest if golds(t)), shared[:5])
