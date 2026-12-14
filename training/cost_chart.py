from pathlib import Path

from final_report import cluster_ci, compute_pflop, per_task

W, H = 720, 420
LEFT, RIGHT, TOP, BOTTOM = 76, 36, 56, 64
X_MAX, Y_MIN, Y_MAX = 3.5, 0.65, 1.00
DODGE = {"4B SFT": -5, "4B refined": 5}
LABEL = {"4B refined": "4B refined, 4B DPO+NLL"}
POINTS = [("4B base", "core-test-4b-base-2314fd7", 4, "student", "right"),
          ("4B SFT", "core-test-4b-sft-core-2314fd7", 4, "student", "left"),
          ("4B refined", "core-test-4b-refine-2314fd7", 4, "student", "right"),
          ("27B teacher", "core-test-teacher-2314fd7", 27, "teacher", "left"),
          ("27B teacher refined", "core-test-teacher-refine-2314fd7", 27, "teacher", "left")]


def px(x: float) -> float:
    return LEFT + x / X_MAX * (W - LEFT - RIGHT)


def py(y: float) -> float:
    return H - BOTTOM - (y - Y_MIN) / (Y_MAX - Y_MIN) * (H - TOP - BOTTOM)


def main() -> None:
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
             'aria-label="pass@1 on core-test, with 95% confidence intervals, against estimated compute per run for the 4B student at each stage and the 27B teacher">',
             "<style>"
             ".bg{fill:#fff}.grid{stroke:#e4e4e4;stroke-width:1}.axis{stroke:#bdbdbd;stroke-width:1}"
             ".t{fill:#191919;font:13px system-ui,sans-serif}.s{fill:#666;font:12px system-ui,sans-serif}"
             ".student{fill:#257de0}.teacher{fill:#f47230}.ws{stroke:#257de0;stroke-width:2;opacity:.55}.wt{stroke:#f47230;stroke-width:2;opacity:.55}.ring{stroke:#fff;stroke-width:2}"
             "@media (prefers-color-scheme:dark){.bg{fill:#191919}.grid{stroke:#2e2e2e}.axis{stroke:#4a4a4a}"
             ".t{fill:#efefef}.s{fill:#9c9c9c}.student{fill:#338ced}.teacher{fill:#e76624}.ws{stroke:#338ced}.wt{stroke:#e76624}.ring{stroke:#191919}}"
             "</style>", f'<rect class="bg" width="{W}" height="{H}"/>']
    for y in (0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        parts.append(f'<line class="grid" x1="{LEFT}" x2="{W - RIGHT}" y1="{py(y):.1f}" y2="{py(y):.1f}"/>')
        parts.append(f'<text class="s" x="{LEFT - 10}" y="{py(y) + 4:.1f}" text-anchor="end">{y:.2f}</text>')
    for x in (0, 1, 2, 3):
        parts.append(f'<text class="s" x="{px(x):.1f}" y="{H - BOTTOM + 20}" text-anchor="middle">{x}</text>')
    parts.append(f'<line class="axis" x1="{LEFT}" x2="{W - RIGHT}" y1="{H - BOTTOM}" y2="{H - BOTTOM}"/>')
    parts.append(f'<text class="t" x="{(LEFT + W - RIGHT) / 2:.0f}" y="{H - 14}" text-anchor="middle">Estimated compute per run, PFLOP (2 × parameters × tokens; lower is cheaper)</text>')
    parts.append(f'<text class="t" transform="translate(18 {(TOP + H - BOTTOM) / 2:.0f}) rotate(-90)" text-anchor="middle">pass@1 on core-test</text>')
    for i, (name, kind) in enumerate([("4B student", "student"), ("27B teacher", "teacher")]):
        x = LEFT + 8 + i * 130
        parts.append(f'<circle class="{kind} ring" cx="{x}" cy="26" r="6"/><text class="t" x="{x + 14}" y="30">{name}</text>')
    for name, label, billions, kind, side in POINTS:
        mean, lo, hi = cluster_ci(per_task(Path("results") / label / "test"))
        compute = compute_pflop(label, billions)
        cx, cy = px(compute) + DODGE.get(name, 0), py(mean)
        dx, anchor = (12, "start") if side == "right" else (-12, "end")
        parts.append(f'<line class="{"ws" if kind == "student" else "wt"}" x1="{cx:.1f}" x2="{cx:.1f}" y1="{py(lo):.1f}" y2="{py(hi):.1f}"/>')
        parts.append(f'<circle class="{kind} ring" cx="{cx:.1f}" cy="{cy:.1f}" r="6"><title>{name}: pass@1 {mean:.3f} ({lo:.3f}–{hi:.3f}), {compute:.2f} PFLOP per run</title></circle>')
        parts.append(f'<text class="t" x="{cx + dx:.1f}" y="{cy + 4:.1f}" text-anchor="{anchor}">{LABEL.get(name, name)}</text>')
    parts.append("</svg>")
    Path("docs/images/pass-vs-compute.svg").write_text("\n".join(parts))


if __name__ == "__main__":
    main()
