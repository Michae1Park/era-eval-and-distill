from pathlib import Path

from final_report import MODELS, HIDDEN, cluster_ci, latency_ci, median_latency, per_task

W, H = 720, 420
LEFT, RIGHT, TOP, BOTTOM = 76, 36, 56, 64
X_MAX, Y_MIN, Y_MAX = 240, 0.65, 1.00
LABEL_SIDE = {"4B base": "right", "4B SFT": "right", "4B refined": "left", "4B DPO+NLL": "right",
              "27B base": "left", "27B refined": "left"}


def px(x: float) -> float:
    return LEFT + x / X_MAX * (W - LEFT - RIGHT)


def py(y: float) -> float:
    return H - BOTTOM - (y - Y_MIN) / (Y_MAX - Y_MIN) * (H - TOP - BOTTOM)


def main() -> None:
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
             'aria-label="pass@1 on core-test, with 95% confidence intervals on both axes, against median latency per run for the 4B student at each stage and the 27B teacher">',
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
    for x in (0, 50, 100, 150, 200):
        parts.append(f'<text class="s" x="{px(x):.1f}" y="{H - BOTTOM + 20}" text-anchor="middle">{x}</text>')
    parts.append(f'<line class="axis" x1="{LEFT}" x2="{W - RIGHT}" y1="{H - BOTTOM}" y2="{H - BOTTOM}"/>')
    parts.append(f'<text class="t" x="{(LEFT + W - RIGHT) / 2:.0f}" y="{H - 14}" text-anchor="middle">Median latency per run, seconds (one L40S; lower is faster)</text>')
    parts.append(f'<text class="t" transform="translate(18 {(TOP + H - BOTTOM) / 2:.0f}) rotate(-90)" text-anchor="middle">pass@1 on core-test</text>')
    for i, (name, kind) in enumerate([("4B", "student"), ("27B", "teacher")]):
        x = LEFT + 8 + i * 130
        parts.append(f'<circle class="{kind} ring" cx="{x}" cy="26" r="6"/><text class="t" x="{x + 14}" y="30">{name}</text>')
    parts.append(f'<text class="s" x="{W - RIGHT}" y="30" text-anchor="end">Bars: 95% confidence intervals</text>')
    for name, label, key, billions in MODELS:
        if name in HIDDEN:
            continue
        kind = "student" if billions == 4 else "teacher"
        mean, lo, hi = cluster_ci(per_task(Path("results") / label / "test"))
        latency = median_latency(key)
        latency_lo, latency_hi = latency_ci(key)
        cx, cy = px(latency), py(mean)
        dx, anchor = (12, "start") if LABEL_SIDE[name] == "right" else (-12, "end")
        band = "ws" if kind == "student" else "wt"
        parts.append(f'<line class="{band}" x1="{cx:.1f}" x2="{cx:.1f}" y1="{py(lo):.1f}" y2="{py(hi):.1f}"/>')
        parts.append(f'<line class="{band}" x1="{px(latency_lo):.1f}" x2="{px(min(latency_hi, X_MAX)):.1f}" y1="{cy:.1f}" y2="{cy:.1f}"/>')
        if latency_hi > X_MAX:
            tip = px(X_MAX)
            parts.append(f'<path class="{kind}" d="M{tip:.1f} {cy - 5:.1f}L{tip + 7:.1f} {cy:.1f}L{tip:.1f} {cy + 5:.1f}z"/>')
        parts.append(f'<circle class="{kind} ring" cx="{cx:.1f}" cy="{cy:.1f}" r="6"><title>{name}: pass@1 {mean:.3f} ({lo:.3f}–{hi:.3f}), median latency {latency:.0f} s ({latency_lo:.0f}–{latency_hi:.0f})</title></circle>')
        parts.append(f'<text class="t" x="{cx + dx:.1f}" y="{cy - 12:.1f}" text-anchor="{anchor}">{name}</text>')
    parts.append("</svg>")
    Path("docs/images/pass-vs-latency.svg").write_text("\n".join(parts))


if __name__ == "__main__":
    main()
