from pathlib import Path

from analysis import K, clean, paired_results, success_counts

STYLE = (
    "<style>"
    ".bg{fill:#fff}.grid{stroke:#e4e4e4;stroke-width:1}.axis{stroke:#bdbdbd;stroke-width:1}.zero{stroke:#8a8a8a;stroke-width:1.5}"
    ".t{fill:#191919;font:13px system-ui,sans-serif}.s{fill:#666;font:12px system-ui,sans-serif}"
    ".ci{stroke:#257de0;stroke-width:2}.dot{fill:#257de0;stroke:#fff;stroke-width:2}.hollow{fill:#fff;stroke:#257de0;stroke-width:2}"
    ".c0{fill:#b9b9b9}.c1{fill:#b4d3f6}.c2{fill:#76aff0}.c3{fill:#338ced}.c4{fill:#1b57a5}.on-light{fill:#191919;font:12px system-ui,sans-serif}"
    ".on-dark{fill:#fff;font:12px system-ui,sans-serif}.gap{stroke:#fff;stroke-width:2}"
    "@media (prefers-color-scheme:dark){.bg{fill:#191919}.grid{stroke:#2e2e2e}.axis{stroke:#4a4a4a}.zero{stroke:#8a8a8a}"
    ".t{fill:#efefef}.s{fill:#9c9c9c}.ci{stroke:#338ced}.dot{fill:#338ced;stroke:#191919}.hollow{fill:#191919;stroke:#338ced}"
    ".c0{fill:#6a6a6a}.c1{fill:#2c4f7c}.c2{fill:#3a76bd}.c3{fill:#5aa0f2}.c4{fill:#a9cdf8}.on-light{fill:#efefef}.on-dark{fill:#191919}.gap{stroke:#191919}}"
    "</style>"
)


def header(width: int, height: int, label: str) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{label}">', STYLE,
            f'<rect class="bg" width="{width}" height="{height}"/>']


def forest(path: Path) -> None:
    results = paired_results()
    width, row, top, bottom, left, right = 720, 38, 40, 56, 250, 70
    height = top + row * len(results) + bottom
    lo_x, hi_x = -0.06, 0.20

    def px(x: float) -> float:
        return left + (x - lo_x) / (hi_x - lo_x) * (width - left - right)

    parts = header(width, height, "Paired differences in pass@1 between models with 95% confidence intervals")
    for tick in (-0.05, 0.0, 0.05, 0.10, 0.15, 0.20):
        parts.append(f'<line class="{"zero" if tick == 0 else "grid"}" x1="{px(tick):.1f}" x2="{px(tick):.1f}" y1="{top - 8}" y2="{height - bottom + 4}"/>')
        parts.append(f'<text class="s" x="{px(tick):.1f}" y="{height - bottom + 22}" text-anchor="middle">{clean(format(tick, "+.2f"))}</text>')
    parts.append(f'<text class="t" x="{(left + width - right) / 2:.0f}" y="{height - 12}" text-anchor="middle">Difference in pass@1 (95% CI)</text>')
    parts.append(f'<circle class="dot" cx="{left}" cy="16" r="6"/><text class="t" x="{left + 14}" y="20">Holm-adjusted p &lt; 0.05</text>')
    parts.append(f'<circle class="hollow" cx="{left + 190}" cy="16" r="6"/><text class="t" x="{left + 204}" y="20">not significant after adjustment</text>')
    for i, r in enumerate(results):
        cy = top + row * i + row / 2
        parts.append(f'<text class="t" x="{left - 14}" y="{cy + 4:.1f}" text-anchor="end">{r["a"]} − {r["b"]}</text>')
        parts.append(f'<line class="ci" x1="{px(r["lo"]):.1f}" x2="{px(r["hi"]):.1f}" y1="{cy:.1f}" y2="{cy:.1f}"/>')
        for end in (r["lo"], r["hi"]):
            parts.append(f'<line class="ci" x1="{px(end):.1f}" x2="{px(end):.1f}" y1="{cy - 5:.1f}" y2="{cy + 5:.1f}"/>')
        kind = "dot" if r["p_holm"] < 0.05 else "hollow"
        parts.append(f'<circle class="{kind}" cx="{px(r["diff"]):.1f}" cy="{cy:.1f}" r="6"><title>{r["a"]} − {r["b"]}: {clean(format(r["diff"], "+.3f"))} ({clean(format(r["lo"], "+.3f"))} to {clean(format(r["hi"], "+.3f"))}), Holm-adjusted p {r["p_holm"]:.3f}</title></circle>')
        parts.append(f'<text class="s" x="{px(r["hi"]) + 10:.1f}" y="{cy + 4:.1f}">{clean(format(r["diff"], "+.3f"))}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def reliability(path: Path) -> None:
    counts = success_counts()
    width, row, top, bottom, left, right = 720, 40, 52, 24, 110, 24
    height = top + row * len(counts) + bottom
    span = width - left - right
    parts = header(width, height, "Share of core-test tasks by how many of four runs pass, for each model")
    x = left
    parts.append(f'<text class="t" x="{left - 14}" y="22" text-anchor="end">Runs passed</text>')
    for c in range(K + 1):
        parts.append(f'<rect class="c{c}" x="{x}" y="10" width="18" height="18" rx="3"/><text class="t" x="{x + 26}" y="24">{c} of 4</text>')
        x += 96
    for i, (name, values) in enumerate(counts.items()):
        y = top + row * i
        parts.append(f'<text class="t" x="{left - 14}" y="{y + 22}" text-anchor="end">{name}</text>')
        x = float(left)
        for c in range(K + 1):
            share = float((values == c).mean())
            w = share * span
            parts.append(f'<rect class="c{c} gap" x="{x:.1f}" y="{y + 6}" width="{max(w, 0):.1f}" height="26"><title>{name}: {share:.1%} of tasks pass {c} of 4 runs</title></rect>')
            if share >= 0.055:
                tone = "on-dark" if c in (3, 4) else "on-light"
                parts.append(f'<text class="{tone}" x="{x + w / 2:.1f}" y="{y + 24}" text-anchor="middle">{share:.0%}</text>')
            x += w
    parts.append("</svg>")
    path.write_text("\n".join(parts))


if __name__ == "__main__":
    out = Path("docs/images")
    forest(out / "analysis-paired-differences.svg")
    reliability(out / "analysis-reliability.svg")
