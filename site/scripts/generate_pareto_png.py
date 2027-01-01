"""Render the MI300X fallback chart with Matplotlib and its bundled fonts."""

import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch


SITE = Path(__file__).resolve().parents[1]
BG, PANEL, EDGE = "#0b1218", "#0f1821", "#203142"
INK, MUTED, TEAL = "#eaf2f7", "#9db1c4", "#5eead4"
MONO = "DejaVu Sans Mono"
STYLES = {
    "selkie": (TEAL, "D"),
    "sky": ("#60a5fa", "^"),
    "coral": ("#fb7185", "o"),
}

# Offsets in points, keyed by concurrency so legend or source order can change.
OFFSETS = {
    "selkie": {1: (-12, -16), 4: (0, -21), 16: (12, 6), 64: (12, 6)},
    "sky": {1: (0, -15), 4: (9, 0), 16: (9, 0), 64: (-12, 8)},
    "coral": {1: (-9, 0), 4: (-9, 0), 16: (-9, -3), 64: (-9, -8)},
}


def main():
    data = json.loads((SITE / "data/benchmarks.json").read_text(encoding="utf-8"))
    version = data.get("selkie_version", "0.3.0")
    amd = next(p for p in data["pareto_platforms"] if p["id"] == "amd")
    tab = next(t for t in amd["tabs"] if t.get("comparison") == "sweep")
    series = {s["style"]: s for s in tab["series"]}
    primary_engine = series["selkie"]["engine"]
    if version not in primary_engine:
        primary_engine = primary_engine.replace("Selkie", f"Selkie {version}", 1)
    rates = {k: {p["c"]: p["y"] for p in s["points"]} for k, s in series.items()}
    selkie = rates["selkie"]
    ratios = {c: f"{y / rates['sky'][c]:.2f}×" for c, y in selkie.items()}

    fig = Figure(figsize=(12, 5.4), dpi=250, facecolor=BG)
    canvas = FigureCanvasAgg(fig)

    def panel(x, y, w, h, radius, fill, stroke, zorder):
        # Use inches for equal corner radii on both axes.
        fig.add_artist(FancyBboxPatch(
            (x * 12, y * 5.4), w * 12, h * 5.4, transform=fig.dpi_scale_trans,
            boxstyle=f"round,pad=0,rounding_size={radius}", facecolor=fill,
            edgecolor=stroke, linewidth=0.7, zorder=zorder,
        ))

    def label(x, y, text, size, color=MUTED, font=MONO, **kwargs):
        fig.text(x, y, text, fontsize=size, family=font, color=color,
                 va="center", zorder=5, **kwargs)

    panel(.001, .002, .998, .996, .15, BG, EDGE, -3)
    panel(.035, .089, .93, .713, .11, PANEL, EDGE, -2)
    for x, y, end, color, lw in [(.035, .951, .054, TEAL, 1.4),
                                 (.055, .801, .1, TEAL, 1.7),
                                 (.055, .173, .945, EDGE, .65),
                                 (.035, .065, .965, EDGE, .65)]:
        fig.add_artist(Line2D([x, end], [y, y], color=color, lw=lw, transform=fig.transFigure))
    label(.061, .951, f"AMD MI300X   ·   INFERENCEX   /   SELKIE {version}", 7.5, TEAL, weight="bold")
    label(.96, .951, "  MATCHED 4-BIT  ·  BF16 KV & lm_head  ", 6.9, TEAL, ha="right",
          bbox=dict(boxstyle="round,pad=.55,rounding_size=1", fc="#0e2529", ec=TEAL, lw=.5))
    label(.035, .89, "AMD MI300X · 4-bit Qwen3-8B — Interactivity vs. throughput",
          16.5, INK, "DejaVu Serif", weight="bold")
    label(.035, .838, "Selkie 1k/128  ·  HTTP baselines 1k/1k    ·    Real weights    ·    "
          "Concurrency  1 → 4 → 16 → 64    ·    Throughput on a log scale", 8.7, font="DejaVu Sans")

    ax = fig.add_axes([.084, .266, .86, .485], facecolor="none")
    ax.set_yscale("log")
    ax.set_xlim(0, 320)
    ax.set_ylim(50, 7500)
    ax.set_xticks(range(0, 301, 50))
    ax.set_yticks([50, 100, 250, 500, 1000, 2000, 4000], ["50", "100", "250", "500", "1k", "2k", "4k"])
    ax.minorticks_off()
    ax.tick_params(colors=MUTED, labelsize=7, length=0, pad=6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set(color="#34495c", linewidth=.6)
    ax.grid(axis="x", color=EDGE, linewidth=.55, linestyle=(0, (4, 5)))
    ax.grid(axis="y", color=EDGE, linewidth=.55)
    ax.set_xlabel("Interactivity (tok/s/user)", family=MONO, color=MUTED, size=7.2, labelpad=6)
    label(.042, .77, "tok/s/GPU", 6.7)
    label(.931, .725, "Better ↗", 7.3, TEAL, "DejaVu Sans", ha="right", weight="bold",
          bbox=dict(boxstyle="round,pad=.48", fc="#0e2529", ec=TEAL, lw=.55))
    panel(.65, .564, .288, .116, .055, "#0b2025", TEAL, 3)
    label(.663, .651, f"{primary_engine} {series['selkie']['precision']}", 8.8, INK, "DejaVu Sans", weight="bold")
    label(.663, .621, f"{selkie[1]:.2f} tok/s at c=1   ·   {max(selkie.values()):,.2f} peak",
          7.1, TEAL, weight="bold")
    label(.663, .591, f"{ratios[1]} vs SGLang  ·  {selkie[1] / rates['coral'][1]:.2f}× vs vLLM at c=1", 6.5)

    handles = []
    for style, (color, marker) in STYLES.items():
        s = series[style]
        primary = style == "selkie"
        xs = [p["x"] for p in s["points"]]
        ys = [p["y"] for p in s["points"]]
        if primary:
            for width, alpha in [(10, .05), (6, .1), (3.5, .2)]:
                ax.plot(xs, ys, color=color, alpha=alpha, lw=width, solid_capstyle="round")
            ax.scatter(xs, ys, s=190, facecolor="none", edgecolor=TEAL, linewidth=.5, zorder=3)
        engine_name = primary_engine if primary else s["engine"]
        name = f"{engine_name} ({s['precision']})"
        line, = ax.plot(xs, ys, label=name, color=color, lw=1.6, marker=marker,
                        markersize=6 if primary else 5.2, markeredgewidth=1.1,
                        markeredgecolor=INK if primary else color,
                        markerfacecolor=TEAL if primary else PANEL, zorder=4)
        handles.append(line)
        for p in s["points"]:
            c = p["c"]
            dx, dy = OFFSETS[style][c]
            text = f"c={c} · {p['y']:,.2f}"
            if primary:
                text += f"  ({p['x']:.2f}/user)"
            ax.annotate(text, (p["x"], p["y"]), xytext=(dx, dy), textcoords="offset points",
                        color=color, fontsize=6.6, family=MONO, weight="bold" if primary else "normal",
                        ha="center" if dx == 0 else "left" if dx > 0 else "right", va="center",
                        bbox=dict(boxstyle="round,pad=.33", fc=PANEL,
                                  ec=TEAL if primary else "none", lw=.5), zorder=5)
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.5, .132), ncol=3,
               frameon=False, labelcolor=INK, columnspacing=4, fontsize=8.2)
    label(.035, .033, f"Selkie {version} vs SGLang   /   " + "    ·    ".join(
        f"c={c}  {value}" for c, value in ratios.items()), 6.8)
    label(.965, .033, "selkie-ml.org/benchmarks.html", 6.9, TEAL, ha="right")
    canvas.print_png(SITE / "assets/charts/bench_inferencex_pareto.png")


if __name__ == "__main__":
    main()
