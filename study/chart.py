"""Draw study/chart.png from study/results.csv: python study/chart.py"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
YEARS = {"in": 4.0, "out": 23 / 12}


def yearly(profit: str, years: float) -> float:
    """Total profit as a compound yearly percentage."""
    return ((max(1 + float(profit), 0.0)) ** (1 / years) - 1) * 100


def main() -> None:
    with (HERE / "results.csv").open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["published_profit_holdout"]]
    dots = [
        (
            row["strategy"],
            yearly(row["published_profit_in_sample"], YEARS["in"]),
            yearly(row["published_profit_holdout"], YEARS["out"]),
        )
        for row in rows
        if row["folder"] not in ("controls", "lookahead_bias") and row["verdict"] != "never traded"
    ]
    before = sum(x > 0 for _, x, _ in dots)
    both = sum(x > 0 and y > 0 for _, x, y in dots)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    figure, axes = plt.subplots(figsize=(9, 6.2), dpi=160)
    axes.axhline(0, color="#444", linewidth=1)
    axes.axvline(0, color="#bbb", linewidth=1)
    for name, x, y in dots:
        color = "#0f766e" if y > 0 else "#c2410c"
        axes.scatter(x, y, s=46, color=color, alpha=0.8, edgecolor="white", linewidth=0.8)
        if y > 0:
            low = name == "BinHV45"
            axes.annotate(
                name,
                (x, y),
                xytext=(-58, 6) if low else (7, 5),
                textcoords="offset points",
                fontsize=9.5,
                color=color,
            )
    axes.set_title(
        f"{before} of {len(dots)} strategies made money in 2021-2024.\n"
        f"{both} of those {before} made money in 2025-2026.",
        loc="left",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    axes.set_xlabel("Return per year, 2021-2024 (%)")
    axes.set_ylabel("Return per year, January 2025 to November 2026 (%)")
    axes.set_ylim(-105, 25)
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(color="#eee", linewidth=0.8)
    axes.set_axisbelow(True)
    figure.text(
        0.01,
        0.01,
        "One dot per strategy file from freqtrade-strategies, run as published, after fees.",
        fontsize=9,
        color="#555",
    )
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(HERE / "chart.png")
    print(len(dots), "dots;", before, "made money before;", both, "in both periods")


if __name__ == "__main__":
    main()
