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
        rows = [row for row in csv.DictReader(handle) if row["profit_holdout"]]
    real = [row for row in rows if row["folder"] != "controls"]
    shown = [row for row in real if row["verdict"] != "uses future data"]
    xs = [yearly(row["profit_in_sample"], YEARS["in"]) for row in shown]
    ys = [yearly(row["profit_holdout"], YEARS["out"]) for row in shown]
    hold_in = yearly(shown[0]["coins_held_in_sample"], YEARS["in"])
    hold_out = yearly(shown[0]["coins_held_holdout"], YEARS["out"])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    figure, axes = plt.subplots(figsize=(9, 6.2), dpi=160)
    axes.axhline(0, color="#444", linewidth=1)
    axes.axvline(0, color="#ccc", linewidth=1)
    winners = [y > 0 for y in ys]
    for flag, color in ((False, "#c2410c"), (True, "#0f766e")):
        axes.scatter(
            [x for x, w in zip(xs, winners, strict=True) if w is flag],
            [y for y, w in zip(ys, winners, strict=True) if w is flag],
            s=46, color=color, alpha=0.8, edgecolor="white", linewidth=0.8,
        )  # fmt: skip
    made = sum(x > 0 for x in xs)
    kept = sum(x > 0 and y > 0 for x, y in zip(xs, ys, strict=True))
    axes.set_title(
        f"{made} strategies made money in the tuned backtest. {kept} of them "
        "made money on the next 23 months.",
        loc="left", fontsize=12.5, fontweight="bold", pad=14,
    )  # fmt: skip
    axes.set_xlabel("Return per year in the backtest, best of 100 settings, 2021-2024 (%)")
    axes.set_ylabel("Return per year on unseen data, 2025-2026 (%)")
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(color="#eee", linewidth=0.8)
    axes.set_axisbelow(True)
    figure.text(
        0.01, 0.01,
        f"One dot per strategy file, after fees. Holding the same coins: {hold_in:+.0f}% a year, "
        f"then {hold_out:+.0f}%.",
        fontsize=9, color="#555",
    )  # fmt: skip
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(HERE / "chart.png")
    print(len(shown), "dots", made, "made money in-sample,", kept, "kept it")


if __name__ == "__main__":
    main()
