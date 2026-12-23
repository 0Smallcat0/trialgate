"""Turn the result.json files into results.csv, and count the verdicts.

python study/collect.py RESULTS_DIR [--lookahead lookahead.json] [--write study]
python study/collect.py RESULTS_DIR --compare study/results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

CONTROLS = {
    "PlantedEdge.py",
    "PlantedEdge60.py",
    "PlantedEdge90.py",
    "PlantedEdge100.py",
    "PureNoise.py",
}
FIELDS = (
    "strategy file folder market timeframe verdict trials workers trades_in_sample "
    "days_with_a_close pbo deflated_sharpe deflated_sharpe_2x_costs profit_in_sample "
    "profit_holdout published_profit_in_sample published_profit_holdout "
    "published_trades_in_sample published_trades_holdout coins_held_in_sample "
    "coins_held_holdout trialgate_qualified note"
).split()


def verdict(row: dict, biased: set[str]) -> str:
    """PREREG.md's table, first match wins."""
    stage = row["stage"]
    if "did not finish" in row.get("error", ""):
        return "too slow"
    if row["lookahead_folder"] and stage != "load":
        return "uses future data"
    if stage in ("load", "hyperopt"):
        return "did not run"
    if stage == "judge" and not row.get("pick_trades"):
        return "never traded"
    if stage != "done":
        return "did not run"
    gates = {name: gate["passed"] for name, gate in row["gates"].items()}
    if row["pick_profit"] <= 0:
        return "loses money"
    if not (gates["gate3"] and gates["gate4"]):
        return "luck not ruled out"
    if not gates["gate2"]:
        return "too few trading days"
    if not (gates["gate8"] and gates["gate9"]):
        return "costs eat it"
    if row["file"] in biased:
        return "uses future data"
    return "survives" if row["tuned_holdout"]["profit"] > 0 else "fails on new data"


def flat(row: dict, biased: set[str]) -> dict:
    gates = {name: gate["value"] for name, gate in row.get("gates", {}).items()}
    published = row.get("published_in_sample", {})
    return {
        "strategy": row["strategy"],
        "file": row["file"],
        "folder": row.get("folder", ""),
        "market": row["market"],
        "timeframe": row["timeframe"],
        "verdict": verdict(row, biased),
        "trials": row.get("trials", ""),
        "workers": row.get("workers", 4 if "trials" in row else ""),
        "trades_in_sample": row.get("pick_trades", ""),
        "days_with_a_close": int(gates["gate2"]) if "gate2" in gates else "",
        "pbo": number(gates.get("gate3")),
        "deflated_sharpe": number(gates.get("gate4")),
        "deflated_sharpe_2x_costs": number(gates.get("gate9")),
        "profit_in_sample": number(row.get("pick_profit")),
        "profit_holdout": number(row.get("tuned_holdout", {}).get("profit")),
        "published_profit_in_sample": number(published.get("profit")),
        "published_profit_holdout": number(row.get("published_holdout", {}).get("profit")),
        "published_trades_in_sample": published.get("trades", ""),
        "published_trades_holdout": row.get("published_holdout", {}).get("trades", ""),
        "coins_held_in_sample": number(published.get("coins_held")),
        "coins_held_holdout": number(row.get("published_holdout", {}).get("coins_held")),
        "trialgate_qualified": row.get("qualified", ""),
        "note": row.get("error", ""),
    }


def number(value: float | None) -> str:
    return "" if value is None else f"{value:.4f}"


def percent(value: str) -> str:
    if value == "":
        return ""
    share = float(value) * 100
    return f"{share:+,.0f}%" if abs(share) >= 0.5 else f"{share:+.1f}%"


def table(rows: list[dict]) -> str:
    """The README table: every file, the controls last."""
    head = (
        "| Strategy | As published, 2021-2024 | As published, 2025-2026 "
        "| Tuned, 2021-2024 | Tuned, 2025-2026 | PBO | Deflated Sharpe | Verdict |"
    )
    lines = [head, "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in rows:
        cells = [f"{row['strategy']}{' (control)' if row['file'] in CONTROLS else ''}"]
        cells += [
            percent(row[field])
            for field in (
                "published_profit_in_sample",
                "published_profit_holdout",
                "profit_in_sample",
                "profit_holdout",
            )
        ]
        cells += [f"{float(row[f]):.2f}" if row[f] else "" for f in ("pbo", "deflated_sharpe")]
        lines.append("| " + " | ".join([*cells, row["verdict"]]) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--lookahead", type=Path)
    parser.add_argument("--write", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    biased = set(json.loads(args.lookahead.read_text())) if args.lookahead else set()
    rows = [
        flat(json.loads(path.read_text(encoding="utf-8")), biased)
        for path in args.results.rglob("result.json")
    ]
    rows.sort(key=lambda row: (row["file"] in CONTROLS, row["strategy"].lower()))
    if args.compare:
        with args.compare.open(encoding="utf-8", newline="") as handle:
            before = {row["file"]: row for row in csv.DictReader(handle)}
        different = 0
        for row in rows:
            old = before[row["file"]]
            changed = [f for f in FIELDS if str(row[f]) != old[f]]
            same = row["verdict"] == old["verdict"]
            different += not same
            print(f"{row['strategy']}: {'same verdict' if same else 'DIFFERENT'}: {old['verdict']}")
            for field in changed:
                print(f"    {field}: {old[field]} -> {row[field]}")
        return 1 if different else 0
    counts: dict[str, int] = {}
    for row in rows:
        if row["file"] not in CONTROLS:
            counts[row["verdict"]] = counts.get(row["verdict"], 0) + 1
        else:
            print(f"control {row['strategy']}: {row['verdict']}")
    print(sum(counts.values()), "files:", counts)
    if args.write:
        with (args.write / "results.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (args.write / "TABLE.md").write_text(table(rows), encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
