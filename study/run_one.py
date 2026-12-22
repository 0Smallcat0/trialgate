"""Judge one strategy file: python study/run_one.py FILE --data DATADIR --out OUTDIR

1. Backtest it as published, on 2021-2024 and on the held-back period.
2. Hyperopt it on 2021-2024 and register every epoch with trialgate.
3. Judge freqtrade's own pick with trialgate's gates.
4. Backtest that pick on the held-back period, once.
Writes OUTDIR/<name>/result.json, the log and the trial registry.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import config as study

HERE = Path(__file__).resolve().parent


OUT_OF_MEMORY = re.compile(r"MemoryError|Terminated|SIGKILL|exit -9|Unable to allocate")

ERROR_LINE = re.compile(r"[A-Za-z_.]*(Error|Exception): ")


class StepFailed(Exception):
    pass


def describe(path: Path) -> dict:
    """What the file says about itself, without running it."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    names = re.findall(r"^class\s+(\w+)\s*\(.*\bIStrategy\b.*\)", text, re.M)
    timeframe = re.search(r"^\s+timeframe\b[^=\n]*=\s*['\"](\w+)", text, re.M)
    futures = (
        path.parent.name == "futures"
        or re.search(r"^\s+can_short\b[^=\n]*=\s*True", text, re.M)
        or "/USDT:USDT" in text
    )
    return {
        "strategy": names[0] if names else path.stem,
        "is_strategy": bool(names),
        "timeframe": timeframe[1] if timeframe else "",
        "market": "futures" if futures else "spot",
        "own_parameters": len(
            re.findall(r"\b(?:Int|Decimal|Real|Categorical|Boolean)Parameter\(", text)
        ),
        "lookahead_folder": path.parent.name == study.LOOKAHEAD_DIR,
    }


class Runner:
    def __init__(self, work: Path, out: Path, info: dict, datadir: Path, epochs: int, jobs: int):
        self.work, self.out, self.info = work, out, info
        self.epochs, self.jobs = epochs, jobs
        coins = study.COINS_1M if info["timeframe"] == "1m" else study.COINS
        config = study.freqtrade_config(info["market"], coins)
        self.datadir = datadir
        self.config = work / "config.json"
        self.config.write_text(json.dumps(config))
        self.log = out / "log.txt"

    def freqtrade(self, *args: str, timeout: int) -> str:
        command = [sys.executable, str(HERE / "ft.py"), *args]
        command += ["--config", str(self.config), "--userdir", str(self.work)]
        command += ["--datadir", str(self.datadir)]
        command += ["--strategy", self.info["strategy"]]
        command += ["--strategy-path", str(self.work / "strategies")]
        command += ["--fee", str(study.FEE[self.info["market"]])]
        started = time.time()
        try:
            done = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=self.work,
                env={**os.environ, "COLUMNS": "200", "PYTHONHASHSEED": "0"},
            )
        except subprocess.TimeoutExpired as error:
            raise StepFailed(f"{args[0]} did not finish in time") from error
        text = done.stdout + done.stderr
        with self.log.open("a", encoding="utf-8") as log:
            log.write(f"\n$ {' '.join(args)}  [{time.time() - started:.0f}s]\n{text[-20000:]}")
        errors = [
            line.split(" - ERROR - ", 1)[1]
            for line in text.splitlines()
            if " - ERROR - " in line and line.split(" - ERROR - ", 1)[1].strip()
        ]
        if done.returncode == -9:
            raise StepFailed("killed: out of memory (exit -9)")
        if done.returncode != 0 or "Fatal exception" in text:
            lines = text.strip().splitlines()
            raised = [line for line in lines if ERROR_LINE.match(line)]
            reason = raised or errors or lines[-1:]
            raise StepFailed(reason[-1].strip()[:300] if reason else f"exit {done.returncode}")
        return text

    def backtest(self, label: str, timerange: str) -> dict:
        folder = self.work / label
        folder.mkdir()
        self.freqtrade(
            *("backtesting", "--timerange", timerange, "--cache", "none"),
            *("--export", "trades", "--backtest-directory", str(folder)),
            timeout=study.BACKTEST_LIMIT,
        )
        archive = next(folder.glob("*.zip"), None)
        if archive is None:
            raise StepFailed("the backtest wrote no result")
        with zipfile.ZipFile(archive) as handle:
            name = next(
                n
                for n in handle.namelist()
                if n.endswith(".json") and "config" not in n and self.info["strategy"] not in n
            )
            stats = json.loads(handle.read(name))["strategy"][self.info["strategy"]]
        return {
            "trades": stats["total_trades"],
            "profit": stats["profit_total"],
            "sharpe": stats["sharpe"],
            "max_drawdown": stats["max_drawdown_account"],
            "coins_held": stats["market_change"],
        }

    def hyperopt(self, timerange: str) -> Path:
        """Four workers; two, then one, when the runner has no memory for more."""
        results = self.work / "hyperopt_results"
        deadline = time.time() + study.HYPEROPT_LIMIT
        for jobs in (self.jobs, 2, 1):
            shutil.rmtree(results, ignore_errors=True)
            self.workers = jobs
            try:
                self.freqtrade(
                    *("hyperopt", "--timerange", timerange, "--spaces", "default"),
                    "--ignore-missing-spaces",
                    *("--epochs", str(self.epochs), "--hyperopt-loss", study.LOSS),
                    *("--random-state", str(study.RANDOM_STATE), "-j", str(jobs)),
                    timeout=max(60, int(deadline - time.time())),
                )
                break
            except StepFailed as error:
                if jobs == 1 or not OUT_OF_MEMORY.search(str(error)):
                    raise
        return results


def judge(results: Path, registry: Path, code_version: str) -> dict:
    from trialgate import evaluate_registry, load_trials
    from trialgate.capture import import_freqtrade_results

    report = import_freqtrade_results(results, registry, code_version=code_version)
    trials = load_trials(registry)
    pick = min(trials, key=lambda trial: float(trial.metrics["loss"]))
    gates = evaluate_registry(
        registry,
        candidate_trial_id=pick.trial_id,
        periods_per_year=365,
        effective_trials=len(trials),
    )
    values = {}
    for check in gates.checks:
        gate = int(re.search(r"gate (\d+)", check.gate)[1])
        values[f"gate{gate}"] = {"value": check.observed, "passed": check.passed}
    return {
        "trials": len(report.appended),
        "pick": pick.trial_id,
        "pick_profit": float(pick.metrics.get("profit_total", "nan")),
        "pick_trades": int(float(pick.metrics.get("total_trades", "0"))),
        "gates": values,
        "qualified": gates.passed,
        "report": gates.summary(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=study.EPOCHS)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--in-sample", default=study.IN_SAMPLE)
    parser.add_argument("--holdout", default=study.HOLDOUT)
    args = parser.parse_args()

    info = describe(args.file)
    out = args.out.resolve() / args.file.stem
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    result: dict = {
        "file": args.file.name,
        "folder": args.file.parent.name,
        **info,
        "stage": "load",
    }
    started = time.time()
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        (work / "strategies").mkdir()
        # The file alone: a settings .json beside it would change what is tested.
        shutil.copy(args.file, work / "strategies")
        run = Runner(work, out, info, args.data.resolve(), args.epochs, args.jobs)
        try:
            if not info["is_strategy"]:
                raise StepFailed("not a strategy file (no IStrategy class)")
            result["published_in_sample"] = run.backtest("a", args.in_sample)
            result["published_holdout"] = run.backtest("b", args.holdout)
            result["stage"] = "hyperopt"
            epochs = run.hyperopt(args.in_sample)
            result["workers"] = run.workers
            result["stage"] = "judge"
            result.update(judge(epochs, out / "registry.jsonl", study.STRATEGIES_COMMIT[:12]))
            # hyperopt wrote its pick beside the strategy; freqtrade now uses it.
            if not (work / "strategies" / f"{args.file.stem}.json").exists():
                raise StepFailed("hyperopt exported no parameters (no epoch traded)")
            result["stage"] = "holdout"
            result["tuned_in_sample"] = run.backtest("c", args.in_sample)
            result["tuned_holdout"] = run.backtest("d", args.holdout)
            result["stage"] = "done"
        except Exception as error:  # noqa: BLE001 - every failure is a row in the table
            result["error"] = f"{error}" if isinstance(error, StepFailed) else repr(error)[:300]
    result["minutes"] = round((time.time() - started) / 60, 1)
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "report"}, indent=1))
    print(result.get("report", ""))


if __name__ == "__main__":
    main()
