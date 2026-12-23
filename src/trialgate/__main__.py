"""Command line: audit a registry, fill it from an optimizer, judge, and watch live.

The point of a tamper-evident registry is that someone who does not trust you
can check it. That person should not have to write Python:

    trialgate verify state/registry.jsonl

Exit status is 0 when the chain is intact and 1 when it is not, so this drops
straight into CI or a pre-commit hook.

A freqtrade user goes from hyperopt to a verdict without writing Python either:

    trialgate import-freqtrade user_data/hyperopt_results --registry state/registry.jsonl
    trialgate evaluate state/registry.jsonl --trial 412 --periods-per-year 365 \\
        --effective-trials 500
    trialgate live-lock state/registry.jsonl --trial 412 --horizon 90 \\
        --out state/live_bands.json
    trialgate live-check state/live_bands.json live_returns.txt

``evaluate`` exits 1 when the trial is not qualified and ``live-check`` exits 1
on STOP, so both can gate a deploy script.

The gates are software too. ``mutation-check`` plants a wrong constant, a flipped
branch and a shifted boundary in a gate's source and exits 1 if the tests still
pass on any of them:

    trialgate mutation-check src/trialgate/gates.py --tests tests/test_gates.py

``cleanroom-check`` judges a rebuild of ``evaluate_gates`` made from
docs/cleanroom/SPEC.md alone: nothing in its folder may come from the original,
and its verdicts must match the original's at every threshold.
"""

from __future__ import annotations

import argparse
import errno
import io
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from trialgate.registry import verify_chain

# What a wrong path, a wrong trial id or a refused lock raises (every trialgate
# error is a ValueError). The message is the whole answer; the traceback above
# it only hid it.
_USER_ERRORS = (OSError, ValueError)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="trialgate",
        description="Tell a backtest that is skill from one that is luck: register every "
        "trial, judge the candidate, then watch it live.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    verify = subcommands.add_parser(
        "verify",
        help="check the registry hash chain and report what it proves",
    )
    verify.add_argument("registry", help="path to the registry JSONL file")

    subcommands.add_parser(
        "demo",
        help="optimize 4 parameters over a pure random walk and watch the gates reject it",
    )

    freqtrade = subcommands.add_parser(
        "import-freqtrade",
        help="register every freqtrade hyperopt epoch (.fthypt) as a trial",
    )
    freqtrade.add_argument("results", help="a .fthypt file or user_data/hyperopt_results")
    freqtrade.add_argument("--registry", required=True, help="registry JSONL to append to")
    freqtrade.add_argument("--holdout", help="gate 5 lock file to enforce")
    freqtrade.add_argument("--code-version", default="unrecorded", help="e.g. a git commit")

    evaluate = subcommands.add_parser("evaluate", help="judge one registered trial")
    evaluate.add_argument("registry")
    evaluate.add_argument("--trial", type=int, required=True, help="candidate trial id")
    evaluate.add_argument("--periods-per-year", type=int, required=True)
    evaluate.add_argument(
        "--effective-trials",
        type=int,
        required=True,
        help="how many independent tries; the registered N is the conservative choice",
    )
    evaluate.add_argument("--strategy", help="judge only trials with this strategy_id")
    evaluate.add_argument("--stop-loss", type=float, help="hard stop as a fraction, for gate 7")
    evaluate.add_argument(
        "--autocorrelation", choices=("report", "adjust", "ignore"), default="report"
    )
    stress = evaluate.add_mutually_exclusive_group()
    stress.add_argument(
        "--cost-multiplier",
        type=float,
        default=2.0,
        help="gate 9 charges the recorded costs this many times over (default 2)",
    )
    stress.add_argument(
        "--no-cost-stress",
        action="store_true",
        help="skip gate 9, for a registry whose trials carry no period costs",
    )

    lock = subcommands.add_parser("live-lock", help="gate 6: lock the live bands before going live")
    lock.add_argument("registry")
    lock.add_argument("--trial", type=int, required=True, help="the trial going live")
    lock.add_argument("--horizon", type=int, required=True, help="live periods to watch")
    lock.add_argument("--out", required=True, help="where to write the lock file")
    lock.add_argument("--false-alarm", type=float, default=0.05)
    lock.add_argument("--seed", type=int, default=0)

    check = subcommands.add_parser("live-check", help="gate 6: judge live returns so far")
    check.add_argument("bands", help="the lock file live-lock wrote")
    check.add_argument("returns", help="live returns: a JSON list, or one number per line")
    check.add_argument("--registry", help="recompute the bands from it to confirm the lock")

    mutation = subcommands.add_parser(
        "mutation-check",
        help="plant a wrong constant, branch and boundary in a gate and check the tests object",
    )
    mutation.add_argument("target", help="the .py file to break, e.g. src/trialgate/gates.py")
    mutation.add_argument(
        "--tests", nargs="+", default=["tests"], help="pytest paths to judge each mutant with"
    )
    mutation.add_argument(
        "--name",
        nargs="+",
        help="only plant inside these functions or module-level names (e.g. DEFAULT_MIN_DSR)",
    )
    mutation.add_argument(
        "--kind", nargs="+", choices=("constant", "branch", "boundary"), help="default: all three"
    )
    mutation.add_argument("--workers", type=int, default=4, help="mutants run in parallel")
    mutation.add_argument("--timeout", type=float, default=300.0, help="seconds per mutant")
    mutation.add_argument(
        "--min-score",
        type=float,
        default=1.0,
        help="exit 0 when each kind catches at least this share (default 1: every mutant)",
    )

    cleanroom = subcommands.add_parser(
        "cleanroom-check",
        help="check a rebuild made from SPEC.md alone against the original gate",
    )
    cleanroom.add_argument("rebuilt", help="the .py file room B wrote")
    cleanroom.add_argument("--function", default="evaluate_gates")
    cleanroom.add_argument(
        "--room", help="room B's folder, searched for copied code (default: the file's folder)"
    )

    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        # A path the console cannot encode must not turn an intact registry into exit 1.
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="backslashreplace")
    try:
        status = _run(args)
        sys.stdout.flush()
        return status
    except _USER_ERRORS as exc:
        if _is_closed_pipe(exc):
            # The reader (``| head``) left. Point stdout at nothing so that the
            # flush at exit does not raise again.
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1


def _is_closed_pipe(exc: Exception) -> bool:
    if isinstance(exc, BrokenPipeError):
        return True
    # Windows reports the same thing as EINVAL with no file name.
    return (
        sys.platform == "win32"
        and isinstance(exc, OSError)
        and exc.errno == errno.EINVAL
        and exc.filename is None
    )


def _run(args: argparse.Namespace) -> int:
    if args.command == "demo":
        from trialgate.demo import run_demo

        return run_demo()
    if args.command == "import-freqtrade":
        return _import_freqtrade(args)
    if args.command == "evaluate":
        return _evaluate(args)
    if args.command == "live-lock":
        return _live_lock(args)
    if args.command == "live-check":
        return _live_check(args)
    if args.command == "mutation-check":
        return _mutation_check(args)
    if args.command == "cleanroom-check":
        return _cleanroom_check(args)

    # verify_chain() reads an absent file as an empty registry, which is right
    # for a log about to be started and wrong for one being audited: a mistyped
    # path printed OK and exited 0.
    if not Path(args.registry).is_file():
        print(f"FAIL  {args.registry}\n      no registry file at this path", file=sys.stderr)
        return 1
    report = verify_chain(args.registry)
    print(report.summary(), file=sys.stdout if report.ok else sys.stderr)
    return 0 if report.ok else 1


def _import_freqtrade(args: argparse.Namespace) -> int:
    from trialgate.capture import CAPTURE_SOURCE, import_freqtrade_results
    from trialgate.registry import load_trials

    report = import_freqtrade_results(
        args.results, args.registry, code_version=args.code_version, holdout=args.holdout
    )
    print(report.summary())
    imported = [
        trial
        for trial in load_trials(args.registry)
        if trial.metrics.get(CAPTURE_SOURCE, "").startswith("freqtrade:")
        and "loss" in trial.metrics
    ]
    if imported:
        registry = f'"{args.registry}"' if " " in args.registry else args.registry
        best = min(imported, key=lambda trial: float(trial.metrics["loss"]))
        print(
            f"freqtrade's own pick (lowest loss) is trial {best.trial_id}, "
            f"{best.metrics[CAPTURE_SOURCE].removeprefix('freqtrade:')}. Judge it with:\n"
            f"  trialgate evaluate {registry} --trial {best.trial_id} "
            f"--periods-per-year 365 --effective-trials {len(imported)}"
            + (f" --strategy {best.strategy_id}" if " " not in best.strategy_id else "")
        )
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from trialgate.gates import evaluate_registry

    report = evaluate_registry(
        args.registry,
        candidate_trial_id=args.trial,
        periods_per_year=args.periods_per_year,
        effective_trials=args.effective_trials,
        strategy_id=args.strategy,
        stop_loss_fraction=args.stop_loss,
        autocorrelation=args.autocorrelation,
        cost_multiplier=None if args.no_cost_stress else args.cost_multiplier,
    )
    print(report.summary())
    return 0 if report.passed else 1


def _mutation_check(args: argparse.Namespace) -> int:
    from trialgate.mutation import KINDS, run_mutation_check

    report = run_mutation_check(
        args.target,
        tests=args.tests,
        kinds=args.kind or KINDS,
        names=args.name,
        timeout=args.timeout,
        workers=args.workers,
        min_score=args.min_score,
    )
    print(report.summary(), file=sys.stdout if report.passed else sys.stderr)
    return 0 if report.passed else 1


def _cleanroom_check(args: argparse.Namespace) -> int:
    from trialgate.cleanroom import run_cleanroom_check

    report = run_cleanroom_check(args.rebuilt, function=args.function, room=args.room)
    print(report.summary(), file=sys.stdout if report.passed else sys.stderr)
    return 0 if report.passed else 1


def _live_lock(args: argparse.Namespace) -> int:
    from trialgate.live import lock_live_bands

    bands = lock_live_bands(
        args.out,
        registry=args.registry,
        candidate_trial_id=args.trial,
        horizon=args.horizon,
        locked_at=datetime.now(tz=UTC),
        false_alarm_rate=args.false_alarm,
        seed=args.seed,
    )
    last = bands.horizon - 1
    print(
        f"LOCKED  gate 6 for trial {bands.candidate_trial_id} -> {args.out}\n"
        f"        over {bands.horizon} live periods, STOP if cumulative return falls "
        f"below {bands.min_cumulative_return[last]:+.2%}, drawdown exceeds "
        f"{bands.max_drawdown[last]:.2%}, or {bands.max_losing_streak[last]} losing periods "
        "run in a row (tighter bands apply earlier; see the file)\n"
        f"        false alarm on a strategy that is what its backtest says: "
        f"{bands.measured_false_alarm_rate:.1%} (target {bands.false_alarm_rate:.0%})\n"
        f"        the same returns with no edge are stopped {bands.power_if_no_edge:.0%} of the "
        "time; a longer horizon raises that"
    )
    return 0


def _live_check(args: argparse.Namespace) -> int:
    from trialgate.live import check_live

    text = Path(args.returns).read_text(encoding="utf-8-sig").strip()
    returns: list[float] = []
    if text.startswith("["):
        returns = [float(value) for value in json.loads(text)]
    else:
        # One return per line; a CSV whose last column is the return, with or
        # without a header row, reads the same way.
        rows = [line for line in text.splitlines() if line.strip() and line.lstrip()[0] != "#"]
        for index, line in enumerate(rows):
            cell = line.split(",")[-1].strip()
            try:
                returns.append(float(cell))
            except ValueError as exc:
                # Only a name above at least one return is a header. "-50%" or a
                # JSON object there is a return that would silently go missing.
                name = cell.strip("\"'")[:1]
                if index != 0 or len(rows) == 1 or not (name.isalpha() or name == "_"):
                    msg = f"{args.returns}: {cell[:40]!r} is not a return (write -5% as -0.05)"
                    raise ValueError(msg) from exc
    verdict = check_live(args.bands, returns, registry=args.registry)
    print(verdict.summary(), file=sys.stderr if verdict.status == "STOP" else sys.stdout)
    return 1 if verdict.status == "STOP" else 0


if __name__ == "__main__":
    raise SystemExit(main())
