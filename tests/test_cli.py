"""From a freqtrade hyperopt to a live verdict without writing Python."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from trialgate import append_trial
from trialgate.__main__ import main

FIXTURE = Path(__file__).parent / "fixtures" / "freqtrade"


def test_hyperopt_to_verdict_to_live_bands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry = str(tmp_path / "registry.jsonl")

    assert main(["import-freqtrade", str(FIXTURE), "--registry", registry]) == 0
    imported = capsys.readouterr().out
    assert "registered 8 new trials (1-8)" in imported
    assert "freqtrade's own pick (lowest loss) is trial" in imported
    pick = int(imported.split("is trial ")[1].split(",")[0])

    verdict = main(
        [
            "evaluate",
            registry,
            "--trial",
            str(pick),
            "--periods-per-year",
            "365",
            "--effective-trials",
            "8",
        ]
    )
    report = capsys.readouterr().out
    assert verdict == 1  # eight epochs of a sample strategy over six months are not evidence
    assert "data floor (gate 2)" in report
    assert "cost stress (gate 9)" in report
    assert "at 2x the costs" in report
    assert report.rstrip().endswith("NOT QUALIFIED")

    judge = ["evaluate", registry, "--trial", str(pick), "--periods-per-year", "365"]
    main([*judge, "--effective-trials", "8", "--cost-multiplier", "3"])
    assert "at 3x the costs" in capsys.readouterr().out
    main([*judge, "--effective-trials", "8", "--no-cost-stress"])
    assert "gate 9" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main([*judge, "--effective-trials", "8", "--no-cost-stress", "--cost-multiplier", "3"])
    capsys.readouterr()

    bands = str(tmp_path / "live_bands.json")
    lock_args = ["live-lock", registry, "--trial", str(pick), "--horizon", "30", "--out", bands]
    assert main(lock_args) == 0
    assert "LOCKED  gate 6 for trial" in capsys.readouterr().out

    calm = tmp_path / "live.csv"
    calm.write_text("date,return\n2026-11-01,0.0\n2026-11-02,0.0001\n", encoding="utf-8")
    assert main(["live-check", bands, str(calm), "--registry", registry]) == 0
    assert capsys.readouterr().out.startswith("PENDING  live deviation (gate 6): 2 of 30")

    crash = tmp_path / "crash.json"
    crash.write_text("[-0.2, -0.2, -0.2]", encoding="utf-8")
    assert main(["live-check", bands, str(crash)]) == 1
    assert capsys.readouterr().err.startswith("STOP  live deviation (gate 6)")


@pytest.mark.parametrize(
    "text",
    [
        "-50%\n0.01\n",
        '{"returns": [-0.5, -0.5]}',
        "-0.5 -0.5 -0.5",
        "return",
        '"-50%"\n0.01\n',
    ],
)
def test_live_check_refuses_a_first_line_it_cannot_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str
) -> None:
    bands = _locked_bands(tmp_path)
    live = tmp_path / "live.txt"
    live.write_text(text, encoding="utf-8")

    assert main(["live-check", bands, str(live)]) == 1
    assert "is not a return" in capsys.readouterr().err


def test_live_check_reads_a_bom_and_skips_a_header(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bands = _locked_bands(tmp_path)
    live = tmp_path / "live.txt"
    for text in ("[-0.5, -0.5]", "date,return_1d\n2026-11-01,-0.5\n"):
        live.write_text(text, encoding="utf-8-sig")
        assert main(["live-check", bands, str(live)]) == 1
        assert "STOP" in capsys.readouterr().err


def test_a_path_the_console_cannot_encode_still_verifies(tmp_path: Path) -> None:
    folder = tmp_path / "\u6570\u636e with space"
    registry = str(folder / "r.jsonl")
    folder.mkdir()
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    imported, verified = (
        subprocess.run(
            [sys.executable, "-m", "trialgate", *args], env=env, capture_output=True, timeout=60
        )
        for args in (
            ["import-freqtrade", str(FIXTURE), "--registry", registry],
            ["verify", registry],
        )
    )

    assert imported.returncode == 0
    assert b'r.jsonl" --trial' in imported.stdout
    assert verified.returncode == 0
    assert b"\\u6570" in verified.stdout


def _locked_bands(tmp_path: Path) -> str:
    registry, bands = str(tmp_path / "r.jsonl"), str(tmp_path / "bands.json")
    now = datetime(2026, 1, 1, tzinfo=UTC)
    append_trial(
        registry,
        recorded_at=now,
        code_version="",
        strategy_id="s",
        parameters={},
        universe=("X",),
        data_start=now,
        data_end=now,
        cost_assumptions={},
        metrics={},
        operator_note="",
        period_returns=[0.01, -0.01] * 50,
    )
    assert main(["live-lock", registry, "--trial", "1", "--horizon", "10", "--out", bands]) == 0
    return bands
