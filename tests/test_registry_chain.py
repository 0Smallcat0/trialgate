from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from trialgate import (
    RegistryTamperError,
    TrialRecord,
    TrialRegistryError,
    append_trial,
    load_trials,
    verify_chain,
)
from trialgate.__main__ import main

_NOW = datetime(2026, 7, 2, 12, 0, tzinfo=UTC)
_GENESIS = "0" * 64


def _append(path: Path, note: str, sharpe: str = "1.1") -> TrialRecord:
    return append_trial(
        path,
        recorded_at=_NOW,
        config_hash="hash-a",
        code_version="abc1234",
        strategy_id="daily_trend_ensemble",
        parameters={"lookbacks": "20,65,150,200"},
        universe=("BTCUSDT",),
        data_start=_NOW - timedelta(days=400),
        data_end=_NOW - timedelta(days=10),
        cost_assumptions={"fee_bps": "10"},
        metrics={"annualized_sharpe": sharpe},
        operator_note=note,
    )


def _write_legacy(path: Path, trial_id: int, note: str) -> None:
    """A record in the pre-chain format: no prev_hash field at all."""

    record = TrialRecord(
        trial_id=trial_id,
        recorded_at=_NOW,
        config_hash="hash-legacy",
        code_version="0000000",
        strategy_id="daily_trend_ensemble",
        parameters={},
        universe=("BTCUSDT",),
        data_start=_NOW - timedelta(days=400),
        data_end=_NOW - timedelta(days=10),
        cost_assumptions={},
        metrics={"annualized_sharpe": "0.8"},
        operator_note=note,
    )
    assert "prev_hash" not in record.to_json_dict()
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record.to_json_dict(), sort_keys=True) + "\n")


def _rewrite_line(path: Path, index: int, mutate: str | None) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    if mutate is None:
        del lines[index]
    else:
        row = json.loads(lines[index])
        row["operator_note"] = mutate
        lines[index] = json.dumps(row, sort_keys=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_records_chain_to_their_predecessor(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"

    first = _append(registry_path, "first")
    second = _append(registry_path, "second")

    assert first.prev_hash == _GENESIS
    assert second.prev_hash == first.entry_hash
    assert verify_chain(registry_path).head == second.entry_hash
    assert load_trials(registry_path) == (first, second)


def test_absent_registry_verifies_as_empty(tmp_path: Path) -> None:
    report = verify_chain(tmp_path / "absent.jsonl")

    assert report.ok
    assert (report.total_trials, report.sealed_trials, report.head) == (0, 0, _GENESIS)


def test_editing_an_earlier_trial_breaks_the_chain(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _append(registry_path, "first")
    _append(registry_path, "second")

    _rewrite_line(registry_path, 0, "retconned")

    with pytest.raises(RegistryTamperError, match="breaks the hash chain"):
        load_trials(registry_path)


def test_deleting_a_trial_breaks_the_chain(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _append(registry_path, "embarrassing", sharpe="0.1")
    _append(registry_path, "flattering", sharpe="2.4")

    _rewrite_line(registry_path, 0, None)

    with pytest.raises(RegistryTamperError, match="breaks the hash chain"):
        load_trials(registry_path)


def test_reordering_trials_breaks_the_chain(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _append(registry_path, "first")
    _append(registry_path, "second")
    _append(registry_path, "third")

    lines = registry_path.read_text(encoding="utf-8").splitlines()
    lines[0], lines[1] = lines[1], lines[0]
    registry_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with pytest.raises(RegistryTamperError, match="breaks the hash chain"):
        load_trials(registry_path)


def test_appending_to_a_tampered_registry_is_refused(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _append(registry_path, "first")
    _append(registry_path, "second")
    _rewrite_line(registry_path, 0, "retconned")

    with pytest.raises(RegistryTamperError):
        _append(registry_path, "laundering append")


def test_first_chained_append_seals_the_legacy_history(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _write_legacy(registry_path, 1, "pre-chain trial")
    _write_legacy(registry_path, 2, "pre-chain trial")

    # Legacy-only registries load: nothing to verify, nothing sealed.
    assert len(load_trials(registry_path)) == 2
    assert verify_chain(registry_path).sealed_trials == 0

    _append(registry_path, "first chained trial")

    report = verify_chain(registry_path)
    assert (report.total_trials, report.sealed_trials) == (3, 2)

    _rewrite_line(registry_path, 0, "retconned legacy trial")
    with pytest.raises(RegistryTamperError, match="breaks the hash chain"):
        load_trials(registry_path)


def test_tail_edits_are_not_detectable_without_an_external_anchor(tmp_path: Path) -> None:
    """Documents the known limit: nothing anchors the last record locally."""

    registry_path = tmp_path / "registry.jsonl"
    _append(registry_path, "first")
    _append(registry_path, "last")

    _rewrite_line(registry_path, 1, "quietly rewritten")

    trials = load_trials(registry_path)
    assert trials[1].operator_note == "quietly rewritten"
    report = verify_chain(registry_path)
    assert report.ok
    # ...which is exactly why the report never claims the tail is sealed.
    assert report.sealed_trials == 1
    assert "truncation is undetectable" in report.summary()


def test_verify_chain_reports_a_broken_chain_instead_of_raising(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _append(registry_path, "first")
    _append(registry_path, "second")
    _rewrite_line(registry_path, 0, "retconned")

    report = verify_chain(registry_path)

    assert not report.ok
    assert report.problem is not None
    assert "void" in report.summary()


def test_cli_exit_status_reflects_chain_integrity(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _append(registry_path, "first")
    _append(registry_path, "second")

    assert main(["verify", str(registry_path)]) == 0

    _rewrite_line(registry_path, 0, "retconned")
    assert main(["verify", str(registry_path)]) == 1


def test_cli_verify_of_a_mistyped_path_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # It printed 「OK ... 0 trials」 and exited 0, which a CI check reads as a pass.
    assert main(["verify", str(tmp_path / "typo.jsonl")]) == 1
    assert "no registry file" in capsys.readouterr().err


def test_cli_errors_are_one_line_not_a_traceback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _append(registry_path, "first")

    code = main(
        [
            "evaluate",
            str(registry_path),
            "--trial",
            "9",
            "--periods-per-year",
            "252",
            "--effective-trials",
            "1",
        ]
    )

    assert code == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "Traceback" not in err


def _append_series(path: Path, seed: int) -> None:
    append_trial(
        path,
        recorded_at=_NOW,
        code_version="abc1234",
        strategy_id="daily_trend_ensemble",
        parameters={"seed": str(seed)},
        universe=("BTCUSDT",),
        data_start=_NOW - timedelta(days=400),
        data_end=_NOW - timedelta(days=10),
        cost_assumptions={"fee_bps": "10"},
        metrics={},
        operator_note="",
        period_returns=[0.01 * seed, -0.02, 0.005],
        period_costs=[0.001, 0.0, 0.0],
    )


@pytest.mark.parametrize("folder", ["returns", "costs"])
@pytest.mark.parametrize(
    ("content", "problem"),
    [
        (b"[1.0, 2.0]", "has been edited since"),
        (b"\xff\xfe", "has been edited since"),
        (None, "is missing"),
    ],
)
def test_verify_reports_an_edited_or_missing_series(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    folder: str,
    content: bytes | None,
    problem: str,
) -> None:
    """The record's hash is only evidence if the audit looks at the file it covers."""

    registry_path = tmp_path / "registry.jsonl"
    _append_series(registry_path, 1)
    _append_series(registry_path, 2)
    assert verify_chain(registry_path).ok

    series = tmp_path / f"registry.jsonl.{folder}" / "1.json"
    if content is None:
        series.unlink()
    else:
        series.write_bytes(content)

    report = verify_chain(registry_path)
    assert not report.ok
    assert report.problem is not None and problem in report.problem
    assert main(["verify", str(registry_path)]) == 1
    assert "trial 1" in capsys.readouterr().err


def test_a_path_that_cannot_be_read_is_reported_not_raised(tmp_path: Path) -> None:
    assert not verify_chain(tmp_path).ok


def test_bytes_that_are_not_utf8_are_reported_not_raised(tmp_path: Path) -> None:
    registry_path = tmp_path / "registry.jsonl"
    _append(registry_path, "first")
    with registry_path.open("ab") as handle:
        handle.write(b"\xff\xfe\n")

    report = verify_chain(registry_path)

    assert not report.ok
    assert report.problem is not None and "not valid UTF-8" in report.problem
    with pytest.raises(TrialRegistryError, match="not valid UTF-8"):
        load_trials(registry_path)


def test_an_append_after_a_stripped_last_newline_keeps_both_trials(tmp_path: Path) -> None:
    path = tmp_path / "registry.jsonl"
    _append(path, "first")
    _append(path, "second")
    path.write_bytes(path.read_bytes().rstrip(b"\r\n"))

    assert _append(path, "third").trial_id == 3
    assert [trial.operator_note for trial in load_trials(path)] == ["first", "second", "third"]
    assert verify_chain(path).ok


def test_two_processes_appending_keep_one_chain(tmp_path: Path) -> None:
    path = tmp_path / "registry.jsonl"
    script = (
        "import sys\n"
        "from datetime import UTC, datetime\n"
        "from trialgate import append_trial\n"
        "print('ready', flush=True)\n"
        "sys.stdin.readline()\n"
        "now = datetime(2026, 1, 1, tzinfo=UTC)\n"
        "for i in range(10):\n"
        "    append_trial(sys.argv[1], recorded_at=now, code_version='t', strategy_id='s',\n"
        "        parameters={'i': str(i), 'by': sys.argv[2]}, universe=('X',), data_start=now,\n"
        "        data_end=now, cost_assumptions={}, metrics={}, operator_note='',\n"
        "        period_returns=[i, 0.1])\n"
    )
    writers = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(path), name],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for name in ("a", "b")
    ]
    for writer in writers:
        assert writer.stdout is not None
        assert writer.stdout.readline() == "ready\n"
    for writer in writers:
        assert writer.stdin is not None
        writer.stdin.write("go\n")
        writer.stdin.flush()
    for writer in writers:
        writer.communicate(timeout=60)

    assert [writer.returncode for writer in writers] == [0, 0]
    assert verify_chain(path).ok
    trials = load_trials(path)
    assert [trial.trial_id for trial in trials] == list(range(1, 21))
    assert {(t.parameters["by"], t.parameters["i"]) for t in trials} == {
        (by, str(i)) for by in "ab" for i in range(10)
    }
