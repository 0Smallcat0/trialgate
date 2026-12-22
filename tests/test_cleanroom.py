"""The two-room check: the wall must catch copying, the oracle must catch a wrong rebuild."""

from __future__ import annotations

from pathlib import Path

import pytest

from trialgate.__main__ import main
from trialgate.cleanroom import (
    boundary_cases,
    differential_check,
    load_function,
    run_cleanroom_check,
    wall_check,
)

ROOT = Path(__file__).resolve().parents[1]
REBUILT = ROOT / "tests" / "fixtures" / "cleanroom" / "rebuilt_gates.py"
GATES = ROOT / "src" / "trialgate" / "gates.py"


def _variant(tmp_path: Path, old: str, new: str) -> Path:
    source = REBUILT.read_text(encoding="utf-8")
    assert source.count(old) == 1, f"{old!r} must appear exactly once to plant one change"
    target = tmp_path / "room_b" / "rebuilt_gates.py"
    target.parent.mkdir()
    target.write_text(source.replace(old, new), encoding="utf-8")
    return target


def test_a_rebuild_from_the_spec_agrees_with_the_original_everywhere() -> None:
    report = run_cleanroom_check(REBUILT)

    assert report.passed, report.summary()
    assert report.cases == 1500
    assert report.summary().endswith("CLEAN ROOM HOLDS")


def test_the_spec_itself_passes_the_wall() -> None:
    sources = sorted(GATES.parent.glob("*.py"))

    assert wall_check(ROOT / "docs" / "cleanroom", sources) == ()


@pytest.mark.parametrize(
    ("kind", "old", "new"),
    [
        ("constant", "max_pbo=0.05", "max_pbo=0.06"),
        ("branch", "if stop_breach is not None", "if stop_breach is None"),
        ("boundary", '">=": operator.ge', '">=": operator.gt'),
    ],
)
def test_the_oracle_rejects_each_planted_wrong_rebuild(
    tmp_path: Path, kind: str, old: str, new: str
) -> None:
    broken = _variant(tmp_path, old, new)

    _, disagreements = differential_check(load_function(broken))

    assert disagreements, f"a rebuild with a wrong {kind} was approved"


def test_a_rebuild_that_raises_is_a_disagreement(tmp_path: Path) -> None:
    broken = _variant(tmp_path, '"PBO (gate 3)", pbo, max_pbo', '"PBO (gate 3)", pbo.nope, max_pbo')

    _, disagreements = differential_check(load_function(broken))

    assert disagreements
    assert "raised AttributeError" in disagreements[0].rebuilt


def test_boundary_cases_sit_on_each_threshold_and_a_step_either_side() -> None:
    cases = boundary_cases()
    defaults = [c for c in cases if "max_pbo" not in c]

    assert {c["pbo"] for c in defaults} >= {0.05, 0.05 - 1e-6, 0.05 + 1e-6}
    assert {c["observations"] for c in defaults} >= {999, 1000, 1001}
    assert {c["stop_breach"] for c in defaults} >= {None, 0.10}


def test_the_wall_catches_copied_code_and_an_import_of_the_original(tmp_path: Path) -> None:
    room = tmp_path / "room_b"
    room.mkdir()
    original_lines = GATES.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(original_lines) if "def _stop_check" in line)
    (room / "copied.py").write_text("\n".join(original_lines[start : start + 12]), encoding="utf-8")
    (room / "importer.py").write_text(
        "from trialgate.gates import evaluate_gates\n", encoding="utf-8"
    )
    (room / "independent.py").write_text(
        "def verdict(a, b):\n    return a >= b\n", encoding="utf-8"
    )

    leaks = wall_check(room, [GATES])

    by_file = {(leak.file, leak.why) for leak in leaks}
    assert ("copied.py", "3 lines identical to the original") in by_file
    assert ("importer.py", "imports the original package") in by_file
    assert not any(leak.file == "independent.py" for leak in leaks)


def test_cli_exit_status_follows_the_verdict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["cleanroom-check", str(REBUILT)]) == 0
    assert "CLEAN ROOM HOLDS" in capsys.readouterr().out

    broken = _variant(tmp_path, "max_pbo=0.05", "max_pbo=0.06")
    assert main(["cleanroom-check", str(broken)]) == 1
    assert "CLEAN ROOM BROKEN" in capsys.readouterr().err

    assert main(["cleanroom-check", str(tmp_path / "missing.py")]) == 1
    assert "no rebuilt module" in capsys.readouterr().err

    assert main(["cleanroom-check", str(REBUILT), "--function", "nope"]) == 1
    assert "defines no function named 'nope'" in capsys.readouterr().err
