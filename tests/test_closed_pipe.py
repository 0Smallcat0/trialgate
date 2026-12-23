"""``trialgate ... | head`` must not end in an error message."""

import subprocess
import sys
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parent / "fixtures" / "freqtrade"


@pytest.mark.parametrize("flags", [["-u"], []])
def test_a_reader_that_closes_the_pipe_gets_no_traceback(tmp_path: Path, flags: list[str]) -> None:
    command = [
        sys.executable,
        *flags,
        "-m",
        "trialgate",
        "import-freqtrade",
        str(FIXTURE),
        "--registry",
        str(tmp_path / "r.jsonl"),
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        assert process.stdout is not None and process.stderr is not None
        process.stdout.close()
        errors = process.stderr.read()
    assert errors == b""
    assert process.returncode == 1
