import os
import shutil
import subprocess
from pathlib import Path

import pytest


INSTALLER = Path(__file__).resolve().parents[2] / "install.sh"


def write_executable(path: Path, script: str) -> None:
    path.write_text("#!/bin/bash\nset -euo pipefail\n" + script, encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.parametrize(
    "scenario, reply, expected_calls, succeeds",
    [
        ("partial", "y", ["venv", "apt", "venv", "pip", "pip"], True),
        ("partial", "n", ["venv"], False),
        ("ready", "n", ["pip", "pip"], True),
        ("permission", "y", ["venv"], False),
        ("apt-failure", "y", ["venv", "apt"], False),
    ],
)
def test_install_venv_recovery(
    tmp_path: Path, scenario: str, reply: str, expected_calls: list[str], succeeds: bool
) -> None:
    shutil.copy2(INSTALLER, tmp_path)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "ab").touch()
    (tmp_path / "requirements.txt").touch()
    venv_bin = tmp_path / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    fakebin = tmp_path / "fakebin"
    fakebin.mkdir()
    log = tmp_path / "calls"
    write_executable(fakebin / "pip", 'echo pip >> "$INSTALL_LOG"\n')
    if scenario == "ready":
        shutil.copy2(fakebin / "pip", venv_bin)

    write_executable(fakebin / "python3", """\
if [[ "$1" == --version ]]; then
    echo 'Python 3.12.3'
    exit 0
fi
echo venv >> "$INSTALL_LOG"
if [[ "$INSTALL_SCENARIO" == permission ]]; then
    echo 'Permission denied' >&2
    exit 1
fi
if [[ ! -f "$INSTALL_LOG.apt" ]]; then
    echo 'The virtual environment was not created successfully because ensurepip is not available.' >&2
    exit 1
fi
cp "$INSTALL_FAKEBIN/pip" "$3/bin/pip"
""")
    write_executable(fakebin / "apt-get", """\
echo apt >> "$INSTALL_LOG"
[[ "$*" == 'install -y python3.12-venv' ]]
[[ "$INSTALL_SCENARIO" != apt-failure ]]
touch "$INSTALL_LOG.apt"
""")
    write_executable(fakebin / "sudo", '[[ "$1" == apt-get ]]\nexec "$@"\n')

    result = subprocess.run(
        [str(tmp_path / "install.sh")],
        input=f"{reply}\nn\nn\n",
        text=True,
        capture_output=True,
        env={
            **os.environ,
            "HOME": str(tmp_path),
            "PATH": f"{fakebin}:{os.environ['PATH']}",
            "INSTALL_FAKEBIN": str(fakebin),
            "INSTALL_LOG": str(log),
            "INSTALL_SCENARIO": scenario,
        },
    )

    assert (result.returncode == 0) == succeeds, result.stdout + result.stderr
    assert log.read_text(encoding="utf-8").splitlines() == expected_calls
