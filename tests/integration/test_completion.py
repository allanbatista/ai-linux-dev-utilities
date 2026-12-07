"""Testes da configuração persistente do autocomplete."""

import shutil
import stat
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
AB = ROOT / "bin" / "ab"
COMPLETION = ROOT / "completions" / "ab.bash-completion"
LINK_PATH = Path(".local/share/bash-completion/completions/ab")


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "home with spaces"
    path.mkdir()
    monkeypatch.setenv("HOME", str(path))
    monkeypatch.delenv("ZDOTDIR", raising=False)
    monkeypatch.setenv("LC_ALL", "C")
    return path


def run_completion(*args: str, launcher: Path = AB) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(launcher), "completion", *args], capture_output=True, text=True, timeout=10,
    )


@pytest.mark.parametrize(("shell", "with_zdotdir"), [("bash", False), ("zsh", False), ("zsh", True)])
def test_install_preserves_existing_config(shell: str, with_zdotdir: bool, home: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    config_dir = home
    if with_zdotdir:
        config_dir = home / "config zsh"
        config_dir.mkdir()
        monkeypatch.setenv("ZDOTDIR", str(config_dir))
    rc = config_dir / f".{shell}rc"
    original = b"export USER_SETTING=preserved"
    rc.write_bytes(original)
    rc.chmod(0o640)

    installed = run_completion("install", shell)
    assert installed.returncode == 0, installed.stderr
    assert str(rc) in installed.stdout
    link = home / LINK_PATH
    assert link.is_symlink() and link.resolve() == COMPLETION
    content = rc.read_bytes()
    assert content.startswith(original + b"\n")
    assert content.count(b"source ") == 1
    assert stat.S_IMODE(rc.stat().st_mode) == 0o640
    if with_zdotdir:
        assert not (home / ".zshrc").exists()

    repeated = run_completion("install", shell)
    assert repeated.returncode == 0, repeated.stderr
    assert "already configured" in repeated.stdout
    assert rc.read_bytes() == content


def test_install_reuses_manual_source_line(home: Path) -> None:
    link = home / LINK_PATH
    link.parent.mkdir(parents=True)
    link.symlink_to(COMPLETION)
    rc = home / ".bashrc"
    existing = f'source "$HOME/{LINK_PATH}"\n'
    rc.write_text(existing, encoding="utf-8")

    result = run_completion("install", "bash")

    assert result.returncode == 0, result.stderr
    assert "already configured" in result.stdout
    assert link.readlink() == COMPLETION
    assert rc.read_text(encoding="utf-8") == existing


def test_parallel_install_creates_one_entry_for_each_shell(home: Path) -> None:
    with ThreadPoolExecutor(max_workers=6) as executor:
        installs = [executor.submit(run_completion, "install", shell) for shell in ("bash", "zsh") * 3]
        results = [install.result() for install in installs]

    assert all(result.returncode == 0 for result in results), [result.stderr for result in results]
    assert (home / LINK_PATH).resolve() == COMPLETION
    for shell in ("bash", "zsh"):
        assert (home / f".{shell}rc").read_text().count("# ab shell completion") == 1


def test_installed_bash_config_registers_ab_completion(home: Path) -> None:
    result = run_completion("install", "bash")
    assert result.returncode == 0, result.stderr

    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-c", 'source "$HOME/.bashrc" && complete -p ab'],
        cwd=home, capture_output=True, text=True, timeout=10,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == "complete -F _ab_completions ab\n"


@pytest.mark.parametrize("args", [("install",), ("install", ""), ("install", "fish"), ("install", "bash", "extra")])
def test_install_rejects_invalid_usage(args: tuple[str, ...], home: Path) -> None:
    result = run_completion(*args)

    assert result.returncode == 2
    assert "Usage: ab completion install <bash|zsh>" in result.stderr
    assert not list(home.iterdir())


def test_completion_help_does_not_change_home(home: Path) -> None:
    result = run_completion("--help")

    assert result.returncode == 0
    assert "Usage: ab completion install <bash|zsh>" in result.stdout
    assert not list(home.iterdir())


def test_install_reports_empty_home(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", "")
    result = run_completion("install", "bash")

    assert result.returncode == 1
    assert "HOME is required" in result.stderr
    assert not list(home.iterdir())


def test_install_preserves_conflicting_completion_file(home: Path) -> None:
    link = home / LINK_PATH
    link.parent.mkdir(parents=True)
    link.write_text("arquivo preexistente", encoding="utf-8")

    result = run_completion("install", "zsh")

    assert result.returncode == 1
    assert "File exists" in result.stderr and str(link) in result.stderr
    assert link.read_text(encoding="utf-8") == "arquivo preexistente"
    assert not (home / ".zshrc").exists()


def test_install_rejects_directory_as_config(home: Path) -> None:
    config = home / ".bashrc"
    config.mkdir()

    result = run_completion("install", "bash")

    assert result.returncode == 1
    assert "expected a readable and writable configuration file" in result.stderr
    assert str(config) in result.stderr
    assert not (home / LINK_PATH).exists()


def test_install_reports_missing_completion_script(tmp_path: Path, home: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    shutil.copy2(AB, bin_dir)
    shutil.copy2(AB.with_name("ab-completion"), bin_dir)

    result = run_completion("install", "zsh", launcher=bin_dir / "ab")

    assert result.returncode == 1
    assert "cannot read completion script" in result.stderr
    assert str(tmp_path / "completions" / COMPLETION.name) in result.stderr
    assert not list(home.iterdir())
