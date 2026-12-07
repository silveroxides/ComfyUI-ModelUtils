import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFTEST_PATH = REPO_ROOT / "tests" / "conftest.py"


def _load_conftest():
    spec = importlib.util.spec_from_file_location("modelutils_tests_conftest", CONFTEST_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_conftest_hook_only_suppresses_call_passes_and_non_xfail_skips():
    conftest = _load_conftest()

    for phase in ("setup", "teardown"):
        assert (
            conftest.pytest_report_teststatus(
                SimpleNamespace(when=phase, passed=True, failed=False, skipped=False),
                None,
            )
            is None
        )
        assert (
            conftest.pytest_report_teststatus(
                SimpleNamespace(when=phase, passed=False, failed=True, skipped=False),
                None,
            )
            is None
        )

    assert (
        conftest.pytest_report_teststatus(
            SimpleNamespace(when="call", passed=True, failed=False, skipped=False),
            None,
        )
        == ("passed", "", "")
    )
    assert (
        conftest.pytest_report_teststatus(
            SimpleNamespace(
                when="call", passed=True, failed=False, skipped=False, wasxfail="x"
            ),
            None,
        )
        is None
    )


def test_conftest_reports_accurate_counts_and_quiet_tickers(tmp_path):
    shutil.copy2(CONFTEST_PATH, tmp_path / "conftest.py")
    empty_ini = tmp_path / "pytest.ini"
    empty_ini.write_text("[pytest]\n", encoding="utf-8")
    sample = tmp_path / "test_sample.py"
    sample.write_text(
        "\n".join(
            [
                "import pytest",
                "",
                "@pytest.fixture",
                "def broken_setup():",
                "    raise RuntimeError('setup boom')",
                "",
                "def test_ok():",
                "    assert True",
                "",
                "def test_fail():",
                "    assert False",
                "",
                "def test_err(broken_setup):",
                "    pass",
                "",
                "@pytest.mark.skip(reason='skip check')",
                "def test_skip():",
                "    pass",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    basetemp = tmp_path / "basetemp"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--no-header",
            "-c",
            str(empty_ini),
            "--rootdir",
            str(tmp_path),
            "--confcutdir",
            str(tmp_path),
            "--import-mode=importlib",
            "--basetemp",
            str(basetemp),
            str(sample),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1, result.stdout + "\n" + result.stderr
    first_line = result.stdout.splitlines()[0]
    assert first_line.split()[0] == "FE", result.stdout + "\n" + result.stderr
    assert "1 failed, 1 passed, 1 skipped, 1 error" in result.stdout, (
        result.stdout + "\n" + result.stderr
    )
