"""Automated tests for dms.workspace_check.

Run them with:  pytest
pytest finds every file named test_*.py and runs every function named test_*.
`assert` means "this must be true, otherwise the test fails".
"""

from pathlib import Path

from dms import workspace_check as wc


def test_python_version_new_enough_passes():
    assert wc.check_python_version((3, 11, 2)).status == wc.PASS
    assert wc.check_python_version((3, 13, 0)).status == wc.PASS


def test_python_version_too_old_fails():
    result = wc.check_python_version((3, 9, 18))
    assert result.status == wc.FAIL
    assert "3.11" in result.detail


def test_virtual_environment_detected():
    result = wc.check_virtual_environment("/home/pi/dms/.venv", "/usr")
    assert result.status == wc.PASS


def test_no_virtual_environment_fails():
    result = wc.check_virtual_environment("/usr", "/usr")
    assert result.status == wc.FAIL
    assert "activate" in result.detail


def make_project(root: Path) -> None:
    """Build a complete fake project inside a temporary folder."""
    for folder in wc.REQUIRED_FOLDERS:
        (root / folder).mkdir(parents=True)
    for file in wc.REQUIRED_FILES:
        (root / file).write_text("")


def test_complete_layout_passes(tmp_path):
    # tmp_path is a fresh, empty temporary folder that pytest creates for each test.
    make_project(tmp_path)
    assert wc.check_project_layout(tmp_path).status == wc.PASS


def test_missing_folder_is_named(tmp_path):
    make_project(tmp_path)
    (tmp_path / "logs").rmdir()
    result = wc.check_project_layout(tmp_path)
    assert result.status == wc.FAIL
    assert "logs" in result.detail


def test_github_success_message_passes_even_with_exit_code_1():
    output = (
        "Hi octocat! You've successfully authenticated, but GitHub does not provide shell access."
    )
    assert wc.interpret_github_ssh(1, output).status == wc.PASS


def test_github_permission_denied_fails():
    output = "git@github.com: Permission denied (publickey)."
    result = wc.interpret_github_ssh(255, output)
    assert result.status == wc.FAIL
    assert "Step 8" in result.detail


def test_github_unknown_host_key_fails_with_hint():
    result = wc.interpret_github_ssh(255, "Host key verification failed.")
    assert result.status == wc.FAIL
    assert "ssh -T git@github.com" in result.detail


def test_missing_program_reports_127():
    exit_code, output = wc.run_command(["this-program-does-not-exist-123"])
    assert exit_code == 127
    assert "not installed" in output


def test_missing_optional_module_is_only_a_warning():
    result = wc.check_optional_module("no_such_module_xyz", "a later stage")
    assert result.status == wc.WARN


def test_present_module_passes():
    assert wc.check_optional_module("json", "testing").status == wc.PASS
