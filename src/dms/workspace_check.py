"""Workspace check for the DMS project (Stage 0).

Run it on the Pi, inside the project folder, with the virtual environment active:

    python -m dms.workspace_check

It checks that the developer workspace is set up correctly and prints one line per check:
    PASS  - all good
    WARN  - not needed yet, but a later stage will need it
    FAIL  - must be fixed before moving on

The program exits with code 0 when nothing FAILED, and 1 otherwise, so other tools
(and later, automated scripts) can tell success from failure.
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"

MINIMUM_PYTHON = (3, 11)

# Folders that must exist at the top of the project.
REQUIRED_FOLDERS = ("src/dms", "tests", "models", "recordings", "logs")

# Files that must exist at the top of the project.
REQUIRED_FILES = ("pyproject.toml", ".gitignore", "README.md")


@dataclass
class CheckResult:
    """The outcome of one check: its name, PASS/WARN/FAIL, and a human-readable detail."""

    name: str
    status: str
    detail: str


# ---------------------------------------------------------------------------
# Individual checks. Each one returns a CheckResult and never crashes the program.
# Most take their inputs as parameters so the tests can feed in fake values.
# ---------------------------------------------------------------------------


def check_python_version(
    version: tuple[int, ...], minimum: tuple[int, int] = MINIMUM_PYTHON
) -> CheckResult:
    """Is this Python new enough?"""
    shown = ".".join(str(part) for part in version[:3])
    if tuple(version[:2]) >= minimum:
        return CheckResult("Python version", PASS, f"Python {shown}")
    needed = ".".join(str(part) for part in minimum)
    return CheckResult("Python version", FAIL, f"Python {shown} found, {needed}+ needed")


def check_virtual_environment(prefix: str, base_prefix: str) -> CheckResult:
    """Are we running inside a virtual environment?

    Inside a venv, sys.prefix points at the venv folder while sys.base_prefix still points
    at the system Python. If both are the same, no venv is active.
    """
    if prefix != base_prefix:
        return CheckResult("Virtual environment", PASS, f"active: {prefix}")
    return CheckResult("Virtual environment", FAIL, "not active - run: source .venv/bin/activate")


def check_project_layout(root: Path) -> CheckResult:
    """Do all the expected folders and files exist?"""
    missing = [name for name in REQUIRED_FOLDERS if not (root / name).is_dir()]
    missing += [name for name in REQUIRED_FILES if not (root / name).is_file()]
    if not missing:
        return CheckResult("Project layout", PASS, f"all present in {root}")
    return CheckResult("Project layout", FAIL, "missing: " + ", ".join(missing))


def run_command(command: list[str], timeout: float = 15.0) -> tuple[int, str]:
    """Run a terminal command and return (exit code, everything it printed).

    Returns exit code 127 if the program is not installed and 124 if it took too long,
    the same codes the Linux shell uses for those situations.
    """
    try:
        finished = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return 127, f"{command[0]}: not installed"
    except subprocess.TimeoutExpired:
        return 124, f"{command[0]}: timed out after {timeout:.0f} s"
    return finished.returncode, (finished.stdout + finished.stderr).strip()


def check_git_installed() -> CheckResult:
    """Is git installed?"""
    if shutil.which("git") is None:
        return CheckResult("git installed", FAIL, "run: sudo apt install -y git")
    _, output = run_command(["git", "--version"])
    return CheckResult("git installed", PASS, output)


def check_git_identity() -> CheckResult:
    """Has git been told the developer's name and email (used to sign every commit)?"""
    _, name = run_command(["git", "config", "--global", "user.name"])
    _, email = run_command(["git", "config", "--global", "user.email"])
    if name and email and "not installed" not in name:
        return CheckResult("git identity", PASS, f"{name} <{email}>")
    return CheckResult(
        "git identity", FAIL, 'run: git config --global user.name "Your Name" (and user.email)'
    )


def interpret_github_ssh(exit_code: int, output: str) -> CheckResult:
    """Turn the output of `ssh -T git@github.com` into a CheckResult.

    GitHub never gives a shell, so a *successful* login still exits with code 1. The only
    reliable success signal is the text "successfully authenticated".
    """
    if "successfully authenticated" in output:
        return CheckResult("GitHub SSH login", PASS, output.splitlines()[0])
    if "Permission denied" in output:
        return CheckResult("GitHub SSH login", FAIL, "key not added to GitHub (Step 8)")
    if "Host key verification failed" in output:
        return CheckResult(
            "GitHub SSH login", FAIL, "run once by hand first: ssh -T git@github.com"
        )
    first_line = output.splitlines()[0] if output else "no output"
    return CheckResult("GitHub SSH login", FAIL, f"exit code {exit_code}: {first_line}")


def check_github_ssh() -> CheckResult:
    """Can this machine log in to GitHub with its SSH key, without asking for anything?"""
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "git@github.com"]
    exit_code, output = run_command(command, timeout=20)
    return interpret_github_ssh(exit_code, output)


def check_optional_module(module_name: str, needed_for: str) -> CheckResult:
    """Is an optional library importable? Missing ones are WARN, not FAIL."""
    if importlib.util.find_spec(module_name) is not None:
        return CheckResult(f"module {module_name}", PASS, "importable")
    return CheckResult(f"module {module_name}", WARN, f"not found - needed for {needed_for}")


# ---------------------------------------------------------------------------
# Putting it together
# ---------------------------------------------------------------------------


def run_all_checks(root: Path, include_network: bool = True) -> list[CheckResult]:
    """Run every check in order and collect the results."""
    results = [
        check_python_version(tuple(sys.version_info)),
        check_virtual_environment(sys.prefix, sys.base_prefix),
        check_project_layout(root),
        check_git_installed(),
        check_git_identity(),
    ]
    if include_network:
        results.append(check_github_ssh())
    results.append(check_optional_module("picamera2", "Stage 1 (camera)"))
    results.append(check_optional_module("hailo_platform", "Stage 2 (Hailo AI)"))
    return results


def print_report(results: list[CheckResult]) -> None:
    """Print one aligned line per result, then a summary line."""
    width = max(len(result.name) for result in results)
    for result in results:
        print(f"[{result.status}] {result.name:<{width}}  {result.detail}")
    failed = sum(result.status == FAIL for result in results)
    warned = sum(result.status == WARN for result in results)
    print(f"\n{len(results)} checks: {failed} failed, {warned} warnings")


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns the process exit code."""
    parser = argparse.ArgumentParser(description="Check the DMS developer workspace.")
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="project folder (default: current folder)"
    )
    parser.add_argument(
        "--offline", action="store_true", help="skip the GitHub check (no internet needed)"
    )
    args = parser.parse_args(argv)

    results = run_all_checks(args.root.resolve(), include_network=not args.offline)
    print_report(results)
    return 1 if any(result.status == FAIL for result in results) else 0


if __name__ == "__main__":
    sys.exit(main())




