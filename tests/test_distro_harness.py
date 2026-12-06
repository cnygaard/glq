"""The distro matrix's own prerequisites, checked without Docker or a GPU.

`tests/test_installer_distros.py` installs as a non-root `tester`, switching with `su`. Its
prerequisite check asked only whether `su` was on PATH. On Azure Linux 4.0 (beta) it is, and
so is `/etc/pam.d/su`, but the `pam` package that provides the modules that file names
(pam_rootok.so, pam_wheel.so, pam_succeed_if.so, pam_xauth.so) is not in the base image. In the
0.8.40 matrix every `su tester` there printed `su: Module is unknown`, so the source leg showed
`D_EXIT=1` and read as an install failure, when nothing about glq had run.

`SU_WORKS` is the fragment the matrix now runs after creating `tester`: it switches once, installs
pam where dnf/tdnf can, and reports a harness failure if `su` still cannot switch. Here it runs
against stand-in `su` and `dnf` on PATH.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))

from distro_harness import SU_WORKS  # noqa: E402

FAKE_SU = """#!/bin/bash
echo "su $*" >> "$STATE/calls.log"
[ -e "$STATE/pam" ] && exit 0
echo "su: Module is unknown" >&2
exit 1
"""

FAKE_DNF = """#!/bin/bash
echo "dnf $*" >> "$STATE/calls.log"
if [ "$*" = "install -y pam" ] && [ "${FAKE_REPO_HAS_PAM:-0}" = 1 ]; then
    touch "$STATE/pam"; exit 0
fi
echo "No match for argument: pam" >&2
exit 1
"""


def _run(tmp_path, *, pam_installed, repo_has_pam):
    state, fakebin, logs = tmp_path / "state", tmp_path / "bin", tmp_path / "logs"
    for d in (state, fakebin, logs):
        d.mkdir()
    for name, body in (("su", FAKE_SU), ("dnf", FAKE_DNF)):
        (fakebin / name).write_text(body)
        (fakebin / name).chmod(0o755)
    if pam_installed:
        (state / "pam").touch()
    env = {"PATH": f"{fakebin}{os.pathsep}/usr/bin{os.pathsep}/bin",
           "STATE": str(state), "HLOG": str(logs),
           "FAKE_REPO_HAS_PAM": "1" if repo_has_pam else "0"}
    proc = subprocess.run(["bash", "-c", "set -u\n" + SU_WORKS + "\necho FRAGMENT_DONE"],
                          capture_output=True, text=True, env=env, timeout=30)
    calls_log = state / "calls.log"
    calls = calls_log.read_text().splitlines() if calls_log.exists() else []
    return proc, calls


def test_a_working_su_installs_nothing(tmp_path):
    proc, calls = _run(tmp_path, pam_installed=True, repo_has_pam=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "FRAGMENT_DONE" in proc.stdout
    assert "HARNESS_PREREQ_MISSING" not in proc.stdout
    assert calls == ["su tester -c true"], calls


def test_su_without_pam_modules_gets_pam_installed(tmp_path):
    proc, calls = _run(tmp_path, pam_installed=False, repo_has_pam=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "FRAGMENT_DONE" in proc.stdout
    assert "HARNESS_PREREQ_MISSING" not in proc.stdout
    assert calls == ["su tester -c true", "dnf install -y pam", "su tester -c true"], calls


def test_su_that_still_cannot_switch_is_a_harness_failure(tmp_path):
    proc, calls = _run(tmp_path, pam_installed=False, repo_has_pam=False)
    assert proc.returncode == 90, proc.stdout + proc.stderr
    assert "FRAGMENT_DONE" not in proc.stdout
    assert "HARNESS_PREREQ_MISSING=su" in proc.stdout
    # su's own words, so the report names the cause rather than just the tool.
    assert "Module is unknown" in proc.stdout
    assert calls == ["su tester -c true", "dnf install -y pam", "su tester -c true"], calls


def test_the_matrix_runs_the_probe_after_creating_tester_and_before_any_su():
    """The fragment only helps if the matrix script splices it in, after `useradd` (it needs
    `tester`) and before the first real `su tester` (the install)."""
    src = (Path(__file__).parent / "test_installer_distros.py").read_text()
    test = src[src.index("def test_full_install_and_coherent_generation"):]
    assert re.search(r"script\s*=\s*script\.replace\(\s*\"__SU_WORKS__\",\s*SU_WORKS\)", test)
    start = test.index('script = r"""') + len('script = r"""')
    script = test[start:test.index('"""', start)]
    useradd = script.index("useradd -m -s /bin/bash tester")
    probe = script.index("__SU_WORKS__")
    first_su = script.index("su tester -c '")
    assert useradd < probe < first_su
