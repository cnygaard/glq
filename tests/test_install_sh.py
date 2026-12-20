"""Safety properties of install.sh.

This script is published to be run as `curl … | bash`, which is the least forgiving way to
ship code: whatever bytes arrive get executed, by a user who has not read them. The tests
here pin the properties that make that survivable. They are cheap and they guard against a
future edit quietly removing one.

Behaviour is checked by running the script (with `--dry-run`, which touches nothing) rather
than by grepping for strings wherever possible — a grep passes just as happily on a
commented-out line.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
INSTALL_SH = os.path.join(ROOT, "install.sh")


def _read(path) -> str:
    """The file's text, with the handle closed: a bare `open(...).read()` leaves that to the
    garbage collector, and the ResourceWarning fails the suite under `-W error`."""
    return Path(path).read_text()


def _run(args, env=None, timeout=60):
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run(["bash", INSTALL_SH, *args], capture_output=True, text=True,
                          timeout=timeout, env=e)


def _run_clean(args, tmp_path, env=None):
    """`_run` with no pip settings from the machine running the tests: no `PIP_*`
    variables, no `GLQ_USE_UV`, an empty HOME, and every pip config file off. A mirror set
    up for pip on a developer's machine would otherwise decide which front end the
    installer picks.

    XDG_CONFIG_HOME is pinned to the empty HOME's `.config`: pip reads the user's
    pip.conf from `$XDG_CONFIG_HOME/pip`, so a runner that sets it (GitHub's does) would
    otherwise hide a pip.conf a test writes under HOME."""
    e = {k: v for k, v in os.environ.items()
         if not k.startswith("PIP_") and k != "GLQ_USE_UV"}
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    e.update({"HOME": str(home), "GLQ_HOME": str(tmp_path / "h"), "SHELL": "/bin/bash",
              "XDG_CONFIG_HOME": str(home / ".config"),
              "XDG_CONFIG_DIRS": str(tmp_path / "xdg"), "PIP_CONFIG_FILE": os.devnull})
    e.update(env or {})
    return subprocess.run(["bash", INSTALL_SH, *args], capture_output=True, text=True,
                          timeout=60, env=e)


def _package_installs(stdout) -> list[str]:
    """The printed commands that install packages into the venv, by either front end
    (`pip install …` or `uv pip install …`). Leaves out the two that only prepare the front
    end: pip upgrading itself, and pip installing uv."""
    out = []
    for line in stdout.splitlines():
        if "[dry-run]" not in line or "pip install" not in line:
            continue
        last = line.rstrip().split()[-1]
        if last == "pip" or last.startswith("uv=="):
            continue
        out.append(line)
    return out


def test_it_exists_and_is_executable():
    assert os.path.isfile(INSTALL_SH)
    assert os.access(INSTALL_SH, os.X_OK), "must be chmod +x for a git-cloned run"


def test_syntax_is_valid():
    """`bash -n` catches the class of typo that would otherwise only surface on a user's
    machine, halfway through an install."""
    proc = subprocess.run(["bash", "-n", INSTALL_SH], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_body_is_wrapped_in_main_invoked_on_the_last_line():
    """The property that makes `curl | bash` safe against a dropped connection: a truncated
    download defines functions and does nothing, instead of running half an install."""
    lines = [ln.strip() for ln in _read(INSTALL_SH).splitlines() if ln.strip()]
    assert lines[-1] == 'main "$@"'


def test_strict_mode_is_on():
    src = _read(INSTALL_SH)
    assert "set -euo pipefail" in src


def test_every_curl_invocation_pins_https_and_tls():
    """Any fetch the installer makes must refuse a cleartext downgrade.

    `curl -fsSL` follows a redirect to http:// silently; `--proto '=https'` makes that fail
    instead. Scans the whole shipped installer, because install.sh itself fetches nothing —
    pip does the downloading — and the only real fetches are the nvm and rustup bootstraps
    in glq/installer/__main__.py. An earlier version asserted these flags lived in install.sh,
    where they sat in an unused variable; shellcheck SC2034 caught that the test was pinning
    dead code.

    "Invocation" means `curl` followed by a flag. A bare `curl` is a package name in a
    pkg_hint line or `command -v curl`, neither of which fetches anything.
    """
    invoke = re.compile(r"\bcurl\s+-")
    loopback = re.compile(r"127\.0\.0\.1|localhost")
    checked = 0
    for path in (INSTALL_SH, os.path.join(ROOT, "glq", "installer", "__main__.py")):
        for line in _read(path).splitlines():
            if line.strip().startswith("#") or not invoke.search(line):
                continue
            # Loopback is exempt, and deliberately: the printed "is it up?" check hits the
            # user's own vLLM on http://127.0.0.1, where plaintext is correct and https
            # would simply fail. The downgrade risk this guards only exists off-host.
            if loopback.search(line):
                continue
            checked += 1
            assert "--proto '=https'" in line and "--tlsv1.2" in line, (
                f"unpinned curl in {os.path.basename(path)}: {line.strip()}")
    assert checked, "expected at least one curl invocation (the nvm bootstrap)"


def test_umask_is_restrictive():
    assert "umask 077" in _read(INSTALL_SH)


def test_help_exits_zero_and_documents_the_flags():
    proc = _run(["--help"])
    assert proc.returncode == 0
    for flag in ("--components", "--model", "--chat", "--dry-run", "--allow-root"):
        assert flag in proc.stdout


def test_dry_run_creates_nothing(tmp_path):
    """The flag has to be trustworthy — it is what a cautious user reaches for before
    letting the real thing touch their machine."""
    home = tmp_path / "glqhome"
    proc = _run(["--dry-run", "--yes"], env={"GLQ_HOME": str(home)})
    assert proc.returncode == 0, proc.stderr
    assert not home.exists(), "dry-run must not create the install directory"


def test_dry_run_prints_the_commands_it_would_have_run(tmp_path):
    proc = _run(["--dry-run", "--yes"], env={"GLQ_HOME": str(tmp_path / "h")})
    assert "[dry-run]" in proc.stdout
    assert "venv" in proc.stdout and "pip" in proc.stdout


def test_each_printed_command_is_on_one_line(tmp_path):
    """`--dry-run` exists so a cautious user can read what will happen. That only works if
    a command reads as a command.

    install.sh runs under the strict-mode idiom `IFS=$'\\n\\t'`, which makes `"$*"` join
    with newlines — so `run()` printed one argument per line:

          [dry-run] /home/u/.glq/venv/bin/pip
        install
        --upgrade
        glq

    Unreadable, and it silently defeats any test that greps for a command as a phrase.
    """
    proc = _run(["--dry-run", "--yes"], env={"GLQ_HOME": str(tmp_path / "h")})
    assert "pip install" in proc.stdout, (
        "arguments are being split across lines; commands are unreadable:\n"
        + proc.stdout)


@pytest.mark.skipif(shutil.which("unshare") is None, reason="unshare(1) not available")
def test_it_refuses_to_run_as_root(tmp_path):
    """Genuinely runs as uid 0 via a user namespace rather than faking $EUID (which bash
    makes readonly). The guard must fire and must name the escape hatch, or a user who
    needs root has no way forward."""
    probe = subprocess.run(["unshare", "-r", "id", "-u"], capture_output=True, text=True)
    if probe.returncode != 0 or probe.stdout.strip() != "0":
        pytest.skip("user namespaces unavailable in this environment")

    proc = subprocess.run(
        ["unshare", "-r", "bash", INSTALL_SH, "--yes"],
        capture_output=True, text=True, timeout=60,
        env={**os.environ, "GLQ_HOME": str(tmp_path / "h")})
    assert proc.returncode != 0, "running as root must fail"
    assert "root" in proc.stderr.lower()
    assert "--allow-root" in proc.stderr
    assert not (tmp_path / "h").exists(), "must refuse before creating anything"


@pytest.mark.skipif(shutil.which("unshare") is None, reason="unshare(1) not available")
def test_preflight_works_as_root(tmp_path):
    """Diagnosis must not be gated on the root check.

    Pre-flight is read-only, and the people most likely to run it as root are exactly the
    ones who need it: anyone inside a container (Docker defaults to uid 0). Refusing to even
    *report* what is missing, because of a guard that exists to protect the install, is
    unhelpful — and it makes the whole cross-distro matrix untestable, since every container
    runs as root."""
    probe = subprocess.run(["unshare", "-r", "id", "-u"], capture_output=True, text=True)
    if probe.returncode != 0 or probe.stdout.strip() != "0":
        pytest.skip("user namespaces unavailable in this environment")

    proc = subprocess.run(
        ["unshare", "-r", "bash", INSTALL_SH, "--preflight"],
        capture_output=True, text=True, timeout=60,
        env={**os.environ, "GLQ_HOME": str(tmp_path / "h")})
    out = proc.stdout + proc.stderr
    assert proc.returncode == 0, f"pre-flight should run as root, got {proc.returncode}: {out}"
    assert "Pre-flight checks" in out
    assert not (tmp_path / "h").exists(), "still read-only"


@pytest.mark.skipif(shutil.which("unshare") is None, reason="unshare(1) not available")
def test_allow_root_is_an_effective_escape_hatch(tmp_path):
    """The flag has to actually work — a guard with a broken override is just a wall."""
    probe = subprocess.run(["unshare", "-r", "id", "-u"], capture_output=True, text=True)
    if probe.returncode != 0 or probe.stdout.strip() != "0":
        pytest.skip("user namespaces unavailable in this environment")

    proc = subprocess.run(
        ["unshare", "-r", "bash", INSTALL_SH, "--yes", "--allow-root", "--dry-run"],
        capture_output=True, text=True, timeout=60,
        env={**os.environ, "GLQ_HOME": str(tmp_path / "h")})
    assert proc.returncode == 0, proc.stderr
    assert "refusing to run as root" not in proc.stderr


def test_no_sudo_is_ever_invoked(tmp_path):
    """The script prints the package command for your distro and stops; it never escalates
    privileges on your behalf.

    Checked by execution rather than by grep: pre-flight legitimately *prints* strings like
    `sudo pacman -S ...` as advice for the detected distro, so a textual search reports
    false positives. Here a tripwire `sudo` goes first on PATH — if the script ever really
    runs it, the marker file appears."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    marker = tmp_path / "sudo-was-called"
    sudo = bindir / "sudo"
    sudo.write_text(f'#!/bin/sh\ntouch "{marker}"\nexit 1\n')
    sudo.chmod(0o755)

    env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}",
           "GLQ_HOME": str(tmp_path / "h")}
    for args in (["--preflight"], ["--dry-run", "--yes"]):
        subprocess.run(["bash", INSTALL_SH, *args], capture_output=True, text=True,
                       timeout=60, env=env)
        assert not marker.exists(), f"install.sh invoked sudo with args {args}"


def test_glq_version_flag_requires_a_value(tmp_path):
    proc = _run(["--glq-version"], env={"GLQ_HOME": str(tmp_path / "h")})
    assert proc.returncode != 0
    assert "needs a value" in proc.stderr


# ------------------------------------------- installing something other than a PyPI release

def test_glq_source_installs_the_given_spec_instead_of_pypi(tmp_path):
    """`--glq-source` hands pip an arbitrary spec: a wheel, a path, a VCS ref.

    install.sh is a *bootstrap* — it makes the venv, installs glq from PyPI, and hands over
    to `python -m glq.installer`. So an install can never be newer than the last release,
    and a fork, a release candidate or an unmerged branch cannot be installed by its own
    installer at all.

    That is not hypothetical. The cross-distro matrix mounts this branch and runs its
    install.sh, which dutifully fetched glq 0.8.3 from PyPI — a release predating
    `glq.installer` — and died with `No module named glq.installer`. The same wall blocks
    validating any installer fix in a container: the container would install the released
    glq, not the one under test.
    """
    proc = _run(["--dry-run", "--yes", "--glq-source", "/wheels/glq-9.9.9.whl"],
                env={"GLQ_HOME": str(tmp_path / "h")})
    assert proc.returncode == 0, proc.stderr

    # Match the *command*, not merely the string anywhere in the output — the spec also
    # appears in the passthrough line, and pytest's tmp dir is named after the test, so a
    # loose `"install" in line` check matches the venv path and passes for the wrong
    # reason. (It did, on the first run of this test.)
    glq_installs = _package_installs(proc.stdout)
    assert glq_installs, f"no glq install command printed:\n{proc.stdout}"
    assert all("/wheels/glq-9.9.9.whl" in ln for ln in glq_installs), (
        f"still installing glq from PyPI despite --glq-source: {glq_installs}")


def test_core_installs_the_build_toolchain_glq_compiles_with(tmp_path):
    """GLQ JIT-compiles its CUDA kernels on first use, so the toolchain is a hard runtime
    requirement — not an optional extra.

    Measured in an ubuntu:24.04 container with a GPU attached, each of these was discovered
    only by removing the previous one (2026-08-15):

        ninja                  RuntimeError: Ninja is required to load C++ extensions
        cuda-toolkit[nvcc]     no nvcc at all -> nothing to compile with
        cuda-toolkit[cccl]     fatal error: nv/target: No such file or directory

    Without them `curl … | bash` produces an install that looks healthy — glq imports, the
    plugin registers, torch sees the GPU — and dies on the first forward pass.

    They go in the *same* pip invocation as glq deliberately. torch already constrains
    `cuda-toolkit==<major.minor>`; resolving in one transaction lets pip apply the extras to
    that pin instead of us hardcoding a CUDA version that rots on every torch release.

    GLQ_ASSUME_GPU=1 is the test hook for the GPU branch: the suite must assert this
    behavior from no-GPU machines too, where install.sh now (correctly) skips the CUDA
    toolchain entirely.
    """
    proc = _run(["--dry-run", "--yes"],
                env={"GLQ_HOME": str(tmp_path / "h"), "GLQ_ASSUME_GPU": "1"})
    assert proc.returncode == 0, proc.stderr

    installs = _package_installs(proc.stdout)
    assert installs, f"no glq install command printed:\n{proc.stdout}"
    line = installs[0]

    # ninja is safe to resolve alongside glq: it constrains nothing.
    assert "ninja" in line, f"ninja not installed; the JIT build cannot run: {line}"
    assert "glq" in line

    # The CUDA compiler/headers must still be installed, just not here — see below.
    assert "cuda-toolkit" in proc.stdout, (
        f"no CUDA compiler/headers installed at all; the kernels cannot build:\n{proc.stdout}")


def test_the_cuda_toolchain_is_resolved_apart_from_torch(tmp_path):
    """`cuda-toolkit[nvcc,cccl]` must NOT share a pip transaction with glq/torch.

    Measured in a container, 2026-08-15 — resolving them together does not, as one might
    hope, apply the extras to torch's own `cuda-toolkit==13.0.3` pin. pip instead picks
    cuda-toolkit 13.3.1, finds it incompatible, backtracks, and **silently downgrades torch
    2.13.0 -> 2.10.0**:

        glq-0.8.4  ninja-1.13.0  torch-2.10.0  cuda-toolkit-13.3.1  cuda-toolkit-13.0.3.0

    torch 2.10 then cannot resolve CUDA_HOME from the venv wheels, so the build fails
    earlier than before. A silent major-dependency downgrade is worse than the conflict it
    was meant to avoid; installing the extras separately, at the version already present,
    cannot move torch at all.
    """
    # GLQ_ASSUME_GPU: without the GPU branch the toolchain never installs and this
    # negative assertion would pass while checking nothing.
    proc = _run(["--dry-run", "--yes"],
                env={"GLQ_HOME": str(tmp_path / "h"), "GLQ_ASSUME_GPU": "1"})
    for line in proc.stdout.splitlines():
        if "cuda-toolkit" in line and "glq" in line:
            raise AssertionError(
                f"cuda-toolkit shares a transaction with glq; pip will backtrack torch: {line}")


def test_no_cuda_version_is_hardcoded_in_the_installer():
    """The version comes from whatever torch pinned, read at install time.

    A literal would have to be updated in lockstep with every torch release, across every
    distro the installer supports — the maintenance burden this design exists to avoid.
    """
    src = _read(INSTALL_SH)
    hardcoded = re.findall(r"cuda-toolkit\[[^\]]*\]==[0-9]", src)
    assert not hardcoded, f"hardcoded CUDA version in install.sh: {hardcoded}"


def test_glq_source_requires_a_value(tmp_path):
    proc = _run(["--glq-source"], env={"GLQ_HOME": str(tmp_path / "h")})
    assert proc.returncode != 0
    assert "needs a value" in proc.stderr


def test_glq_source_and_glq_version_are_mutually_exclusive(tmp_path):
    """Both decide which glq gets installed. Letting one silently win installs a version
    the user did not ask for — precisely the confusion this flag exists to remove."""
    proc = _run(["--dry-run", "--yes", "--glq-source", "/w/x.whl", "--glq-version", "0.8.4"],
                env={"GLQ_HOME": str(tmp_path / "h")})
    assert proc.returncode != 0
    assert "--glq-source" in proc.stderr and "--glq-version" in proc.stderr


def test_glq_source_is_documented_in_help():
    assert "--glq-source" in _run(["--help"]).stdout


# ------------------------------------------------- uv does the package installs, pip stays
#
# pip downloads one file at a time; uv downloads in parallel. install.sh puts an exactly
# pinned uv into the venv with pip, then installs with `uv pip install`. pip stays in the venv:
# `vllm download-kernels` runs FlashInfer's installer through it. The uv command's own rules
# are in tests/test_installer_pipcmd.py; these check install.sh applies them.

def _venv_bin(tmp_path, exe):
    return str(tmp_path / "h" / "venv" / "bin" / exe)


def test_uv_is_installed_into_the_venv_with_an_exact_pin(tmp_path):
    """Exact, like the vLLM pin: uv's resolver is part of what decides the environment, so a
    new uv is a change to test, not one to pick up."""
    pin = re.search(r'^UV_SPEC="(uv==\d+\.\d+\.\d+)"$', _read(INSTALL_SH), re.M)
    assert pin, "UV_SPEC is not an exact uv pin"
    proc = _run_clean(["--dry-run", "--yes"], tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert f"[dry-run] {_venv_bin(tmp_path, 'pip')} install {pin.group(1)}" in proc.stdout, (
        proc.stdout)


def test_packages_install_through_uv_pip(tmp_path):
    proc = _run_clean(["--dry-run", "--yes"], tmp_path)
    assert proc.returncode == 0, proc.stderr
    line = _package_installs(proc.stdout)[0]
    cmd = line.split("[dry-run] ", 1)[1].split()
    assert cmd[:6] == [_venv_bin(tmp_path, "uv"), "pip", "install", "--python",
                       _venv_bin(tmp_path, "python"), "--compile-bytecode"], line
    assert "--upgrade" not in cmd, f"--upgrade lets every package in the venv move: {line}"
    named = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--upgrade-package"]
    assert named == ["glq", "ninja"], line
    assert cmd[-2:] == ["glq", "ninja"], line


def test_uv_rebuilds_a_glq_source_every_time(tmp_path):
    """uv reuses its cached build of a local directory until that directory's pyproject.toml
    changes, so a tree edited and installed again would install the old code."""
    proc = _run_clean(["--dry-run", "--yes", "--glq-source", "/src/glq"], tmp_path)
    assert proc.returncode == 0, proc.stderr
    line = _package_installs(proc.stdout)[0]
    assert "--reinstall-package glq" in line and line.rstrip().endswith("/src/glq ninja"), line
    plain = _package_installs(_run_clean(["--dry-run", "--yes"], tmp_path).stdout)[0]
    assert "--reinstall-package" not in plain, plain


@pytest.mark.parametrize("how", [["--no-uv"], "GLQ_USE_UV=0"])
def test_pip_is_kept_when_asked(tmp_path, how):
    args, env = (how, None) if isinstance(how, list) else ([], dict([how.split("=")]))
    proc = _run_clean(["--dry-run", "--yes", *args], tmp_path, env=env)
    assert proc.returncode == 0, proc.stderr
    assert "install uv==" not in proc.stdout, proc.stdout
    assert _package_installs(proc.stdout)[0].split("[dry-run] ", 1)[1] == \
        f"{_venv_bin(tmp_path, 'pip')} install --upgrade glq ninja", proc.stdout
    assert "with pip" in proc.stdout, proc.stdout


def test_a_bad_glq_use_uv_value_is_refused(tmp_path):
    proc = _run_clean(["--dry-run", "--yes"], tmp_path, env={"GLQ_USE_UV": "yes"})
    assert proc.returncode != 0 and "GLQ_USE_UV" in proc.stderr, proc.stderr


def test_a_pip_mirror_variable_keeps_pip_and_says_why(tmp_path):
    """uv reads no PIP_* variable: with one pointing at a company mirror, a uv install would
    go around it."""
    proc = _run_clean(["--dry-run", "--yes"], tmp_path,
                      env={"PIP_INDEX_URL": "https://mirror.example/simple"})
    assert proc.returncode == 0, proc.stderr
    assert "install uv==" not in proc.stdout
    assert _package_installs(proc.stdout)[0].split("[dry-run] ", 1)[1].startswith(
        f"{_venv_bin(tmp_path, 'pip')} install --upgrade"), proc.stdout
    assert "PIP_INDEX_URL" in proc.stdout and "uv does not read" in proc.stdout, proc.stdout


def test_a_pip_conf_mirror_keeps_pip_but_a_cache_dir_does_not(tmp_path):
    conf = tmp_path / "home" / ".config" / "pip" / "pip.conf"
    conf.parent.mkdir(parents=True)
    env = {"PIP_CONFIG_FILE": ""}            # files on, as on a user's machine

    conf.write_text("[global]\ncache-dir = /pipcache\n")
    proc = _run_clean(["--dry-run", "--yes"], tmp_path, env=env)
    assert " pip install --python " in _package_installs(proc.stdout)[0], proc.stdout

    conf.write_text("[global]\nindex-url = https://mirror.example/simple\n")
    proc = _run_clean(["--dry-run", "--yes"], tmp_path, env=env)
    assert "install uv==" not in proc.stdout
    assert str(conf) in proc.stdout and "index-url" in proc.stdout, proc.stdout


def test_the_choice_is_handed_to_stage_two(tmp_path):
    """`glq-setup` does the vLLM, chat and extras installs, so it has to use the same front
    end install.sh chose. The dry-run line shows the whole environment stage two gets."""
    uv = _run_clean(["--dry-run", "--yes"], tmp_path).stdout
    assert re.search(r"would run: GLQ_USE_UV=1 PYTHONSAFEPATH=1 \S+/bin/python -m glq.installer",
                     uv), uv
    pip = _run_clean(["--dry-run", "--yes", "--no-uv"], tmp_path).stdout
    assert re.search(r"would run: GLQ_USE_UV=0 PYTHONSAFEPATH=1 \S+/bin/python -m glq.installer",
                     pip), pip


# ---------------------------- stage two imports the venv's glq, not the current directory's
#
# `python -m` puts the current directory first on sys.path. Run from inside a glq checkout (a
# devcontainer terminal opens in the workspace, and so does a contributor's), install.sh's
# `$GLQ_VENV/bin/python -m glq.installer` imported the CHECKOUT's installer rather than the
# glq it had just installed. Measured 2026-12-19: glq 0.8.45 in the venv, and beside it vLLM
# 0.29.0+cpu, transformers 5.17.0 and torch 2.13.0+cpu, the pins of the older branch the
# checkout was on.

def _glq_tree(root, label):
    """A stand-in glq whose installer prints which copy ran. Like `_self_check` in every
    release, it then starts `python -m glq.installer --verify` in a new interpreter, which
    finds glq the same way."""
    pkg = root / "glq" / "installer"
    pkg.mkdir(parents=True)
    (root / "glq" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "__main__.py").write_text(
        "import subprocess, sys\n"
        f"print({label!r}, ' '.join(sys.argv[1:]) or 'installer', flush=True)\n"
        "if '--verify' not in sys.argv:\n"
        "    subprocess.run([sys.executable, '-m', 'glq.installer', '--verify'], check=True)\n")


def _hand_over_from(tmp_path, cwd):
    """Run install.sh's hand_over() for real, from `cwd`. The venv's python is this
    interpreter, and the venv's glq is a stand-in on PYTHONPATH, which sys.path puts after
    the current directory and before site-packages."""
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    py = venv / "bin" / "python"
    py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    site = tmp_path / "site"
    _glq_tree(site, "venv glq")
    script = f'''
        set -euo pipefail
        IFS=$'\\n\\t'
        GLQ_VENV="{venv}"; DRY_RUN=0; USE_UV=1; PASSTHRU=()
        say() {{ :; }}
        source <(sed -n '/^hand_over()/,/^}}/p' "{os.path.abspath(INSTALL_SH)}")
        hand_over
    '''
    env = {k: v for k, v in os.environ.items() if k != "PYTHONSAFEPATH"}
    env["PYTHONPATH"] = str(site)
    return subprocess.run(["bash", "-c", script], cwd=cwd, capture_output=True, text=True,
                          env=env, timeout=60)


def test_stage_two_runs_the_venv_installer_from_inside_a_glq_checkout(tmp_path):
    checkout = tmp_path / "checkout"
    _glq_tree(checkout, "checkout glq")
    proc = _hand_over_from(tmp_path, cwd=checkout)
    assert proc.returncode == 0, proc.stderr
    assert "checkout glq" not in proc.stdout, (
        f"stage two imported glq from the current directory:\n{proc.stdout}")
    assert proc.stdout.splitlines() == ["venv glq installer", "venv glq --verify"], (
        "the installer's own --verify child must find the venv's glq too, in released "
        f"versions as well as this one:\n{proc.stdout}")


def test_no_uv_is_documented_in_help():
    assert "--no-uv" in _run(["--help"]).stdout


def _run_install_fns(tmp_path, body, *, use_uv="1", glq_source=""):
    """Run install.sh's front-end functions for real, against a fake venv whose `pip` logs
    each call to calls.log and refuses `uv==…` (a mirror without uv, a platform without a
    uv wheel), and whose `uv` logs too."""
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    log = tmp_path / "calls.log"
    (venv / "bin" / "pip").write_text(
        f'#!/bin/sh\necho "pip $*" >> "{log}"\n'
        'case "$*" in *uv==*) exit 1 ;; esac\nexit 0\n')
    (venv / "bin" / "uv").write_text(f'#!/bin/sh\necho "uv $*" >> "{log}"\nexit 0\n')
    for exe in ("pip", "uv"):
        (venv / "bin" / exe).chmod(0o755)
    script = f'''
        set -euo pipefail
        IFS=$'\\n\\t'
        GLQ_VENV="{venv}"; DRY_RUN=0; USE_UV={use_uv}; GLQ_SOURCE="{glq_source}"
        UV_SPEC=$(sed -n 's/^UV_SPEC="\\(.*\\)"$/\\1/p' "{INSTALL_SH}")
        say() {{ printf '%s\\n' "$*"; }}
        warn() {{ printf '%s\\n' "$*" >&2; }}
        source <(sed -n '/^run()/,/^}}/p; /^dist_name()/,/^}}/p; /^bootstrap_uv()/,/^}}/p; /^pip_install()/,/^}}/p' "{INSTALL_SH}")
        {body}
    '''
    proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    return proc, (log.read_text() if log.exists() else "")


def test_a_failed_uv_install_falls_back_to_pip(tmp_path):
    proc, calls = _run_install_fns(tmp_path, 'bootstrap_uv\npip_install --upgrade glq ninja')
    assert proc.returncode == 0, proc.stderr
    assert "installing with pip instead" in proc.stderr, proc.stderr
    assert calls.splitlines()[-1] == "pip install --upgrade glq ninja", calls
    assert not any(c.startswith("uv ") for c in calls.splitlines()), calls


def test_a_working_uv_does_the_install(tmp_path):
    """The other branch, and the mechanism check: the install really reaches `uv`."""
    venv = tmp_path / "venv"
    proc, calls = _run_install_fns(
        tmp_path, 'pip_install --upgrade "cuda-toolkit[nvcc,cccl]==13.0.3.0"')
    assert proc.returncode == 0, proc.stderr
    assert calls.splitlines() == [
        f"uv pip install --python {venv}/bin/python --compile-bytecode "
        "--upgrade-package cuda-toolkit cuda-toolkit[nvcc,cccl]==13.0.3.0"], calls


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck not installed")
def test_shellcheck_is_clean():
    proc = subprocess.run(["shellcheck", "-S", "warning", INSTALL_SH],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout


def test_readme_advertises_the_raw_url():
    """The one-liner users copy must point at a URL that actually serves the file —
    github.com/<org>/<repo>/install.sh is a 404."""
    readme = _read(os.path.join(ROOT, "README.md"))
    assert "raw.githubusercontent.com/cnygaard/glq/main/install.sh" in readme


# ------------------------------------------------ the venv must be usable by other builders
#
# glq is not the only thing that compiles CUDA in this venv. vLLM JIT-builds flashinfer at
# engine start, and on a machine whose only CUDA is the pip wheels it dies exactly where glq
# used to (measured in a container, 2026-08-15):
#
#     c++ … -L …/nvidia/cu13/lib64 -lcudart … /usr/bin/ld: cannot find -lcudart
#
# The repair therefore belongs to the *installer*, not to the installed glq: a new install.sh
# must be able to fix the venv it just created without depending on a new glq being released
# first. Measured with the rewritten Dockerfile — installer from this branch, glq 0.8.5 from
# PyPI — GLQ's kernels baked fine and vLLM still could not start.

def test_the_installer_repairs_the_cuda_wheel_layout_itself(tmp_path):
    """Not delegated to `python -m glq.installer`: that is whatever glq version got installed,
    which on any published release predates this fix."""
    src = _read(INSTALL_SH)
    body = src.split("install_cuda_toolchain()", 1)[-1].split("\ninstall_glq()", 1)[0]
    assert "lib64" in body, (
        "install.sh never creates the lib64/ that CUDA build systems pass to -L; the pip "
        "wheels ship lib/ only")
    assert "libcudart.so" in body, (
        "install.sh never creates the unversioned libcudart.so that -lcudart resolves through")


def test_the_layout_repair_is_reported_not_silent(tmp_path):
    """It mutates site-packages. Doing that without saying so is how an installer earns
    distrust — and if it ever goes wrong, the log is the only evidence."""
    body = _read(INSTALL_SH)
    repair = body.split("install_cuda_toolchain()", 1)[-1].split("\ninstall_glq()", 1)[0]
    assert re.search(r'say\s|warn\s', repair), "the repair step prints nothing"


def test_the_layout_repair_is_confined_to_the_installer_own_venv(tmp_path):
    """The hazard in a shell glob is an empty variable: `$GLQ_VENV/lib/python*/…` becomes
    `/lib/python*/…` — a system path — if GLQ_VENV is ever blank. Every path in the repair
    must be anchored to the variable, and the function must refuse to run when that variable
    does not point at a venv it created."""
    src = _read(INSTALL_SH)
    repair = src.split("repair_cuda_wheel_layout() {", 1)[-1].split("\n}", 1)[0]

    assert '[ -x "$GLQ_VENV/bin/python" ]' in repair, (
        "no guard that $GLQ_VENV is actually a venv before globbing under it")
    for line in repair.splitlines():
        if "site-packages" in line:
            assert '"$GLQ_VENV"' in line, f"unanchored path in the repair loop: {line.strip()}"
    assert "/usr" not in repair, "the repair references a system path"


# ---------------------------------------------------------------- PATH in ~/.bashrc

def _run_home(args, home, extra_env=None, path=None):
    """Run with HOME pointed at a sandbox so the rc files are inspectable. SHELL is pinned
    to bash so the rc-file choice is deterministic regardless of the developer's shell."""
    env = {"HOME": str(home), "GLQ_HOME": str(home / ".glq"), "SHELL": "/bin/bash"}
    if path is not None:
        env["PATH"] = path
    env.update(extra_env or {})
    return _run(args, env=env)


def test_dry_run_announces_the_bashrc_path_export(tmp_path):
    """The venv is used by absolute path in every printed instruction, so nothing ever puts
    its bin/ on PATH — and FlashInfer's sm_120 sampler JIT invokes `ninja` by bare name,
    which then fails on a box where the install itself was flawless. The installer now
    offers the fix by default; dry-run must show it without touching the file."""
    home = tmp_path / "h"
    home.mkdir()
    proc = _run_home(["--dry-run", "--yes"], home)
    assert proc.returncode == 0, proc.stderr
    assert ".bashrc" in proc.stdout
    assert 'export PATH="$PATH:' in proc.stdout, proc.stdout
    assert not (home / ".bashrc").exists(), "dry-run must not write the rc file"


def test_no_modify_path_opts_out(tmp_path):
    home = tmp_path / "h"
    home.mkdir()
    proc = _run_home(["--dry-run", "--yes", "--no-modify-path"], home)
    assert proc.returncode == 0, proc.stderr
    assert "export PATH" not in proc.stdout


def test_path_export_skipped_when_venv_bin_already_on_path(tmp_path):
    home = tmp_path / "h"
    home.mkdir()
    venv_bin = str(home / ".glq" / "venv" / "bin")
    proc = _run_home(["--dry-run", "--yes"], home,
                     path=os.environ["PATH"] + ":" + venv_bin)
    assert proc.returncode == 0, proc.stderr
    assert "already on PATH" in proc.stdout
    assert "export PATH" not in proc.stdout


def test_path_export_skipped_when_bashrc_already_has_it(tmp_path):
    """Idempotent across re-runs: the one-liner is documented as safe to run again, and a
    second copy of the export per run would grow the rc file forever."""
    home = tmp_path / "h"
    home.mkdir()
    venv_bin = str(home / ".glq" / "venv" / "bin")
    (home / ".bashrc").write_text(f'export PATH="$PATH:{venv_bin}"\n')
    proc = _run_home(["--dry-run", "--yes"], home)
    assert proc.returncode == 0, proc.stderr
    assert "already" in proc.stdout.lower()
    assert proc.stdout.count("export PATH") == 0, proc.stdout


def test_help_documents_no_modify_path():
    proc = _run(["--help"])
    assert "--no-modify-path" in proc.stdout


def test_zsh_users_get_zshrc(tmp_path):
    """The rc file follows the LOGIN shell, not the shell running the installer — the
    one-liner always executes under bash, so $SHELL is the only signal a zsh user emits."""
    home = tmp_path / "h"
    home.mkdir()
    proc = _run_home(["--dry-run", "--yes"], home, extra_env={"SHELL": "/usr/bin/zsh"})
    assert proc.returncode == 0, proc.stderr
    assert ".zshrc" in proc.stdout
    assert ".bashrc" not in proc.stdout


def test_unknown_shell_prints_the_line_instead_of_guessing(tmp_path):
    """fish does not speak POSIX export; writing bash syntax into its config would break
    every new shell. Print the line, let the user place it."""
    home = tmp_path / "h"
    home.mkdir()
    proc = _run_home(["--dry-run", "--yes"], home, extra_env={"SHELL": "/usr/bin/fish"})
    assert proc.returncode == 0, proc.stderr
    assert "add this yourself" in proc.stdout
    assert ".bashrc" not in proc.stdout and ".zshrc" not in proc.stdout


def _run_path_fn(tmp_path, *, modify_path="1", pre_path=None):
    """Execute just ensure_venv_on_path() in a bash harness and report the process PATH.

    The rc-file append cannot help the shell ALREADY running install.sh — and that
    process's env is what hand_over (and its offer to start glq-chat) inherits. Measured:
    a chat started right after installing crashed with FileNotFoundError: 'ninja' because
    FlashInfer's JIT resolves tools via PATH.
    """
    script = f'''
        set -euo pipefail
        GLQ_VENV=/fake/venv; HOME="{tmp_path}"; MODIFY_PATH={modify_path}
        DRY_RUN=0; SHELL=/bin/bash
        {f'PATH="{pre_path}"' if pre_path else ""}
        say() {{ :; }}
        source <(sed -n "/^ensure_venv_on_path()/,/^}}/p" "{INSTALL_SH}")
        ensure_venv_on_path
        case ":$PATH:" in *":/fake/venv/bin:"*) echo EXPORTED;; *) echo MISSING;; esac
    '''
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


def test_the_running_process_gets_the_venv_on_path(tmp_path):
    proc = _run_path_fn(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "EXPORTED" in proc.stdout, proc.stdout + proc.stderr


def test_no_modify_path_still_exports_for_this_process(tmp_path):
    """--no-modify-path is about the user's rc files. The script's own environment dies
    with the script, so exporting there breaks nothing the flag promises — and without it
    the 'start now?' offer launches a chat that cannot find ninja."""
    proc = _run_path_fn(tmp_path, modify_path="0")
    assert proc.returncode == 0, proc.stderr
    assert "EXPORTED" in proc.stdout, proc.stdout + proc.stderr
    assert not (tmp_path / ".bashrc").exists(), "--no-modify-path must not write rc files"


# ------------------------------------------- the terminal that ran the installer
#
# install.sh runs as a child of the user's shell. The rc-file line reaches new terminals, and
# the export in ensure_venv_on_path reaches this script and what it starts, but no child
# process can change its parent's PATH: the terminal the one-liner was typed into still cannot
# find glq-chat. Sourcing the rc file in here would change only this script's own environment.
# The user has to run `source ~/.bashrc` themselves, so that is the last thing printed. Said
# mid-run, it scrolled away under glq-setup's summary.

def _last_line(stdout):
    return [ln.strip() for ln in stdout.splitlines() if ln.strip()][-1]


@pytest.mark.parametrize("shell,rc", [("/bin/bash", ".bashrc"), ("/usr/bin/zsh", ".zshrc")])
def test_the_last_line_sources_the_rc_file(tmp_path, shell, rc):
    home = tmp_path / "h"
    home.mkdir()
    proc = _run_home(["--dry-run", "--yes"], home, extra_env={"SHELL": shell})
    assert proc.returncode == 0, proc.stderr
    assert _last_line(proc.stdout) == f"source ~/{rc}", proc.stdout


def test_a_rerun_from_a_terminal_without_the_venv_still_says_to_source(tmp_path):
    """The rc file already has the line (an earlier install), but this terminal was opened
    before it, or has not read it since."""
    home = tmp_path / "h"
    home.mkdir()
    (home / ".bashrc").write_text(f'export PATH="$PATH:{home}/.glq/venv/bin"\n')
    proc = _run_home(["--dry-run", "--yes"], home)
    assert proc.returncode == 0, proc.stderr
    assert _last_line(proc.stdout) == "source ~/.bashrc", proc.stdout


def test_no_source_hint_when_this_terminal_already_finds_the_venv(tmp_path):
    home = tmp_path / "h"
    home.mkdir()
    proc = _run_home(["--dry-run", "--yes"], home,
                     path=os.environ["PATH"] + ":" + str(home / ".glq" / "venv" / "bin"))
    assert proc.returncode == 0, proc.stderr
    assert "source ~/" not in proc.stdout, proc.stdout


@pytest.mark.parametrize("args,env", [(["--no-modify-path"], {}),
                                      ([], {"SHELL": "/usr/bin/fish"})])
def test_no_source_hint_without_an_rc_file_written(tmp_path, args, env):
    """--no-modify-path writes nothing, and fish gets the line to place itself, so there is
    no file that would put the venv on PATH."""
    home = tmp_path / "h"
    home.mkdir()
    proc = _run_home(["--dry-run", "--yes", *args], home, extra_env=env)
    assert proc.returncode == 0, proc.stderr
    assert "source ~/" not in proc.stdout, proc.stdout


def test_in_process_export_does_not_suppress_the_rc_append(tmp_path):
    """The export must not trick the 'already on PATH' check into skipping the rc file —
    the append is for FUTURE shells, which the process env cannot reach."""
    proc = _run_path_fn(tmp_path)
    assert proc.returncode == 0, proc.stderr
    rc = tmp_path / ".bashrc"
    assert rc.exists() and "/fake/venv/bin" in rc.read_text(), (
        "rc append was skipped; future shells stay broken")


# ---- --cpu: the CPU-serving install path -------------------------------------------------

def test_cpu_flag_is_documented_in_help():
    proc = _run(["--help"])
    assert "--cpu" in proc.stdout


def test_cpu_flag_reaches_stage_two():
    """glq-setup owns the vLLM wheel choice, so the flag must survive the hand-over —
    the old --assume-no-gpu was consumed in stage 1 and never forwarded."""
    src = Path(INSTALL_SH).read_text()
    cpu_case = [ln for ln in src.splitlines() if "--cpu)" in ln]
    assert cpu_case and "PASSTHRU" in cpu_case[0], cpu_case


def test_assume_no_gpu_remains_accepted_as_an_alias():
    src = Path(INSTALL_SH).read_text()
    assert "--assume-no-gpu)" in src


def test_no_gpu_skips_the_cuda_toolchain():
    """pip-installing nvcc + CCCL on a CPU-only box wastes minutes and gigabytes for a
    toolchain nothing will ever invoke — the CPU extension needs only a C++ compiler."""
    src = Path(INSTALL_SH).read_text()
    assert "skipping the CUDA build toolchain" in src
