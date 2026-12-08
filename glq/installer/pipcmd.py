"""Which front end installs packages into the venv, uv or pip, and the command for each.

install.sh puts an exactly pinned uv into the venv beside pip and tells this stage which one
it chose (`GLQ_USE_UV`). uv downloads in parallel and resolves faster, but it is not a drop-in
replacement, and the command for it differs from pip's in four places:

* `uv pip install --upgrade` lets EVERY package in the venv move. pip's moves the named
  packages, and their dependencies only where needed. So the uv form names each package with
  `--upgrade-package`.
* uv reads neither pip.conf nor `PIP_*` variables (uv docs, "Compatibility with pip"). With a
  company mirror, proxy or certificate set up for pip, a uv install would go around it, so any
  such setting means pip.
* With `--extra-index-url`, uv by default takes a package only from the first index that has
  it, while pip takes the best version across all of them. The CPU wheel path relies on pip's
  rule, so that call gets `--index-strategy unsafe-best-match`, which the uv docs name as the
  one closest to pip.
* uv does not compile `.pyc` files while installing, so the first `vllm` start would do it and
  load slower. `--compile-bytecode` keeps pip's behaviour.

FlashInfer's kernel wheels are the one install neither front end chooses. `vllm
download-kernels` decides which wheels match the installed FlashInfer and CUDA, and runs
FlashInfer's own installer, which uses `python -m pip` unless uv created the venv. Under uv the
installer asks for that plan (`--dry-run`) and runs each install it lists through uv
(`flashinfer_uv_installs`).

pip stays in the venv either way: vLLM's own command is the fallback whenever that plan cannot
be read or a uv install of it fails, and the commands this installer prints for users name it.

Stdlib only, like the rest of `glq.installer`.
"""
from __future__ import annotations

import os
import re
import shlex
from pathlib import Path

#: pip settings that decide where packages come from, or how pip reaches them.
NETWORK_KEYS = ("index-url", "extra-index-url", "find-links", "no-index", "trusted-host",
                "cert", "client-cert", "proxy")

#: Any of NETWORK_KEYS set in a pip config file. pip accepts `index_url` for `index-url`.
_NETWORK_KEY_RE = re.compile(
    r"^[ \t]*(" + "|".join(k.replace("-", "[-_]") for k in NETWORK_KEYS) + r")[ \t]*[=:]",
    re.MULTILINE)

#: pip's site-wide file outside the XDG directories. A module constant so tests can move it.
SITE_CONFIG = Path("/etc/pip.conf")


def _venv_bin(venv: Path, exe: str) -> Path:
    return Path(venv) / ("Scripts" if os.name == "nt" else "bin") / exe


def dist_name(spec: str) -> str:
    """The distribution a requirement installs.

    `cuda-toolkit[nvcc,cccl]==13.0.3.0` -> `cuda-toolkit`, and for a wheel, the name from its
    file name: `https://…/vllm-0.34.0+cpu-cp38-abi3-manylinux_2_34_x86_64.whl` -> `vllm`.
    """
    spec = spec.strip()
    if spec.endswith(".whl"):
        return spec.rsplit("/", 1)[-1].split("-", 1)[0]
    m = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", spec)
    if not m:
        raise ValueError(f"no distribution name in requirement {spec!r}")
    return m.group(0)


def _pip_config_files(venv: Path, env) -> list[Path]:
    """The files pip reads, in its own order (pip docs, "Configuration"): site-wide, per
    user, the venv's own, then PIP_CONFIG_FILE."""
    home = Path(env.get("HOME") or Path.home())
    files = [Path(d) / "pip" / "pip.conf"
             for d in (env.get("XDG_CONFIG_DIRS") or "/etc/xdg").split(":") if d]
    files.append(SITE_CONFIG)
    files.append(Path(env.get("XDG_CONFIG_HOME") or home / ".config") / "pip" / "pip.conf")
    files.append(home / ".pip" / "pip.conf")
    files.append(Path(venv) / "pip.conf")
    if env.get("PIP_CONFIG_FILE"):
        files.append(Path(env["PIP_CONFIG_FILE"]))
    return files


def pip_network_setting(venv, environ=None) -> str | None:
    """Where pip is told to fetch from or connect through, as a phrase to print, or None.

    A `PIP_*` variable, or a key in a pip config file. `PIP_CONFIG_FILE=/dev/null` turns every
    file off, as it does for pip. Other settings (`cache-dir`, `timeout`, …) do not count:
    they change nothing about where packages come from.
    """
    env = os.environ if environ is None else environ
    for key in NETWORK_KEYS:
        var = "PIP_" + key.upper().replace("-", "_")
        if env.get(var):
            return f"{var} is set"
    if env.get("PIP_CONFIG_FILE") == os.devnull:
        return None
    for path in _pip_config_files(Path(venv), env):
        try:
            text = path.read_text()
        except (OSError, UnicodeDecodeError):
            continue
        m = _NETWORK_KEY_RE.search(text)
        if m:
            return f"{path} sets {m.group(1).replace('_', '-')}"
    return None


def use_uv(venv, environ=None) -> tuple[bool, str | None]:
    """(True, None) to install with uv, or (False, why) for pip.

    `why` is something worth printing, or None when pip is simply the default here: a venv
    made by an older install.sh has no uv in it, and `GLQ_USE_UV=0` comes from install.sh,
    which has already said why.
    """
    env = os.environ if environ is None else environ
    choice = env.get("GLQ_USE_UV")
    if choice == "0":
        return False, None
    uv = _venv_bin(Path(venv), "uv")
    if not uv.exists():
        return False, (f"GLQ_USE_UV=1 but there is no {uv}" if choice == "1" else None)
    if choice == "1":
        return True, None
    why = pip_network_setting(venv, env)
    if why:
        return False, f"{why}, which uv does not read"
    return True, None


def install_cmd(venv, specs, *, upgrade: bool = False, extra_args=(), target=None,
                environ=None) -> list:
    """The command that installs `specs` into `target` (default: `venv`).

    uv when `use_uv(venv)` says so, from `venv` even when the target is another venv (Open
    WebUI's). Otherwise pip, the target's own, in exactly the form the installer always used.
    """
    venv = Path(venv)
    into = Path(target) if target is not None else venv
    specs, extra_args = list(specs), list(extra_args)
    uv, _ = use_uv(venv, environ)
    if not uv:
        return [_venv_bin(into, "pip"), "install", *(["--upgrade"] if upgrade else []),
                *specs, *extra_args]
    cmd = [_venv_bin(venv, "uv"), "pip", "install", "--python", _venv_bin(into, "python"),
           "--compile-bytecode"]
    if upgrade:
        for spec in specs:
            cmd += ["--upgrade-package", dist_name(spec)]
    if "--extra-index-url" in extra_args:
        cmd += ["--index-strategy", "unsafe-best-match"]
    return cmd + specs + extra_args


#: The options FlashInfer's kernel installer puts on its pip command (FlashInfer 0.7.3 and
#: 0.7.6.post1, `_build_pip_install_cmd`), besides --upgrade. Anything else means that
#: installer changed, and its plan is not translated: vLLM's own command runs it with pip
#: instead.
_FLASHINFER_FLAGS = ("--no-deps", "--pre")
_FLASHINFER_VALUE_OPTIONS = ("--index-url",)


def _flashinfer_install_args(argv):
    """(specs, upgrade, other args) from one of FlashInfer's install commands, or None.

    Two front ends are read: `<python> -m pip install …`, what it runs in install.sh's venv,
    and `<uv> pip install --python <python> …`, what it runs in a venv uv created.
    """
    at = next((i for i in range(len(argv) - 1) if argv[i:i + 2] == ["pip", "install"]), None)
    if at is None:
        return None
    front, rest = argv[:at], argv[at + 2:]
    if len(front) == 1 and rest[:1] == ["--python"] and len(rest) >= 2:
        rest = rest[2:]
    elif not (len(front) == 2 and front[1] == "-m"):
        return None
    specs, upgrade, other = [], False, []
    args = iter(rest)
    for arg in args:
        if arg in ("--upgrade", "-U"):
            upgrade = True
        elif arg in _FLASHINFER_FLAGS:
            other.append(arg)
        elif arg in _FLASHINFER_VALUE_OPTIONS:
            value = next(args, None)
            if value is None:
                return None
            other += [arg, value]
        elif arg.startswith("-"):
            return None
        else:
            specs.append(arg)
    return (specs, upgrade, other) if specs else None


def flashinfer_uv_installs(venv, plan: str, *, environ=None) -> list | None:
    """The uv form of every install in `plan`, the output of `vllm download-kernels --dry-run`.

    vLLM and FlashInfer still decide what to install: the wheels, the index, the CUDA label.
    Only the front end changes, by the same rules as `install_cmd` (FlashInfer's --upgrade
    becomes --upgrade-package for the package it names). None when the venv installs with
    pip, when the plan has no install in it, or when any one command in it is not what this
    reads: all of FlashInfer's installs go through uv, or none of them do.
    """
    if not use_uv(venv, environ)[0]:
        return None
    cmds = []
    for line in plan.splitlines():
        line = line.strip()
        if not line.startswith("Command:"):
            continue
        try:
            parsed = _flashinfer_install_args(shlex.split(line[len("Command:"):]))
        except ValueError:
            return None
        if parsed is None:
            return None
        specs, upgrade, other = parsed
        cmds.append(install_cmd(venv, specs, upgrade=upgrade, extra_args=other,
                                environ=environ))
    return cmds or None
