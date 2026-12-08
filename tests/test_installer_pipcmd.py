"""Which front end installs packages into the venv (uv or pip), and the command for each.

install.sh puts an exactly pinned uv into the venv beside pip, and `uv pip install` then does
the installs: it downloads in parallel where pip fetches one file at a time. It is not a
drop-in replacement, and each difference below would change an install without a word:

* `uv pip install --upgrade` lets EVERY package move; pip's moves only the named ones and
  their deps as needed. So the uv form names each package with `--upgrade-package`.
* uv reads neither pip.conf nor `PIP_*` variables (uv docs, "Compatibility with pip"). A
  user with a company mirror or proxy configured for pip would have uv go around it, so
  any such setting means pip.
* With `--extra-index-url`, uv takes a package only from the first index that has it; pip
  takes the best version across all of them. The CPU wheel path needs pip's behaviour.
* uv does not compile `.pyc` files at install time, so the first `vllm` start would do it,
  and load time would grow. `--compile-bytecode` keeps pip's behaviour.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from glq.installer import pipcmd  # noqa: E402

CPU_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.34.0/"
             "vllm-0.34.0+cpu-cp38-abi3-manylinux_2_34_x86_64.whl")


@pytest.fixture
def clean_env(tmp_path):
    """No pip settings at all, from anywhere: an empty HOME, no PIP_* variables, and no
    site-wide config directories."""
    return {"HOME": str(tmp_path / "home"), "XDG_CONFIG_DIRS": str(tmp_path / "xdg")}


def _venv(tmp_path, *, uv=True) -> Path:
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    for exe in ("python", "pip") + (("uv",) if uv else ()):
        (venv / "bin" / exe).write_text("#!/bin/sh\n")
        (venv / "bin" / exe).chmod(0o755)
    return venv


# ---- the distribution a requirement names ------------------------------------------------

@pytest.mark.parametrize("spec, name", [
    ("vllm==0.34.0", "vllm"),
    ("transformers==5.22.2", "transformers"),
    ("gradio>=6.32.0", "gradio"),
    ("openai", "openai"),
    ("glq[quantize]", "glq"),
    ("cuda-toolkit[nvcc,cccl]==13.0.3.0", "cuda-toolkit"),
    ("open-webui", "open-webui"),
    (CPU_WHEEL, "vllm"),
    ("/wheels/glq-9.9.9-cp312-cp312-linux_x86_64.whl", "glq"),
])
def test_dist_name(spec, name):
    assert pipcmd.dist_name(spec) == name


# ---- pip settings uv would not read -------------------------------------------------------

@pytest.mark.parametrize("var", ["PIP_INDEX_URL", "PIP_EXTRA_INDEX_URL", "PIP_FIND_LINKS",
                                 "PIP_TRUSTED_HOST", "PIP_CERT", "PIP_PROXY"])
def test_a_pip_network_variable_is_found(tmp_path, clean_env, var):
    env = {**clean_env, var: "https://mirror.example/simple"}
    why = pipcmd.pip_network_setting(_venv(tmp_path), env)
    assert why and var in why, why


def test_no_setting_anywhere_is_none(tmp_path, clean_env):
    assert pipcmd.pip_network_setting(_venv(tmp_path), clean_env) is None


def test_a_users_pip_conf_with_a_mirror_is_found(tmp_path, clean_env):
    conf = Path(clean_env["HOME"]) / ".config" / "pip" / "pip.conf"
    conf.parent.mkdir(parents=True)
    conf.write_text("[global]\nindex-url = https://mirror.example/simple\n")
    why = pipcmd.pip_network_setting(_venv(tmp_path), clean_env)
    assert why and str(conf) in why and "index-url" in why, why


def test_the_legacy_user_file_and_the_venvs_own_are_read_too(tmp_path, clean_env):
    legacy = Path(clean_env["HOME"]) / ".pip" / "pip.conf"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("[global]\nextra-index-url = https://mirror.example/simple\n")
    assert "extra-index-url" in pipcmd.pip_network_setting(_venv(tmp_path), clean_env)

    legacy.unlink()
    venv = tmp_path / "venv"
    (venv / "pip.conf").write_text("[install]\ntrusted-host = mirror.example\n")
    assert "trusted-host" in pipcmd.pip_network_setting(venv, clean_env)


def test_a_site_wide_xdg_config_is_read(tmp_path, clean_env):
    conf = Path(clean_env["XDG_CONFIG_DIRS"]) / "pip" / "pip.conf"
    conf.parent.mkdir(parents=True)
    conf.write_text("[global]\nfind-links = /srv/wheels\n")
    assert "find-links" in pipcmd.pip_network_setting(_venv(tmp_path), clean_env)


def test_pip_config_file_is_read(tmp_path, clean_env):
    conf = tmp_path / "custom.conf"
    conf.write_text("[global]\nproxy = http://proxy.example:3128\n")
    env = {**clean_env, "PIP_CONFIG_FILE": str(conf)}
    assert "proxy" in pipcmd.pip_network_setting(_venv(tmp_path), env)


def test_underscore_spelling_counts(tmp_path, clean_env):
    """pip accepts `index_url` as well as `index-url` in its files."""
    conf = tmp_path / "custom.conf"
    conf.write_text("[global]\nindex_url = https://mirror.example/simple\n")
    env = {**clean_env, "PIP_CONFIG_FILE": str(conf)}
    assert "index-url" in pipcmd.pip_network_setting(_venv(tmp_path), env)


def test_a_cache_dir_alone_does_not_count(tmp_path, clean_env):
    """The distro matrix sets `PIP_CACHE_DIR`; where pip keeps its cache changes nothing about
    where packages come from, so it must not turn uv off."""
    conf = Path(clean_env["HOME"]) / ".config" / "pip" / "pip.conf"
    conf.parent.mkdir(parents=True)
    conf.write_text("[global]\ncache-dir = /pipcache\ntimeout = 60\n")
    env = {**clean_env, "PIP_CACHE_DIR": "/pipcache"}
    assert pipcmd.pip_network_setting(_venv(tmp_path), env) is None


def test_pip_config_file_devnull_turns_every_file_off(tmp_path, clean_env):
    """pip's own rule: PIP_CONFIG_FILE=/dev/null loads no configuration files at all."""
    conf = Path(clean_env["HOME"]) / ".config" / "pip" / "pip.conf"
    conf.parent.mkdir(parents=True)
    conf.write_text("[global]\nindex-url = https://mirror.example/simple\n")
    env = {**clean_env, "PIP_CONFIG_FILE": os.devnull}
    assert pipcmd.pip_network_setting(_venv(tmp_path), env) is None


# ---- uv or pip ---------------------------------------------------------------------------

def test_uv_in_the_venv_and_no_pip_settings_means_uv(tmp_path, clean_env):
    assert pipcmd.use_uv(_venv(tmp_path), clean_env) == (True, None)


def test_no_uv_in_the_venv_means_pip(tmp_path, clean_env):
    """A venv made by an older install.sh has no uv; `glq-setup` there keeps using pip."""
    assert pipcmd.use_uv(_venv(tmp_path, uv=False), clean_env) == (False, None)


def test_glq_use_uv_0_means_pip_even_with_uv_present(tmp_path, clean_env):
    env = {**clean_env, "GLQ_USE_UV": "0"}
    assert pipcmd.use_uv(_venv(tmp_path), env) == (False, None)


def test_a_pip_mirror_means_pip_and_says_why(tmp_path, clean_env):
    env = {**clean_env, "PIP_INDEX_URL": "https://mirror.example/simple"}
    uv, why = pipcmd.use_uv(_venv(tmp_path), env)
    assert uv is False
    assert "PIP_INDEX_URL" in why and "uv does not read" in why, why


def test_glq_use_uv_1_without_uv_falls_back_to_pip_and_says_why(tmp_path, clean_env):
    env = {**clean_env, "GLQ_USE_UV": "1"}
    uv, why = pipcmd.use_uv(_venv(tmp_path, uv=False), env)
    assert uv is False and why and "uv" in why, why


# ---- the command for each -----------------------------------------------------------------

def test_pip_commands_are_exactly_the_old_ones(tmp_path, clean_env):
    """With pip the argv must not drift: these are the commands the installer always ran."""
    venv = _venv(tmp_path, uv=False)
    pip = venv / "bin" / "pip"
    assert pipcmd.install_cmd(venv, ["vllm==0.34.0", "transformers==5.22.2"], upgrade=True,
                              environ=clean_env) == \
        [pip, "install", "--upgrade", "vllm==0.34.0", "transformers==5.22.2"]
    assert pipcmd.install_cmd(venv, ["glq[quantize]"], environ=clean_env) == \
        [pip, "install", "glq[quantize]"]
    assert pipcmd.install_cmd(venv, [CPU_WHEEL], upgrade=True,
                              extra_args=["--extra-index-url", "https://x/whl/cpu"],
                              environ=clean_env) == \
        [pip, "install", "--upgrade", CPU_WHEEL, "--extra-index-url", "https://x/whl/cpu"]


def test_uv_targets_the_venvs_python_and_compiles_bytecode(tmp_path, clean_env):
    venv = _venv(tmp_path)
    cmd = [str(c) for c in pipcmd.install_cmd(venv, ["glq[quantize]"], environ=clean_env)]
    assert cmd[:6] == [str(venv / "bin" / "uv"), "pip", "install",
                       "--python", str(venv / "bin" / "python"), "--compile-bytecode"], cmd
    assert cmd[-1] == "glq[quantize]"
    assert "--upgrade" not in cmd and "--upgrade-package" not in cmd, cmd


def test_uv_upgrades_only_the_packages_it_names(tmp_path, clean_env):
    venv = _venv(tmp_path)
    cmd = [str(c) for c in pipcmd.install_cmd(
        venv, ["vllm==0.34.0", "transformers==5.22.2", "gradio>=6.32.0"], upgrade=True,
        environ=clean_env)]
    assert "--upgrade" not in cmd, f"--upgrade lets every package in the venv move: {cmd}"
    named = [cmd[i + 1] for i, a in enumerate(cmd) if a == "--upgrade-package"]
    assert named == ["vllm", "transformers", "gradio"], cmd
    assert cmd[-3:] == ["vllm==0.34.0", "transformers==5.22.2", "gradio>=6.32.0"], cmd


def test_uv_with_an_extra_index_takes_the_best_match_like_pip(tmp_path, clean_env):
    venv = _venv(tmp_path)
    cmd = [str(c) for c in pipcmd.install_cmd(
        venv, [CPU_WHEEL], upgrade=True,
        extra_args=["--extra-index-url", "https://x/whl/cpu"], environ=clean_env)]
    at = cmd.index("--index-strategy")
    assert cmd[at + 1] == "unsafe-best-match", cmd
    assert cmd[-2:] == ["--extra-index-url", "https://x/whl/cpu"], cmd
    assert ["--upgrade-package", "vllm"] == cmd[cmd.index("--upgrade-package"):][:2], cmd


def test_uv_without_an_extra_index_keeps_uvs_default_strategy(tmp_path, clean_env):
    cmd = [str(c) for c in pipcmd.install_cmd(_venv(tmp_path), ["vllm==0.34.0"],
                                              upgrade=True, environ=clean_env)]
    assert "--index-strategy" not in cmd, cmd


def test_a_separate_target_venv_gets_its_own_python(tmp_path, clean_env):
    """Open WebUI lives in its own venv; uv from the main venv installs into it."""
    venv = _venv(tmp_path)
    other = tmp_path / "venv-webui"
    cmd = [str(c) for c in pipcmd.install_cmd(venv, ["open-webui"], upgrade=True,
                                              target=other, environ=clean_env)]
    assert cmd[0] == str(venv / "bin" / "uv")
    assert cmd[cmd.index("--python") + 1] == str(other / "bin" / "python"), cmd

    pip_cmd = [str(c) for c in pipcmd.install_cmd(
        _venv(tmp_path / "p", uv=False), ["open-webui"], upgrade=True, target=other,
        environ=clean_env)]
    assert pip_cmd == [str(other / "bin" / "pip"), "install", "--upgrade", "open-webui"]


# ---- FlashInfer's kernel wheels: vLLM and FlashInfer choose them, uv installs them -------
#
# `vllm download-kernels` runs FlashInfer's own installer, and FlashInfer installs through
# `python -m pip` unless uv created the venv (`_get_pip_install_cmd` in its __main__), which
# install.sh's venv never is. So under uv, 1.76 GB of flashinfer-cubin and the seven
# jit-cache wheels still came down through pip, one file at a time. Its `--dry-run` prints each
# install as a `Command:` line, and the installer runs those through uv instead.
#
# Captured from `python -m flashinfer download-kernels --dry-run --cuda-version 13.0`,
# FlashInfer 0.7.3 (the version vLLM 0.34.0 pins), with the interpreter path made {py}.
FLASHINFER_DRY_RUN = """\
=== Cubin Wheel Install ===
FlashInfer version: 0.7.3
Wheel index: https://flashinfer.ai/whl
Requirement: flashinfer-cubin==0.7.3
Command: {py} -m pip install --upgrade --no-deps --index-url https://flashinfer.ai/whl \
flashinfer-cubin==0.7.3
Dry run requested; pip install was not executed.
=== JIT Cache Wheel Install ===
FlashInfer version: 0.7.3
CUDA version: 13.0
Wheel CUDA label: cu130
Install mode: all
Wheel index: https://flashinfer.ai/whl/cu130
Requirement: flashinfer-jit-cache==0.7.3+cu130
Command: {py} -m pip install --upgrade --index-url https://flashinfer.ai/whl/cu130 \
flashinfer-jit-cache==0.7.3+cu130
Dry run requested; pip install was not executed.
"""

# The same plan from FlashInfer 0.7.6.post1 (the version vLLM 0.35.0 pins), captured with
# `vllm download-kernels --dry-run` on a box, interpreter path made {py}. Same format.
FLASHINFER_076_DRY_RUN = """\
=== Cubin Wheel Install ===
FlashInfer version: 0.7.6.post1
Wheel index: https://flashinfer.ai/whl
Requirement: flashinfer-cubin==0.7.6.post1
Command: {py} -m pip install --upgrade --no-deps --index-url https://flashinfer.ai/whl \
flashinfer-cubin==0.7.6.post1
Dry run requested; pip install was not executed.
=== JIT Cache Wheel Install ===
FlashInfer version: 0.7.6.post1
CUDA version: 13.0
Wheel CUDA label: cu130
Install mode: all
Wheel index: https://flashinfer.ai/whl/cu130
Requirement: flashinfer-jit-cache==0.7.6.post1+cu130
Command: {py} -m pip install --upgrade --index-url https://flashinfer.ai/whl/cu130 \
flashinfer-jit-cache==0.7.6.post1+cu130
Dry run requested; pip install was not executed.
"""


def _uv_head(venv) -> list:
    return [str(venv / "bin" / "uv"), "pip", "install", "--python",
            str(venv / "bin" / "python"), "--compile-bytecode"]


def _kernel_installs(venv, plan, env):
    cmds = pipcmd.flashinfer_uv_installs(venv, plan, environ=env)
    return None if cmds is None else [[str(c) for c in cmd] for cmd in cmds]


@pytest.mark.parametrize("dry_run, ver", [(FLASHINFER_DRY_RUN, "0.7.3"),
                                          (FLASHINFER_076_DRY_RUN, "0.7.6.post1")])
def test_each_flashinfer_install_becomes_a_uv_install(tmp_path, clean_env, dry_run, ver):
    """Same wheels, same index, same --no-deps: only the front end changes. FlashInfer's
    --upgrade becomes --upgrade-package for the one package each command names, as for every
    other install here: the jit-cache resolve pulls its six providers from FlashInfer's index,
    and uv's --upgrade would let anything else in that resolve move with them."""
    venv = _venv(tmp_path)
    plan = dry_run.format(py=venv / "bin" / "python")
    assert _kernel_installs(venv, plan, clean_env) == [
        _uv_head(venv) + ["--upgrade-package", "flashinfer-cubin", f"flashinfer-cubin=={ver}",
                          "--no-deps", "--index-url", "https://flashinfer.ai/whl"],
        _uv_head(venv) + ["--upgrade-package", "flashinfer-jit-cache",
                          f"flashinfer-jit-cache=={ver}+cu130",
                          "--index-url", "https://flashinfer.ai/whl/cu130"],
    ]


def test_flashinfers_own_uv_form_is_read_too(tmp_path, clean_env):
    """What FlashInfer prints when it picks uv itself: our uv and our --python replace its."""
    venv = _venv(tmp_path)
    plan = ("Command: /usr/local/bin/uv pip install --python /elsewhere/python --upgrade "
            "--no-deps --index-url https://flashinfer.ai/whl flashinfer-cubin==0.7.3\n")
    assert _kernel_installs(venv, plan, clean_env) == [
        _uv_head(venv) + ["--upgrade-package", "flashinfer-cubin", "flashinfer-cubin==0.7.3",
                          "--no-deps", "--index-url", "https://flashinfer.ai/whl"]]


def test_a_nightly_plan_keeps_pre(tmp_path, clean_env):
    venv = _venv(tmp_path)
    plan = ("Command: /v/bin/python -m pip install --upgrade --no-deps --pre --index-url "
            "https://flashinfer.ai/whl/nightly flashinfer-cubin==0.7.4.dev1\n")
    (cmd,) = _kernel_installs(venv, plan, clean_env)
    assert "--pre" in cmd and cmd[-1] == "https://flashinfer.ai/whl/nightly", cmd


@pytest.mark.parametrize("plan", [
    "",
    "FlashInfer is not installed; skipping its kernels.\n",
    # An option this translation does not know: guessing what it means under uv could
    # install something else, so vLLM's own command runs instead.
    "Command: /v/bin/python -m pip install --upgrade --target /x flashinfer-cubin==0.7.3\n",
    # Not an install at all.
    "Command: /v/bin/python -m pip download --no-deps flashinfer-cubin==0.7.3\n",
    # An install with nothing to install.
    "Command: /v/bin/python -m pip install --upgrade --index-url https://flashinfer.ai/whl\n",
])
def test_anything_unexpected_gives_none_so_vllms_own_command_runs(tmp_path, clean_env, plan):
    assert _kernel_installs(_venv(tmp_path), plan, clean_env) is None


def test_one_unreadable_command_drops_the_whole_plan(tmp_path, clean_env):
    """All of FlashInfer's installs or none: half through uv and half not would leave the
    kernel wheels from two different runs."""
    venv = _venv(tmp_path)
    plan = FLASHINFER_DRY_RUN.format(py=venv / "bin" / "python") + \
        "Command: /v/bin/python -m pip install --target /x flashinfer-extra==1\n"
    assert _kernel_installs(venv, plan, clean_env) is None


def test_with_pip_there_is_nothing_to_rewrite(tmp_path, clean_env):
    venv = _venv(tmp_path, uv=False)
    plan = FLASHINFER_DRY_RUN.format(py=venv / "bin" / "python")
    assert _kernel_installs(venv, plan, clean_env) is None
