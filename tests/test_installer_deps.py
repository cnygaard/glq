"""What the installer pins into the serving venv, and why.

gemma-4 is the reason both ends of the transformers range exist:

* **floor** — `>=5.13.1`, or transformers has no gemma-4 at all. Already documented on
  `_install_open_webui`, which gets its own venv precisely because it pins 5.5.4.
* **ceiling** — `<5.15`, found by bisecting on an L4 against vLLM 0.27.1. 5.15.0 moved
  gemma-4 to a per-layer ("heterogeneous") config and made the global `config.head_dim`
  raise `AmbiguousGlobalPerLayerAttributeError`, which vLLM reads while building its
  ModelConfig. Measured, config-construction only:

      transformers 5.15.0  ->  FAIL  AmbiguousGlobalPerLayerAttributeError
      5.14.1 / 5.13.1 / 5.12.1 / 5.11.0 / 5.10.4  ->  OK, head_size=512

  This is not a GLQ bug: stock bf16 `google/gemma-4-E2B-it` fails identically on 5.15.0
  with no GLQ in the process. Nor is it fixable with the escape hatch transformers offers —
  setting `allow_global_per_layer_attribute_access` gets a ModelConfig with head_size=256
  for a model whose layers are 256 *and* 512, and the weight loader then dies on
  `assert param.size() == loaded_weight.size()`.

Drop the ceiling when vLLM can build a heterogeneous gemma-4 from per-layer configs.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from glq.installer import __main__ as M  # noqa: E402


def _pip_commands(components):
    seen = []
    M._install_python_extras(lambda cmd, **kw: seen.append([str(c) for c in cmd]),
                             Path("/home/u/.glq/venv"), components)
    return " ".join(" ".join(c) for c in seen)


def test_serving_pins_transformers_exactly():
    """Left to pip's resolver, serving has broken twice — once from resolving too new, once
    from a ceiling that outlived its cause. An exact pin is the version actually measured."""
    flat = _pip_commands(("core", "vllm"))
    assert "transformers" in flat, f"transformers is left to pip's resolver:\n{flat}"
    assert "==5.25.1" in flat, f"transformers is not pinned exactly:\n{flat}"


def _tf_pin(flat):
    import re
    m = re.search(r"transformers==(\d+\.\d+\.\d+)", flat)
    assert m, f"no exact transformers pin found:\n{flat}"
    return m.group(1)


def test_the_transformers_pin_fits_the_vllm_pin():
    """vLLM 0.35.0 declares `transformers>=5.16.1,<5.26.0` (0.34.0: `<5.23.0`, 0.33.0:
    `<5.21.0`); a pin outside that range makes the installer's one resolve impossible."""
    from packaging.version import Version
    assert _vllm_pin(_pip_commands(("core", "vllm"))) == (0, 35, 0), \
        "the vLLM pin moved: re-read its transformers range before trusting this test"
    v = Version(_tf_pin(_pip_commands(("core", "vllm"))))
    assert Version("5.16.1") <= v < Version("5.26.0"), v


def test_the_pin_can_serve_super_vl():
    """Nemotron-3.5-Super-VL's `nemotron_h_omni` config landed in transformers 5.18.0, so on
    the old 5.17.0 pin every Super-VL serve needed a transformers overlay. The pin must also
    sit inside the window glq's NemotronH support was validated on."""
    from glq.fused_experts import _require_tested_transformers
    _require_tested_transformers(_tf_pin(_pip_commands(("core", "vllm"))), omni=True)


def test_the_pin_can_load_qwen4_exp():
    """`qwen4_exp` (Qwen3.8-Flash-Next) landed in transformers 5.16.0. Under the old
    `<5.15` ceiling install.sh produced an environment that could not load the model at all
    -- "Transformers does not recognize this architecture" -- so the pin must stay >=5.16."""
    import re
    flat = _pip_commands(("core", "vllm"))
    m = re.search(r"transformers==(\d+)\.(\d+)", flat)
    assert m, f"no exact transformers pin found:\n{flat}"
    assert (int(m.group(1)), int(m.group(2))) >= (5, 16), f"{m.group(0)} predates qwen4_exp"


def test_the_pin_keeps_the_floor_gemma4_needs():
    """5.13.1 is where transformers gained gemma-4; anything pinned must be at or above it."""
    import re
    m = re.search(r"transformers==(\d+)\.(\d+)\.(\d+)", _pip_commands(("core", "vllm")))
    assert m and tuple(map(int, m.groups())) >= (5, 13, 1)


def _vllm_pin(flat):
    import re
    m = re.search(r"(?<![\w/])vllm==(\d+)\.(\d+)\.(\d+)(?!\S)", flat)
    assert m, f"vLLM is not pinned exactly:\n{flat}"
    return tuple(map(int, m.groups()))


def test_serving_pins_vllm_exactly():
    """vLLM 0.33.0 (2026-11-02) requires `pillow>=13`, and every gradio from 6.31.0 back to
    3.37 caps `pillow<13`. Left unpinned, pip walked 215 gradio releases looking for one
    without the cap and settled on 3.36.1, which glq-chat cannot run. An exact pin is the
    version actually measured, like transformers'."""
    flat = _pip_commands(("core", "vllm", "chat"))
    _vllm_pin(flat)
    assert " vllm " not in f" {flat} ", f"a bare `vllm` is left to pip's resolver:\n{flat}"


def _gradio_floor(flat):
    import re
    m = re.search(r"(?<![\w/])gradio>=(\d+)\.(\d+)(?:\.(\d+))?(?!\S)", flat)
    assert m, f"gradio has no floor:\n{flat}"
    return tuple(int(g or 0) for g in m.groups())


def test_the_gradio_floor_admits_the_vllm_pins_pillow():
    """vLLM 0.33.0 asks for `pillow>=13.0.0`, and every gradio from 6.31.0 back to 3.37 caps
    `pillow<13`: with a floor below 6.32.0, pip walks back through 215 gradio releases to
    3.36.1, which glq-chat cannot run. gradio 6.32.0 (2026-11-12) is the first 6.x with
    `pillow<14`. Resolved on Python 3.12 with pip's dry run (vllm==0.33.0,
    transformers==5.19.0, gradio>=6.32.0, openai): 212 packages, no backtracking, gradio
    6.32.0 beside pillow 13.0.0."""
    flat = _pip_commands(("core", "vllm", "chat"))
    assert _vllm_pin(flat) >= (0, 33, 0)
    assert _gradio_floor(flat) >= (6, 32, 0), flat


def test_chat_installs_a_gradio_glq_chat_can_use():
    """A bare `gradio` let pip satisfy the request with 3.36.1. glq-chat needs gradio 6 (the
    `chat` extra says why), so the installer asks for the extra's own spec: then a conflict
    moves vLLM or fails, instead of quietly installing a UI that cannot start."""
    import tomllib
    pyproject = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())
    extra = [s for s in pyproject["project"]["optional-dependencies"]["chat"]
             if s.startswith("gradio")]
    assert extra == ["gradio>=6.32.0"], extra
    words = _pip_commands(("core", "chat")).split(" ")
    assert "gradio>=6.32.0" in words and "gradio" not in words, words


def test_the_pin_travels_with_vllm_not_with_the_chat_ui():
    """The clash is between vLLM and transformers. A chat-only install has no server in it,
    so pinning there would constrain a venv that never reads a model config."""
    assert "transformers" not in _pip_commands(("core", "chat"))


def test_nothing_is_installed_when_no_component_asks_for_it():
    assert _pip_commands(("core",)) == ""


def test_quantize_component_installs_the_extra_without_upgrading_glq():
    """`glq[quantize]` names glq itself, so `--upgrade` would replace a --glq-source dev
    install with the PyPI release — the extra must ride a plain install, where an
    already-satisfied glq is left alone and only the missing deps resolve."""
    seen = []
    M._install_python_extras(lambda cmd, **kw: seen.append([str(c) for c in cmd]),
                             Path("/home/u/.glq/venv"), ("core", "quantize"))
    quant = [c for c in seen if any("glq[quantize]" in a for a in c)]
    assert quant, f"no glq[quantize] install in: {seen}"
    assert "--upgrade" not in quant[0], quant[0]


def test_quantize_extra_is_not_installed_by_default():
    assert "glq[quantize]" not in _pip_commands(("core", "vllm", "chat"))


def test_bench_component_installs_the_extra_without_upgrading_glq():
    """`glq-bench`'s quality tasks import `datasets` and `decode_sweep` needs `pandas`, so a
    benchmarking box needs the `bench` extra. Before this component existed the extra was
    declared in pyproject but nothing installed it, so `glq-bench run --tasks aime_2026`
    ended in a bare ModuleNotFoundError on an install.sh-provisioned box. Same no-upgrade
    rule as quantize: the spec names glq itself, so `--upgrade` would clobber a
    --glq-source dev install with the PyPI release."""
    seen = []
    M._install_python_extras(lambda cmd, **kw: seen.append([str(c) for c in cmd]),
                             Path("/home/u/.glq/venv"), ("core", "bench"))
    bench = [c for c in seen if any("glq[bench]" in a for a in c)]
    assert bench, f"no glq[bench] install in: {seen}"
    assert "--upgrade" not in bench[0], bench[0]


def test_bench_extra_is_not_installed_by_default():
    """A serving box should stay light: datasets/pandas/matplotlib are a benchmarking cost."""
    assert "glq[bench]" not in _pip_commands(("core", "vllm", "chat"))


def test_bench_and_quantize_are_independent():
    """Before the bench component, the workaround was to install `quantize` for its
    incidental `datasets`, dragging in boto3/sentencepiece nobody benchmarking needs.
    Each component must pull only its own extra."""
    assert "glq[quantize]" not in _pip_commands(("core", "bench"))
    assert "glq[bench]" not in _pip_commands(("core", "quantize"))


def test_picode_component_fetches_the_gemma4_tool_template():
    """gemma-4's tool template is not in the model checkpoint and not in the vLLM wheel —
    it lives in vLLM's repo examples. Measured on the box: the printed serve command
    referenced a template path that did not exist and vLLM refused to start. The picode
    component now fetches it, TLS-pinned like the installer's only other curl."""
    seen = []
    M._install_picode(lambda cmd, **kw: seen.append(" ".join(map(str, cmd))))
    fetch = [c for c in seen if "tool_chat_template_gemma4.jinja" in c]
    assert fetch, f"no template fetch in: {seen}"
    assert "--proto" in fetch[0] and "=https" in fetch[0] and "--tlsv1.2" in fetch[0]
    assert str(M.GLQ_HOME / "templates") in fetch[0]


def test_a_failed_template_fetch_does_not_abort_the_install():
    """Offline or a moved URL must not kill an install whose chosen model may not even be
    gemma-4 — warn and continue."""
    def run(cmd, **kw):
        if any("tool_chat_template" in str(c) for c in cmd):
            raise RuntimeError("curl: (6) could not resolve host")
    M._install_picode(run)


# ---- CPU-only machines get the vLLM +cpu wheel, not the CUDA one -------------------------

def _hermetic_cpu_release(monkeypatch, host=(2, 39)):
    """Stub the release lookup and the host's glibc. These tests assert argv shape; the live
    GitHub API is rate-limited, and the glibc is whatever machine runs the suite. Returns the
    versions the installer asked the lookup for."""
    from glq.installer import cpu_wheel
    asked = []

    def lookup(version, arch, fetch=None):
        asked.append(version)
        return cpu_wheel.fallback_url(version, arch)
    monkeypatch.setattr(cpu_wheel, "cpu_wheel_url", lookup)
    monkeypatch.setattr(cpu_wheel, "host_glibc", lambda **kw: host)
    return asked


def _pip_commands_cpu(components, monkeypatch):
    _hermetic_cpu_release(monkeypatch)
    seen = []
    M._install_python_extras(lambda cmd, **kw: seen.append([str(c) for c in cmd]),
                             Path("/home/u/.glq/venv"), components, device="cpu")
    return " ".join(" ".join(c) for c in seen)


def test_cpu_install_uses_the_cpu_wheel_and_pytorch_cpu_index(monkeypatch):
    flat = _pip_commands_cpu(("core", "vllm"), monkeypatch)
    assert "+cpu-" in flat and "manylinux_2_" in flat, f"no +cpu wheel URL:\n{flat}"
    assert "download.pytorch.org/whl/cpu" in flat


def test_the_cpu_wheel_is_the_same_vllm_as_the_cuda_pin(monkeypatch):
    """One vLLM on both devices. The CPU path used to take whatever wheel it could find and
    fell back to v0.29.0 for every release from v0.30.0 on, beside a transformers pinned for
    the CUDA path's vLLM."""
    asked = _hermetic_cpu_release(monkeypatch)
    seen = []
    M._install_python_extras(lambda cmd, **kw: seen.append([str(c) for c in cmd]),
                             Path("/home/u/.glq/venv"), ("core", "vllm"), device="cpu")
    pinned = M.VLLM.split("==", 1)[1]
    assert asked == [pinned], asked
    assert f"/v{pinned}/vllm-{pinned}+cpu-" in " ".join(" ".join(c) for c in seen)


def test_a_cpu_install_below_the_wheels_glibc_stops_before_installing(monkeypatch):
    """Ubuntu 22.04 (glibc 2.35) under a manylinux_2_39 wheel: one clear line, and nothing
    downloaded first, rather than pip's "not a supported wheel on this platform"."""
    import pytest
    _hermetic_cpu_release(monkeypatch, host=(2, 35))
    seen = []
    with pytest.raises(SystemExit) as exc:
        M._install_python_extras(lambda cmd, **kw: seen.append(cmd),
                                 Path("/home/u/.glq/venv"), ("core", "vllm", "chat"),
                                 device="cpu")
    assert "glibc 2.35" in str(exc.value) and "glibc 2.39" in str(exc.value), exc.value
    assert seen == []


def test_a_gpu_install_never_checks_glibc(monkeypatch):
    """The CUDA wheel's floor is PyPI's business; this check belongs to the CPU wheel only."""
    from glq.installer import cpu_wheel

    def no_check(**kw):
        raise AssertionError("checked glibc on a GPU install")
    monkeypatch.setattr(cpu_wheel, "host_glibc", no_check)
    _vllm_pin(_pip_commands(("core", "vllm")))


def test_cpu_install_never_names_bare_vllm(monkeypatch):
    """A bare `vllm` spec resolves the CUDA wheel from PyPI — the exact mistake this
    fork exists to prevent."""
    for cmd in _pip_commands_cpu(("core", "vllm"), monkeypatch).split(" "):
        assert cmd != "vllm"


def test_cpu_install_keeps_the_transformers_pin(monkeypatch):
    """The transformers pin is model-bound, not device-bound — it applies equally on CPU."""
    flat = _pip_commands_cpu(("core", "vllm"), monkeypatch)
    assert "transformers==5.25.1" in flat, flat


def test_default_device_argv_is_unchanged():
    """The GPU path must not drift: the pinned `vllm` from PyPI, no wheel URL, no extra
    index."""
    flat = _pip_commands(("core", "vllm"))
    _vllm_pin(flat)
    assert "+cpu" not in flat and "--extra-index-url" not in flat


# ---- the CUDA build toolchain has to match torch's CUDA after vLLM is installed ---------
#
# Measured 2026-10-28, in the distro matrix (ubuntu:24.04 and fedora:43, source mode) and in a
# box venv built by the same install.sh: install.sh pins nvcc/cccl to torch's
# `cuda-toolkit==13.0.3.0`, then this module installs vLLM 0.32.0, whose
# `humming-kernels[cu13]` asks for `nvidia-cuda-nvcc` and `nvidia-cuda-cccl` with no version.
# The venv ends with nvcc and CCCL 13.2.86 beside torch's CUDA 13.0 runtime headers, and
# CCCL's `cuda_toolkit.h` refuses that pair outright:
#
#   error: #error "CUDA compiler and CUDA toolkit headers are incompatible"
#
# on a two-line file that includes <thrust/complex.h>, so every kernel build fails before it
# reaches any GLQ code. A 13.0-matched nvcc compiles the same file.

TOOLKIT = "13.0.3.0"


def _commands(components, version=TOOLKIT, device="cuda"):
    seen = []
    M._install_python_extras(lambda cmd, **kw: seen.append([str(c) for c in cmd]),
                             Path("/home/u/.glq/venv"), components, device=device,
                             toolkit_version=lambda venv: version)
    return seen


def _is_repin(cmd):
    return any(a.startswith("cuda-toolkit[") for a in cmd)


def test_a_cuda_install_repins_the_toolchain_after_vllm():
    seen = _commands(("core", "vllm"))
    assert _is_repin(seen[-1]), f"the toolchain is not re-pinned last: {seen}"
    assert seen[-1][-1] == f"cuda-toolkit[nvcc,cccl]=={TOOLKIT}", seen[-1]
    vllm_at = next(i for i, c in enumerate(seen) if any(a.startswith("vllm==") for a in c))
    assert vllm_at < len(seen) - 1, "the re-pin must come after the vLLM install"


def test_the_repin_follows_every_component_install():
    """quantize and bench are separate pip calls after vLLM's; the last word has to be the
    toolchain's, whatever ran before it."""
    seen = _commands(("core", "vllm", "quantize", "bench"))
    assert _is_repin(seen[-1]), seen
    assert sum(_is_repin(c) for c in seen) == 1, seen


def test_the_repin_uses_the_version_torch_pinned_not_the_newest():
    """The whole point: a bare `cuda-toolkit[nvcc,cccl]` would resolve the newest toolchain,
    which is exactly the mismatch being fixed."""
    seen = _commands(("core", "vllm"), version="13.0.3.0")
    assert seen[-1][-1].endswith("==13.0.3.0"), seen[-1]


def test_no_pinned_toolkit_means_no_repin():
    """A torch that pins no cuda-toolkit (as install.sh already allows) is left alone."""
    assert not any(_is_repin(c) for c in _commands(("core", "vllm"), version=None))


def test_nothing_installed_means_no_repin():
    assert _commands(("core",)) == []


def test_a_cpu_install_never_gets_a_cuda_toolchain(monkeypatch):
    _hermetic_cpu_release(monkeypatch)
    seen = _commands(("core", "vllm"), device="cpu")
    assert not any(_is_repin(c) for c in seen), seen


def test_the_version_is_read_from_the_venv_without_importing_torch():
    """This process may hold a stale torch (see `_self_check`), so the version comes from the
    venv's own interpreter, by package metadata, as install.sh reads it."""
    calls = []

    class Done:
        returncode, stdout, stderr = 0, "13.0.3.0\n", ""

    got = M._torch_cuda_toolkit_version(Path("/home/u/.glq/venv"),
                                        run=lambda cmd, **kw: calls.append(cmd) or Done())
    assert got == "13.0.3.0"
    cmd = " ".join(map(str, calls[0]))
    assert str(Path("/home/u/.glq/venv") / "bin" / "python") in cmd
    assert "importlib.metadata" in cmd and "cuda-toolkit" in cmd
    assert "import torch" not in cmd


def test_an_unreadable_version_is_none_not_an_error():
    class Failed:
        returncode, stdout, stderr = 1, "", "PackageNotFoundError: cuda-toolkit"

    assert M._torch_cuda_toolkit_version(Path("/x"), run=lambda *a, **k: Failed()) is None

    def missing(*a, **k):
        raise FileNotFoundError("/x/bin/python")

    assert M._torch_cuda_toolkit_version(Path("/x"), run=missing) is None


# ---- FlashInfer's precompiled kernels --------------------------------------------------------
#
# Without `flashinfer-cubin` and `flashinfer-jit-cache`, every vLLM start on a fresh install
# warns "FlashInfer's precompiled kernels are missing … Run `vllm download-kernels`" and
# compiles them instead: about 166 s of a 632 s first GLM-5.3 start on an RTX PRO 6000
# (2026-11-05). `vllm download-kernels` installs both wheels at the versions matching the
# installed flashinfer-python and CUDA.

VENV = Path("/home/u/.glq/venv")


def _is_download_kernels(cmd):
    return cmd[-1:] == ["download-kernels"]


def test_a_cuda_install_downloads_flashinfer_kernels_with_the_venvs_vllm():
    seen = _commands(("core", "vllm"))
    got = [c for c in seen if _is_download_kernels(c)]
    assert got == [[str(VENV / "bin" / "vllm"), "download-kernels"]], seen


def test_the_kernel_download_follows_vllm_and_precedes_the_repin():
    """After vLLM, because the command matches the INSTALLED flashinfer-python. Before the
    re-pin, because flashinfer-jit-cache installs with dependencies and the toolchain must
    keep the last word."""
    seen = _commands(("core", "vllm"))
    vllm_at = next(i for i, c in enumerate(seen) if any(a.startswith("vllm==") for a in c))
    dk_at = next(i for i, c in enumerate(seen) if _is_download_kernels(c))
    assert vllm_at < dk_at, seen
    assert _is_repin(seen[-1]), seen


def test_the_kernel_download_runs_once_after_every_component_install():
    seen = _commands(("core", "vllm", "chat", "quantize", "bench"))
    at = [i for i, c in enumerate(seen) if _is_download_kernels(c)]
    assert len(at) == 1, seen
    assert at[0] == len(seen) - 2 and _is_repin(seen[-1]), seen


def test_a_cpu_install_never_downloads_flashinfer_kernels(monkeypatch):
    _hermetic_cpu_release(monkeypatch)
    assert not any(_is_download_kernels(c)
                   for c in _commands(("core", "vllm"), device="cpu"))


def test_no_vllm_means_no_kernel_download():
    assert not any(_is_download_kernels(c)
                   for c in _commands(("core", "chat", "quantize", "bench")))


def test_a_failed_kernel_download_does_not_abort_the_install(capsys):
    """A speed-up, not a requirement: FlashInfer compiles the kernels itself when they are
    missing. A blocked flashinfer.ai must not cost the user their install."""
    seen = []

    def run(cmd, **kw):
        seen.append([str(c) for c in cmd])
        return 1 if _is_download_kernels(seen[-1]) else 0

    M._install_python_extras(run, VENV, ("core", "vllm"), device="cuda",
                             toolkit_version=lambda venv: TOOLKIT)
    assert _is_repin(seen[-1]), "the install stopped at the failed kernel download"
    out = capsys.readouterr().out
    assert "download-kernels" in out and "compile" in out, out


def test_a_missing_vllm_does_not_crash_the_kernel_download(capsys):
    """When the vLLM install above failed, there is no `<venv>/bin/vllm`, and running it
    raises instead of returning a code. Measured in the distro matrix on fedora:45
    (2026-11-12): the venv landed on Python 3.15, vLLM (`requires_python <3.15`) did not
    install, and the installer died on `FileNotFoundError: .../venv/bin/vllm` before the
    toolchain re-pin. The download is a speed-up, so this is the same note as any failure."""
    seen = []

    def run(cmd, **kw):
        seen.append([str(c) for c in cmd])
        if _is_download_kernels(seen[-1]):
            raise FileNotFoundError(2, "No such file or directory", seen[-1][0])
        return 0

    M._install_python_extras(run, VENV, ("core", "vllm"), device="cuda",
                             toolkit_version=lambda venv: TOOLKIT)
    assert _is_repin(seen[-1]), "the install stopped at the missing vllm binary"
    out = capsys.readouterr().out
    assert "download-kernels" in out and "compile" in out, out


def _picode_commands(monkeypatch, home) -> list[str]:
    """The commands `_install_picode` would run, with HOME pinned.

    HOME decides the branch: the nvm bootstrap runs only when `~/.nvm/nvm.sh` is missing.
    Leaving that to the host makes the bootstrap assertions vacuous wherever nvm is already
    installed — which is every GitHub runner, and is how these went green locally and red
    on CI. Both branches are now chosen on purpose.
    """
    monkeypatch.setenv("HOME", str(home))
    seen: list[str] = []
    M._install_picode(lambda cmd, **kw: seen.append(" ".join(map(str, cmd))))
    return seen


def test_the_nvm_bootstrap_cannot_block_on_a_git_credential_prompt(monkeypatch, tmp_path):
    """nvm's installer git-clones from github.com, and git asks for a username whenever
    GitHub refuses the request (403/404 — commonly unauthenticated rate-limiting from a
    shared cloud IP). Reported from a real install: the installer sat at
    `Username for 'https://github.com':` waiting for input a piped `curl | bash` may never
    be able to supply. No GitHub account is needed here, so failing fast with git's own
    error beats hanging forever."""
    seen = _picode_commands(monkeypatch, tmp_path)
    nvm = [c for c in seen if "nvm-sh/nvm" in c]
    assert nvm, f"no nvm bootstrap in: {seen}"
    assert "GIT_TERMINAL_PROMPT=0" in nvm[0], nvm[0]


def test_the_nvm_bootstrap_does_not_use_git(monkeypatch, tmp_path):
    """Diagnosed on a cloud box: git sends `User-Agent: git/2.43.0` and GitHub replies
    `HTTP 401 www-authenticate: Basic realm="GitHub"`, while curl to the same endpoint
    gets 200 — GitHub challenges unauthenticated *git* operations from some IP ranges, so
    the clone hung on a username prompt. METHOD=script fetches nvm.sh over HTTPS instead;
    verified live, after which pi installed and `glq-setup --verify` went fully green."""
    seen = _picode_commands(monkeypatch, tmp_path)
    nvm = [c for c in seen if "nvm-sh/nvm" in c]
    assert nvm and "METHOD=script" in nvm[0], nvm


def test_an_existing_nvm_is_left_alone(monkeypatch, tmp_path):
    """The other branch, and the reason the two above need a pinned HOME: a machine that
    already has nvm must not have it reinstalled — but pi still has to be installed."""
    (tmp_path / ".nvm").mkdir()
    (tmp_path / ".nvm" / "nvm.sh").write_text("# already here\n")
    seen = _picode_commands(monkeypatch, tmp_path)
    assert not [c for c in seen if "nvm-sh/nvm" in c], f"nvm reinstalled over an existing one: {seen}"
    assert [c for c in seen if "pi-coding-agent" in c], f"pi was never installed: {seen}"


def test_pi_is_installed_without_running_dependency_scripts():
    """The package has no install hooks of its own (all its scripts are build-time) and a
    plain-JS bin, so --ignore-scripts costs nothing and keeps transitive postinstalls from
    running arbitrary code."""
    seen = []
    M._install_picode(lambda cmd, **kw: seen.append(" ".join(map(str, cmd))))
    npm = [c for c in seen if "pi-coding-agent" in c]
    assert npm and "--ignore-scripts" in npm[0], npm


# ---- the switchyard component: Rust's cargo builds switchyard-server --------------------------

from glq import switchyard as SY  # noqa: E402


def _switchyard_commands(monkeypatch, home, *, rustc=(1, 97, 0), cargo_home=False,
                         rustup=True, system_cargo=False, cargo_rc=0):
    """The commands `_install_switchyard` would run, with HOME, CARGO_HOME and PATH pinned.

    `cargo_home` puts a cargo in ~/.cargo/bin (with rustup beside it when `rustup`);
    `system_cargo` puts one in a distro-style bin dir found on PATH instead, with no rustup.
    Both live under `home`: which branch runs must not depend on what the machine running
    pytest has in /usr/bin. `rustc` is what that cargo's rustc reports (None: unreadable)."""
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CARGO_HOME", raising=False)

    def _bin(d, exes):
        d.mkdir(parents=True, exist_ok=True)
        for exe in exes:
            (d / exe).write_text("#!/bin/sh\n")
            (d / exe).chmod(0o755)
        return d

    if cargo_home:
        _bin(home / ".cargo" / "bin", ("cargo", "rustc") + (("rustup",) if rustup else ()))
    found = (str(_bin(home / "usr" / "bin", ("cargo", "rustc")) / "cargo")
             if system_cargo else None)
    seen: list[str] = []

    def run(cmd, **kw):
        seen.append(" ".join(map(str, cmd)))
        return cargo_rc if " install " in seen[-1] and "switchyard-server" in seen[-1] else 0

    M._install_switchyard(run, rustc_version=lambda _rustc: rustc,
                          which=lambda exe: found if exe == "cargo" else None)
    return seen


def _bootstraps(seen):
    return [c for c in seen if "sh.rustup.rs" in c]


def _cargo_installs(seen):
    return [c for c in seen if " install " in c and "switchyard-server" in c]


def test_no_rust_bootstraps_rustup_then_builds_the_pinned_release(monkeypatch, tmp_path):
    seen = _switchyard_commands(monkeypatch, tmp_path)
    boot = _bootstraps(seen)
    assert len(boot) == 1, seen
    # pinned transport, no prompt, and no edits to the user's shell start-up files
    for flag in ("--proto '=https'", "--tlsv1.2", "-y", "--no-modify-path", "--profile minimal"):
        assert flag in boot[0], (flag, boot[0])
    build = _cargo_installs(seen)
    assert seen.index(boot[0]) < seen.index(build[0])
    assert build == [f"{tmp_path}/.cargo/bin/cargo install --locked switchyard-server "
                     f"--version {SY.SWITCHYARD_VERSION}"]


def test_an_installed_rustup_rust_is_used_as_it_is(monkeypatch, tmp_path):
    seen = _switchyard_commands(monkeypatch, tmp_path, cargo_home=True)
    assert not _bootstraps(seen)
    assert not [c for c in seen if "toolchain install" in c]
    assert _cargo_installs(seen) == [f"{tmp_path}/.cargo/bin/cargo install --locked "
                                     f"switchyard-server --version {SY.SWITCHYARD_VERSION}"]


def test_an_old_rustup_rust_gets_the_current_stable_for_this_build(monkeypatch, tmp_path):
    """Switchyard 0.4.0 needs Rust 1.96.1. The user's default toolchain is left as it is; the
    build alone uses `+stable`."""
    seen = _switchyard_commands(monkeypatch, tmp_path, cargo_home=True, rustc=(1, 90, 0))
    assert f"{tmp_path}/.cargo/bin/rustup toolchain install stable --profile minimal" in seen
    assert not [c for c in seen if "rustup default" in c]
    assert _cargo_installs(seen) == [f"{tmp_path}/.cargo/bin/cargo +stable install --locked "
                                     f"switchyard-server --version {SY.SWITCHYARD_VERSION}"]


def test_a_new_enough_system_cargo_is_used(monkeypatch, tmp_path):
    seen = _switchyard_commands(monkeypatch, tmp_path, system_cargo=True)
    assert not _bootstraps(seen)
    assert _cargo_installs(seen) == [f"{tmp_path}/usr/bin/cargo install --locked "
                                     f"switchyard-server --version {SY.SWITCHYARD_VERSION}"]


def test_an_old_system_cargo_without_rustup_gets_rustup_beside_it(monkeypatch, tmp_path):
    """A distro's cargo cannot be moved to a newer Rust by us; rustup goes into ~/.cargo, and
    the build uses that."""
    seen = _switchyard_commands(monkeypatch, tmp_path, system_cargo=True, rustc=(1, 85, 0))
    assert len(_bootstraps(seen)) == 1
    assert _cargo_installs(seen)[0].startswith(f"{tmp_path}/.cargo/bin/cargo install")


def test_the_build_command_is_the_one_glq_code_prints(monkeypatch, tmp_path):
    """glq-code's refusal tells the user to run `switchyard.CARGO_INSTALL`; the installer runs
    the same build."""
    seen = _switchyard_commands(monkeypatch, tmp_path, cargo_home=True)
    assert _cargo_installs(seen)[0].endswith(SY.CARGO_INSTALL.removeprefix("cargo "))


def test_a_failed_build_is_reported_not_raised(monkeypatch, tmp_path, capsys):
    """The self-check's switchyard row is what fails the install; this says why first."""
    _switchyard_commands(monkeypatch, tmp_path, cargo_home=True, cargo_rc=101)
    out = capsys.readouterr().out
    assert "linker" in out and SY.CARGO_INSTALL in out, out


# ---- uv: when install.sh put it in the venv, it does the installs ---------------------------
#
# Everything above runs against a venv path that does not exist, so it has no uv and every
# command is pip's: those tests are also the guard that the pip commands did not drift. The
# rules for the uv form live in tests/test_installer_pipcmd.py; these check the call sites.

def _uv_venv(monkeypatch, tmp_path) -> Path:
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    for exe in ("python", "pip", "uv", "vllm"):
        (venv / "bin" / exe).write_text("#!/bin/sh\n")
        (venv / "bin" / exe).chmod(0o755)
    monkeypatch.delenv("GLQ_USE_UV", raising=False)
    for var in [v for v in os.environ if v.startswith("PIP_")]:
        monkeypatch.delenv(var)
    monkeypatch.setenv("PIP_CONFIG_FILE", os.devnull)
    return venv


def _uv_commands(monkeypatch, tmp_path, components, device="cuda", kernels_plan=None):
    venv = _uv_venv(monkeypatch, tmp_path)
    seen = []
    M._install_python_extras(lambda cmd, **kw: seen.append([str(c) for c in cmd]),
                             venv, components, device=device,
                             toolkit_version=lambda v: TOOLKIT,
                             kernels_plan=kernels_plan or (lambda v: None))
    return venv, seen


#: What `vllm download-kernels --dry-run` prints, cut to its two install lines (the full
#: capture is in tests/test_installer_pipcmd.py).
KERNEL_PLAN = (
    "Command: /v/bin/python -m pip install --upgrade --no-deps --index-url "
    "https://flashinfer.ai/whl flashinfer-cubin==0.7.3\n"
    "Command: /v/bin/python -m pip install --upgrade --index-url "
    "https://flashinfer.ai/whl/cu130 flashinfer-jit-cache==0.7.3+cu130\n")


def _is_kernel_wheel(cmd):
    return any(a.startswith("flashinfer-") for a in cmd)


def test_with_uv_in_the_venv_every_install_goes_through_it(monkeypatch, tmp_path):
    venv, seen = _uv_commands(monkeypatch, tmp_path,
                              ("core", "vllm", "chat", "quantize", "bench"))
    installs = [c for c in seen if not _is_download_kernels(c)]
    assert len(installs) == 4, seen          # serving + chat, quantize, bench, the re-pin
    for cmd in installs:
        assert cmd[:6] == [str(venv / "bin" / "uv"), "pip", "install", "--python",
                           str(venv / "bin" / "python"), "--compile-bytecode"], cmd


def test_with_uv_only_the_named_packages_may_move(monkeypatch, tmp_path):
    _, seen = _uv_commands(monkeypatch, tmp_path, ("core", "vllm", "chat"))
    serving = next(c for c in seen if any(a.startswith("vllm==") for a in c))
    assert "--upgrade" not in serving, serving
    named = [serving[i + 1] for i, a in enumerate(serving) if a == "--upgrade-package"]
    assert named == ["vllm", "transformers", "gradio", "openai"], serving


def test_with_uv_the_extras_still_carry_no_upgrade_of_any_kind(monkeypatch, tmp_path):
    """The same reason as the pip form: the spec names glq, and letting it move would replace
    a --glq-source install with the PyPI release."""
    _, seen = _uv_commands(monkeypatch, tmp_path, ("core", "quantize", "bench"))
    for extra in ("glq[quantize]", "glq[bench]"):
        cmd = next(c for c in seen if extra in c)
        assert "--upgrade" not in cmd and "--upgrade-package" not in cmd, cmd


def test_with_uv_flashinfers_kernel_wheels_install_through_uv_before_the_repin(
        monkeypatch, tmp_path):
    """vLLM's plan, uv's installs: the two kernel wheels FlashInfer would have fetched through
    pip come through uv, still ahead of the toolchain re-pin, which keeps the last word."""
    venv, seen = _uv_commands(monkeypatch, tmp_path, ("core", "vllm"),
                              kernels_plan=lambda v: KERNEL_PLAN)
    assert not any(_is_download_kernels(c) for c in seen), seen
    cubin, jit = seen[-3], seen[-2]
    for cmd in (cubin, jit):
        assert cmd[:2] == [str(venv / "bin" / "uv"), "pip"], cmd
    assert cubin[-3:] == ["--no-deps", "--index-url", "https://flashinfer.ai/whl"], cubin
    assert "flashinfer-jit-cache==0.7.3+cu130" in jit, jit
    assert _is_repin(seen[-1]) and seen[-1][-1] == f"cuda-toolkit[nvcc,cccl]=={TOOLKIT}"
    named = [seen[-1][i + 1] for i, a in enumerate(seen[-1]) if a == "--upgrade-package"]
    assert named == ["cuda-toolkit"], seen[-1]


def test_with_uv_an_unreadable_kernel_plan_runs_vllms_own_command(monkeypatch, tmp_path,
                                                                  capsys):
    venv, seen = _uv_commands(monkeypatch, tmp_path, ("core", "vllm"),
                              kernels_plan=lambda v: None)
    assert seen[-2] == [str(venv / "bin" / "vllm"), "download-kernels"], seen
    assert not any(_is_kernel_wheel(c) for c in seen), seen
    assert "through pip" in capsys.readouterr().out


def test_with_uv_a_failed_kernel_wheel_hands_over_to_vllms_own_command(monkeypatch, tmp_path):
    """A uv failure stops the uv installs and gives vLLM's pip-based command one try, rather
    than leaving the kernels to compile on the first start."""
    venv = _uv_venv(monkeypatch, tmp_path)
    seen = []

    def run(cmd, **kw):
        seen.append([str(c) for c in cmd])
        return 1 if _is_kernel_wheel(seen[-1]) else 0

    M._install_python_extras(run, venv, ("core", "vllm"), toolkit_version=lambda v: TOOLKIT,
                             kernels_plan=lambda v: KERNEL_PLAN)
    assert [c for c in seen if _is_kernel_wheel(c)] == [seen[-3]], seen   # cubin, then stop
    assert seen[-2] == [str(venv / "bin" / "vllm"), "download-kernels"], seen
    assert _is_repin(seen[-1]), seen


def test_with_pip_the_kernel_plan_is_never_asked_for(monkeypatch, tmp_path):
    venv = _uv_venv(monkeypatch, tmp_path)
    monkeypatch.setenv("GLQ_USE_UV", "0")
    seen = []

    def no_plan(v):
        raise AssertionError("asked vLLM for a kernel plan on the pip path")

    M._install_python_extras(lambda cmd, **kw: seen.append([str(c) for c in cmd]),
                             venv, ("core", "vllm"), toolkit_version=lambda v: TOOLKIT,
                             kernels_plan=no_plan)
    assert seen[-2] == [str(venv / "bin" / "vllm"), "download-kernels"], seen


def test_vllms_kernel_download_runs_without_glqs_vllm_plugin(tmp_path):
    """`vllm download-kernels` loads vLLM's plugins, and glq's builds the CUDA extension when
    it loads. At that point the vLLM install has moved nvcc past torch's CUDA headers (the
    re-pin comes after), so the build fails: 17-25 s and three `FAILED: glq_*.cuda.o` lines in
    every install log, pip and uv alike (measured 2026-12-07). Fetching wheels needs no
    plugin, and an empty VLLM_PLUGINS loads none."""
    calls = []
    M._install_python_extras(lambda cmd, **kw: calls.append(([str(c) for c in cmd], kw)),
                             tmp_path / "venv", ("core", "vllm"),
                             toolkit_version=lambda v: TOOLKIT)
    (_, kw), = [c for c in calls if _is_download_kernels(c[0])]
    assert kw["env"]["VLLM_PLUGINS"] == "", kw
    assert kw["env"]["PATH"] == os.environ["PATH"], "the rest of the environment is kept"


def test_the_kernel_plan_is_read_without_glqs_vllm_plugin(tmp_path):
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "vllm").write_text("#!/bin/sh\n")
    seen = {}

    class Done:
        returncode, stdout = 0, "Command: …"

    def run(cmd, **kw):
        seen.update(kw, cmd=[str(c) for c in cmd])
        return Done

    assert M._kernel_install_plan(venv, run=run) == "Command: …"
    assert seen["cmd"][-2:] == ["download-kernels", "--dry-run"], seen
    assert seen["env"]["VLLM_PLUGINS"] == "", seen


def test_a_dry_run_reads_no_kernel_plan(monkeypatch, tmp_path, capsys):
    """`--dry-run` changes nothing and runs nothing: not even vLLM's own dry run."""
    venv = _uv_venv(monkeypatch, tmp_path)

    def no_plan(v):
        raise AssertionError("ran vllm download-kernels --dry-run under --dry-run")

    M._install_python_extras(M.Runner(dry_run=True), venv, ("core", "vllm"),
                             toolkit_version=lambda v: TOOLKIT, kernels_plan=no_plan)
    assert "download-kernels" in capsys.readouterr().out


def test_with_uv_the_cpu_wheel_resolves_across_both_indexes(monkeypatch, tmp_path):
    _hermetic_cpu_release(monkeypatch)
    _, seen = _uv_commands(monkeypatch, tmp_path, ("core", "vllm"), device="cpu")
    cmd = next(c for c in seen if "--extra-index-url" in c)
    assert cmd[cmd.index("--index-strategy") + 1] == "unsafe-best-match", cmd
    _, cuda = _uv_commands(monkeypatch, tmp_path / "c", ("core", "vllm"))
    assert not any("--index-strategy" in c for c in cuda), cuda


def test_glq_use_uv_0_keeps_pip_with_uv_present(monkeypatch, tmp_path):
    venv = _uv_venv(monkeypatch, tmp_path)
    monkeypatch.setenv("GLQ_USE_UV", "0")
    seen = []
    M._install_python_extras(lambda cmd, **kw: seen.append([str(c) for c in cmd]),
                             venv, ("core", "quantize"))
    assert seen == [[str(venv / "bin" / "pip"), "install", "glq[quantize]"]], seen


def test_a_pip_mirror_keeps_pip_and_the_installer_says_why(monkeypatch, tmp_path, capsys):
    venv = _uv_venv(monkeypatch, tmp_path)
    monkeypatch.setenv("PIP_INDEX_URL", "https://mirror.example/simple")
    seen = []
    M._install_python_extras(lambda cmd, **kw: seen.append([str(c) for c in cmd]),
                             venv, ("core", "quantize"))
    assert seen == [[str(venv / "bin" / "pip"), "install", "glq[quantize]"]], seen
    out = capsys.readouterr().out
    assert "PIP_INDEX_URL" in out and "pip" in out, out


def test_open_webui_installs_into_its_own_venv_with_the_main_venvs_uv(monkeypatch, tmp_path):
    venv = _uv_venv(monkeypatch, tmp_path)
    monkeypatch.setattr(M, "GLQ_HOME", tmp_path / "home")
    monkeypatch.setattr(M.sys, "version_info", (3, 12, 0))
    seen = []
    M._install_open_webui(lambda cmd, **kw: seen.append([str(c) for c in cmd]), venv)
    webui = tmp_path / "home" / "venv-webui"
    install = seen[-1]
    assert install[0] == str(venv / "bin" / "uv"), install
    assert install[install.index("--python") + 1] == str(webui / "bin" / "python"), install
    assert install[-1] == "open-webui", install
