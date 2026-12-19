"""Second stage of the GLQ installer — everything after the venv exists.

`install.sh` creates the venv and `pip install glq`s into it, then hands over here. Keeping
the logic in Python rather than bash is what makes it testable: see `tests/test_installer_*`.

Run directly with `glq-setup` to re-run the wizard against an existing install.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from glq import kv_compression as kv_env

from . import configure, discovery, hardware, pipcmd, prompt, verify
from .recommend import per_command_picks, rank

GLQ_HOME = Path(os.environ.get("GLQ_HOME", Path.home() / ".glq"))
DEFAULT_PORT = 8000


def _venv_bin(venv: Path, exe: str) -> Path:
    return venv / ("Scripts" if os.name == "nt" else "bin") / exe


class Runner:
    """Runs commands, or prints them under --dry-run."""

    def __init__(self, dry_run: bool):
        self.dry_run = dry_run

    def __call__(self, cmd, **kw) -> int:
        printable = " ".join(shlex.quote(str(c)) for c in cmd)
        if self.dry_run:
            print(f"  [dry-run] {printable}")
            return 0
        print(f"  $ {printable}")
        return subprocess.call([str(c) for c in cmd], **kw)


#: Pinned exactly, because vLLM declares only `transformers>=5.5.3` and leaving the choice
#: to pip's resolver has broken serving twice — once by resolving too new, once by being
#: capped too old.
#:
#: The previous `>=5.13.1,<5.15` ceiling existed for vLLM 0.27.1, which read the global
#: `config.head_dim` while building its ModelConfig and hit
#: AmbiguousGlobalPerLayerAttributeError once 5.15.0 moved gemma-4 to a per-layer config.
#: Its comment named its own expiry: lift it when vLLM builds gemma-4 from per-layer
#: configs. vLLM 0.29 does, and the installer then pinned no vLLM version at all — both the
#: CUDA and CPU paths resolved the newest — so the ceiling had stopped protecting anyone.
#:
#: It had started doing harm instead: `qwen4_exp` (Qwen3.8-Flash-Next) landed in 5.16.0, so
#: under the old ceiling install.sh produced an environment that could not load the model at
#: all, failing with "Transformers does not recognize this architecture".
#:
#: 5.17.0 was the version measured on vLLM 0.29.0 / RTX PRO 6000: gemma-4 E2B/12B/26B-GLQ,
#: Qwen3.5 and SmolLM3-GLQ all served, and gemma-4 E2B, Qwen3.5 and Qwen4Exp all quantized.
#: 5.19.0 replaced it with the vLLM 0.32.0 pin (`transformers>=5.16.1,<5.20.0`), because
#: Nemotron-3.5-Super-VL needs 5.18+ for its native `nemotron_h_omni` config: on 5.17.0 every
#: Super-VL serve needed a 5.19.0 overlay, which is how it was measured (glq 0.8.33, vLLM
#: 0.32.0, `benchmarks/supervl3_spec_24gb/`). 5.19.0 stayed through vLLM 0.33.0 (`<5.21.0`).
#:
#: 5.22.2 (2026-11-06) was the newest release inside vLLM 0.34.0's
#: `transformers>=5.16.1,<5.23.0`. 5.25.1 (2026-12-02) is the version vLLM 0.35.0's CI runs,
#: inside its `<5.26.0`, and the one glq's NemotronH support is validated on
#: (`fused_experts._TF_TESTED`). 5.25.0 renamed the `past_key_values` argument to `cache` in
#: 529 model files and in `generate` (the old name warns until 5.40); glq passes the cache
#: under whichever name the model takes (`cuda_graph.cache_kwarg`). An exact pin rather than a
#: floor: "resolve the newest" is the documented failure mode above, so this needs bumping
#: deliberately, with the serving gate re-run, rather than drifting on its own.
GEMMA4_TRANSFORMERS = "transformers==5.25.1"

#: Pinned exactly for the same reason. vLLM 0.33.0 (2026-11-02) raised its floor to
#: `pillow>=13.0.0`, and every gradio from 6.31.0 back to 3.37 caps `pillow<13`. With a bare
#: `vllm` beside `gradio` in one resolve, pip walked 215 gradio releases looking for one
#: without the cap and settled on 3.36.1, which glq-chat cannot run. That held the pin at
#: 0.32.0 until gradio 6.32.0 (2026-11-12), the first gradio 6 with `pillow<14`.
#:
#: 0.34.0 (2026-11-16) keeps `pillow>=13.0.0` and `torch==2.14.0`, and moves to
#: `flashinfer-python==0.7.3` and `transformers>=5.16.1,<5.23.0`; it still pulls
#: `humming-kernels[cu13]==0.1.19` (see the toolchain repin below). glq 0.8.34's Super-VL
#: DSpark results were measured on 0.32.0, releases 0.8.35-0.8.40 shipped on 0.33.0 and
#: 0.8.41 on 0.34.0.
#:
#: 0.35.0 (2026-12-08) keeps `torch==2.14.0` and `pillow>=13.0.0`, and moves to
#: `flashinfer-python==0.7.6.post1`, `humming-kernels[cu13]==0.1.20` and
#: `transformers>=5.16.1,<5.26.0`. torch staying at 2.14.0 keeps its CUDA at 13.0, so the
#: toolchain repin below is unchanged. All four declare `requires_python <3.15`, which
#: install.sh enforces.
#:
#: The CPU path installs this same release's `+cpu` GitHub-release wheel (`cpu_wheel.py`).
#: Moving the pin moves both, so check `cpu_wheel.FALLBACK_MANYLINUX` against the new
#: release's CPU asset names, and install.sh's `CPU_GLIBC_MIN` against that tag.
VLLM = "vllm==0.35.0"

#: The `chat` extra's own spec in pyproject.toml. A bare `gradio` is what let pip settle on
#: 3.36.1 above; with the floor, a conflict has to move vLLM or fail. 6.32.0 rather than 6:
#: below it every gradio 6 caps pillow under the `pillow>=13.0.0` floor vLLM 0.33.0 set.
GRADIO = "gradio>=6.32.0"

# Template constants live in glq.tooling — the single source both this installer and
# glq-code read, so the family knowledge cannot drift again.
from glq.tooling import (GEMMA4_TOOL_TEMPLATE,  # noqa: E402
                         GEMMA4_TOOL_TEMPLATE_URL, correctness_serve_args,
                         role_serve_args)


def _torch_cuda_toolkit_version(venv: Path, run=None) -> str | None:
    """The `cuda-toolkit` version torch pinned in `venv`, or None if it pinned none.

    Read by the venv's own interpreter, from package metadata, exactly as install.sh reads
    it: this process may be holding a different torch than the one on disk (see
    `_self_check`), and importing torch to ask would be both slow and wrong.
    """
    cmd = [str(_venv_bin(venv, "python")), "-c",
           "import importlib.metadata as m; print(m.version('cuda-toolkit'))"]
    runner = run or subprocess.run
    try:
        proc = runner(cmd, capture_output=True, text=True)
    except Exception:                                             # noqa: BLE001
        return None
    ver = (proc.stdout or "").strip()
    return ver if proc.returncode == 0 and ver else None


def _without_vllm_plugins() -> dict:
    """This environment, with vLLM told to load no plugins (an empty `VLLM_PLUGINS`).

    For `vllm download-kernels`, which only fetches wheels. vLLM loads plugins in every CLI
    command, and glq's builds its CUDA extension as it loads. During an install that build
    cannot work: the vLLM install has just moved nvcc past torch's CUDA headers, and the
    re-pin comes after the kernel download. It failed every time, 17-25 s and three
    `FAILED: glq_*.cuda.o` lines in each install log (measured 2026-12-07).
    """
    return {**os.environ, "VLLM_PLUGINS": ""}


def _kernel_install_plan(venv: Path, run=None) -> str | None:
    """What `vllm download-kernels` would install, as its `--dry-run` prints it, or None.

    vLLM picks FlashInfer's command, and FlashInfer the wheels, their index and the CUDA
    label. This only reads that plan, so that the installs in it can go through uv
    (`pipcmd.flashinfer_uv_installs`); left alone, FlashInfer runs them through pip.
    """
    vllm = _venv_bin(venv, "vllm")
    if not vllm.exists():
        return None
    cmd = [str(vllm), "download-kernels", "--dry-run"]
    print(f"  $ {shlex.join(cmd)}")
    runner = run or subprocess.run
    try:
        proc = runner(cmd, capture_output=True, text=True, timeout=600,
                      env=_without_vllm_plugins())
    except Exception:                                             # noqa: BLE001
        return None
    return proc.stdout if proc.returncode == 0 else None


def _install_python_extras(run: Runner, venv: Path, components, device: str = "cuda",
                           toolkit_version=None, kernels_plan=None) -> None:
    # uv when install.sh put it in the venv, pip otherwise; `pipcmd` holds the rules for
    # each. A pip setting uv would not read is the one choice worth a line here: install.sh
    # says why for its own choice, but a plain `glq-setup` run has no install.sh before it.
    with_uv, why_pip = pipcmd.use_uv(venv)
    said = False

    def install(specs, upgrade=False, extra_args=()):
        nonlocal said
        if why_pip and not said:
            print(f"\n== installing with pip: {why_pip}")
            said = True
        return run(pipcmd.install_cmd(venv, specs, upgrade=upgrade, extra_args=extra_args))

    wanted = []
    extra_pip_args = []
    installed = False
    if "vllm" in components:
        if device == "cpu":
            # vLLM's CPU backend is a GitHub-release wheel (`+cpu`), not on PyPI — a bare
            # `vllm` spec would resolve the CUDA build. It comes from the same release as the
            # CUDA pin, so the transformers pin matches it on both devices.
            import platform

            from . import cpu_wheel
            arch = cpu_wheel.wheel_arch()
            if arch is None:
                raise SystemExit(
                    f"vLLM ships no CPU wheel for this architecture "
                    f"({platform.machine()}); CPU serving needs x86_64 or aarch64.")
            version = VLLM.split("==", 1)[1]
            url = cpu_wheel.cpu_wheel_url(version, arch)
            # Before anything is installed: below the wheel's glibc floor, pip would refuse
            # it only after the rest of the resolve, with "not a supported wheel".
            why = cpu_wheel.glibc_refusal(url, version)
            if why:
                raise SystemExit(why)
            wanted += cpu_wheel.cpu_install_args(url)[:1] + [GEMMA4_TRANSFORMERS]
            extra_pip_args = cpu_wheel.cpu_install_args(url)[1:]
        else:
            wanted += [VLLM, GEMMA4_TRANSFORMERS]
    if "chat" in components:
        wanted += [GRADIO, "openai"]
    if wanted:
        print(f"\n== installing: {', '.join(wanted)}")
        install(wanted, upgrade=True, extra_args=extra_pip_args)
        installed = True
    if "quantize" in components:
        # Deliberately a separate command with NO --upgrade: `glq[quantize]` names glq
        # itself, and --upgrade would replace a --glq-source dev install with the PyPI
        # release. Plain install leaves an already-satisfied glq alone and resolves only
        # the extra's missing deps (pyproject stays the single source of truth for them).
        print("\n== installing: glq[quantize]")
        install(["glq[quantize]"])
        installed = True
    if "bench" in components:
        # `glq-bench`'s quality tasks need `datasets` to fetch MMLU-Pro / AIME, and
        # `decode_sweep` needs `pandas` — which vLLM's sweep tool imports only at the very
        # END, when writing summary.csv, so a missing pandas discards the whole measurement
        # after it has already run. Without this branch there was no supported way to
        # provision a benchmarking box: the `bench` extra existed in pyproject but nothing
        # installed it, so `glq-bench run --tasks aime_2026` ended in a bare
        # ModuleNotFoundError, and the workaround was to over-install `quantize` for its
        # incidental `datasets` (dragging in boto3/sentencepiece nobody benchmarking needs).
        # Same NO --upgrade reasoning as above: the spec names glq itself.
        print("\n== installing: glq[bench]")
        install(["glq[bench]"])
        installed = True
    if "vllm" in components and device != "cpu":
        # FlashInfer's precompiled kernels. Without `flashinfer-cubin` and
        # `flashinfer-jit-cache`, every vLLM start warns "FlashInfer's precompiled kernels are
        # missing … Run `vllm download-kernels`" and compiles them instead: about 166 s of a
        # 632 s first GLM-5.3 start on an RTX PRO 6000 (2026-11-05). vLLM's own command picks
        # the wheels matching the INSTALLED flashinfer-python and CUDA, so it runs after every
        # install above. Before the re-pin below, because it installs flashinfer-jit-cache
        # with its dependencies, and the toolchain must keep the last word.
        #
        # A speed-up, not a requirement: FlashInfer compiles what is missing on its own, so a
        # failure here (say, flashinfer.ai unreachable) is a note, never a failed install.
        # That includes no `vllm` at all: when its install above failed, running it raises
        # rather than returning a code (measured on fedora:45, whose Python 3.15 vLLM
        # refuses), and the self-check below is what reports the missing server.
        #
        # Under uv, vLLM's command still installs through pip: FlashInfer's installer uses uv
        # only in a venv uv created, and install.sh's is made by `python -m venv`. That left
        # 1.76 GB of flashinfer-cubin and the seven jit-cache wheels on pip, one file at a
        # time: 125 s, where every install before it (glq and torch, vLLM, the extras) took
        # about 50 s together through uv (cold cache, 2026-12-07). So under uv the installer
        # reads vLLM's plan from its `--dry-run` and runs the same installs through uv.
        # vLLM's own command stays the fallback, for a plan it cannot read and for a uv
        # install that fails.
        print("\n== FlashInfer's precompiled kernels (vllm download-kernels)")
        uv_cmds, failed = None, 0
        if with_uv and not getattr(run, "dry_run", False):
            plan = (kernels_plan or _kernel_install_plan)(venv)
            uv_cmds = pipcmd.flashinfer_uv_installs(venv, plan) if plan else None
            if uv_cmds is None:
                print("   could not read vLLM's kernel plan; installing the kernels through "
                      "pip, as vLLM does")
        for cmd in uv_cmds or ():
            try:
                failed = run(cmd)
            except OSError as exc:
                failed = exc
            if failed:
                print("   note: installing the kernel wheels with uv failed; trying vLLM's "
                      "own command (pip)")
                break
        if not uv_cmds or failed:
            try:
                failed = run([_venv_bin(venv, "vllm"), "download-kernels"],
                             env=_without_vllm_plugins())
            except OSError as exc:
                failed = exc
            if failed:
                print("   note: `vllm download-kernels` failed; vLLM compiles these kernels "
                      "on its first start instead (a few minutes, once)")
    if installed and device != "cpu":
        # Last, after every install above: they can move the CUDA build toolchain, and the
        # kernels need it to match torch's CUDA. install.sh pins nvcc and the CCCL headers to
        # torch's `cuda-toolkit` before handing over, and then the vLLM install undoes it —
        # vLLM 0.32.0 requires `humming-kernels[cu13]` (0.33.0 still pulls humming-kernels,
        # 0.1.19 in the 2026-11-12 resolve; 0.34.0 pins `humming-kernels[cu13]==0.1.19`,
        # 0.35.0 `==0.1.20`), which asks for `nvidia-cuda-nvcc` and `nvidia-cuda-cccl` with
        # no version.
        # Measured 2026-10-28: nvcc and CCCL 13.2.86 beside torch's CUDA 13.0 runtime
        # headers, which CCCL's `cuda_toolkit.h` refuses ("CUDA compiler and CUDA toolkit
        # headers are incompatible") on any file that includes torch, so no kernel could
        # build. The CPU path installs no toolchain.
        ver = (toolkit_version or _torch_cuda_toolkit_version)(venv)
        if ver:
            print(f"\n== re-pinning the CUDA build toolchain to torch's cuda-toolkit {ver}")
            install([f"cuda-toolkit[nvcc,cccl]=={ver}"], upgrade=True)
        else:
            print("\n== torch pinned no cuda-toolkit here; leaving the CUDA build "
                  "toolchain as it is")


def _self_check(venv: Path, components, device: str | None,
                run=None) -> tuple[int, str]:
    """Run the post-install self-check in a FRESH interpreter, and return (rc, output).

    It cannot run in this process. pip has just installed vLLM into this venv, and vLLM
    pins torch: measured on a fresh box, glq's own install pulls torch 2.14.0 and the vLLM
    install downgrades it to 2.13.0 mid-run. This process is still holding torch 2.14 in
    memory while 2.13 sits on disk, so an in-process `import glq_vllm` (which imports
    vllm) fails with an unrelated-looking

        AttributeError: '_OpNamespace' 'aten' object has no attribute 'cholesky'

    and the installer declares a perfectly healthy install INCOMPLETE, with exit 1 — which
    install.sh, running under `set -e`, reports as a failed install. Reproduced outside
    Docker; it is not an import-cache problem (invalidate_caches does not help), it is a
    torn environment, and only a new interpreter can see a consistent one.
    """
    # -P: `-m` would otherwise put the current directory first on sys.path, and run from
    # inside a glq checkout the check would verify the checkout's code, not this install.
    cmd = [str(_venv_bin(venv, "python")), "-P", "-m", "glq.installer", "--verify",
           "--components", ",".join(components)]
    if device:
        cmd += ["--device", device]
    # Resolved at CALL time, not as a default: a default argument binds the original
    # subprocess.run at import, which no test (or caller) can then substitute.
    runner = run or subprocess.run
    try:
        proc = runner(cmd, capture_output=True, text=True)
    except Exception as exc:                                  # noqa: BLE001
        return 1, f"could not run the self-check: {type(exc).__name__}: {exc}\n"
    return proc.returncode, (proc.stdout or "") + (proc.stderr or "")


def _install_open_webui(run: Runner, venv: Path | None = None) -> Path | None:
    """Open WebUI goes in its OWN venv, always.

    It pins 119 dependencies exactly, including `transformers==5.5.4`, while GLQ needs
    >=5.13.1 to serve gemma-4. Sharing a venv silently downgrades transformers and breaks
    GLQ. It also requires Python >=3.11,<3.13 where glq needs >=3.12.

    The install itself uses the main venv's front end (`venv`): its uv when there is one,
    pointed at this venv's Python, otherwise this venv's own pip.
    """
    webui_venv = GLQ_HOME / "venv-webui"
    print("\n== Open WebUI (separate venv — it pins transformers==5.5.4, which would "
          "break GLQ's gemma-4 support if shared)")
    print("   license: 'Open WebUI License' (not an OSI-standard licence)")
    if sys.version_info < (3, 11) or sys.version_info >= (3, 13):
        print(f"   skipped: needs Python >=3.11,<3.13, this is "
              f"{sys.version_info.major}.{sys.version_info.minor}")
        return None
    run([sys.executable, "-m", "venv", str(webui_venv)])
    run(pipcmd.install_cmd(venv if venv is not None else GLQ_HOME / "venv", ["open-webui"],
                           upgrade=True, target=webui_venv))
    return webui_venv


def _install_picode(run: Runner) -> None:
    """Install the pi coding agent via nvm.

    nvm is a shell function, not a binary, and is NOT on the PATH of a non-login shell — so
    every npm invocation must source it first. `--force` is needed because the legacy
    package may already own the `pi` bin (both traps are documented in
    `benchmarks/harbor_pi_glq.py`).
    """
    print("\n== pi coding agent (installs node via nvm)")
    nvm_sh = Path.home() / ".nvm" / "nvm.sh"
    if not nvm_sh.exists():
        # GIT_TERMINAL_PROMPT=0: nvm's installer git-clones from github.com, and git asks
        # for a username whenever GitHub refuses the request (403/404 — most often
        # unauthenticated rate-limiting from a shared cloud IP), because it cannot tell a
        # private repo from a missing one. Reported from a real install, where the
        # installer sat at `Username for 'https://github.com':` waiting for input that a
        # piped `curl | bash` may never be able to give. Failing fast with git's actual
        # error is strictly better than hanging, and no GitHub account is ever needed here.
        # METHOD=script makes nvm's installer fetch nvm.sh over HTTPS instead of running
        # `git clone`. Diagnosed on a cloud box: git sends `User-Agent: git/2.43.0` and
        # GitHub answers `HTTP 401 www-authenticate: Basic realm="GitHub"`, while curl to
        # the SAME endpoint gets 200 — GitHub challenges unauthenticated *git* operations
        # from some IP ranges. The install then sat at `Username for 'https://github.com':`
        # forever. No account is needed here, and the script method touches no git at all.
        # GIT_TERMINAL_PROMPT stays as a backstop for any future path that shells out to git.
        run(["bash", "-c",
             "curl --proto '=https' --tlsv1.2 -fsSL "
             "https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | "
             "METHOD=script GIT_TERMINAL_PROMPT=0 GIT_ASKPASS=true bash"])
    # --ignore-scripts: the package declares no install/preinstall/postinstall hook (its
    # scripts are all build-time) and its bin is plain JS, so nothing it needs runs at
    # install time — while the flag stops any transitive dependency's postinstall from
    # executing arbitrary code or making network calls the box may not permit.
    run(["bash", "-c",
         ". ~/.nvm/nvm.sh && nvm install --lts >/dev/null && "
         "npm install -g --force --ignore-scripts @earendil-works/pi-coding-agent"])
    # gemma-4's tool template is not in the model checkpoint (its bundled template is
    # plain chat) and not in the vLLM wheel — it lives in vLLM's repo examples. Measured:
    # the printed serve command referenced a path that did not exist and vLLM refused to
    # start. Fetched here, once, for every install that picks picode: the chosen model is
    # known at configure time but users switch models later, and the file is a few KB.
    # mkdir rides inside the same command so --dry-run creates nothing.
    tpl = GLQ_HOME / "templates" / GEMMA4_TOOL_TEMPLATE
    print("== gemma-4 tool-calling template (from vLLM's examples/)")
    try:
        run(["bash", "-c",
             f"mkdir -p {tpl.parent} && "
             f"curl --proto '=https' --tlsv1.2 -fsSL {GEMMA4_TOOL_TEMPLATE_URL} "
             f"-o {tpl}"])
    except Exception as exc:                                  # noqa: BLE001
        print(f"   fetch failed ({exc}) — tool calling on gemma-4 models needs it; "
              f"get it yourself later:\n"
              f"   curl --proto '=https' --tlsv1.2 -fsSL {GEMMA4_TOOL_TEMPLATE_URL} "
              f"-o {tpl}")


#: Switchyard 0.4.0's minimum Rust: `rust-version` in its workspace Cargo.toml.
SWITCHYARD_MIN_RUST = (1, 96, 1)

#: rustup's documented installer, with the transport pinned like every fetch here. `-y` answers
#: its prompts, `--no-modify-path` leaves the user's shell start-up files alone (glq-code looks
#: in ~/.cargo/bin itself), and `--profile minimal` skips docs and tools a build does not use.
#: pipefail, so a failed download is a failed step rather than `sh` running on empty input.
RUSTUP_BOOTSTRAP = ("set -o pipefail; curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs "
                    "| sh -s -- -y --profile minimal --no-modify-path")


def _rustc_version(rustc) -> tuple[int, ...] | None:
    """`rustc --version` as a tuple, or None when there is no answer to read."""
    try:
        proc = subprocess.run([str(rustc), "--version"], capture_output=True, text=True,
                              timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"\b(\d+)\.(\d+)\.(\d+)", proc.stdout or "")
    return tuple(int(x) for x in m.groups()) if proc.returncode == 0 and m else None


def _install_switchyard(run: Runner, *, rustc_version=_rustc_version,
                        which=shutil.which) -> None:
    """Build NVIDIA's switchyard-server with cargo, for `glq-code --switchyard`.

    Switchyard publishes no prebuilt binaries, so this is `cargo install` of the pinned
    release, `--locked` to its own lock file. Rust comes from, in order: rustup's ~/.cargo, a
    cargo on PATH, or a fresh rustup install. A Rust older than Switchyard's minimum gets the
    current stable for this build only (`+stable`), leaving the user's default toolchain as it
    was; a distro's Rust, which rustup cannot move, gets rustup installed beside it.
    """
    from glq import switchyard as sy
    print(f"\n== Switchyard router {sy.SWITCHYARD_VERSION}, for glq-code --switchyard "
          f"(built from source with Rust's cargo; several minutes)")
    home_bin = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "bin"
    cargo = home_bin / "cargo"
    if not cargo.exists():
        found = which("cargo")
        cargo = Path(found) if found else None
    version = rustc_version(cargo.parent / "rustc") if cargo else None
    new_enough = version is not None and version >= SWITCHYARD_MIN_RUST
    toolchain: list[str] = []
    if cargo is None or (not new_enough and not (cargo.parent / "rustup").exists()):
        print("   Rust: none new enough here; installing rustup's stable into "
              f"{home_bin.parent}")
        run(["bash", "-c", RUSTUP_BOOTSTRAP])
        cargo = home_bin / "cargo"
    elif not new_enough:
        have = ".".join(map(str, version)) if version else "unreadable"
        need = ".".join(map(str, SWITCHYARD_MIN_RUST))
        print(f"   Rust {have} is older than the {need} Switchyard needs; the build uses "
              f"rustup's current stable, and your default toolchain stays as it is")
        run([cargo.parent / "rustup", "toolchain", "install", "stable", "--profile", "minimal"])
        toolchain = ["+stable"]
    try:
        rc = run([cargo, *toolchain, "install", "--locked", sy.SERVER_BIN,
                  "--version", sy.SWITCHYARD_VERSION])
    except OSError as exc:                  # cargo absent: the rustup step above failed
        rc = exc
    if rc:
        print(f"   note: the switchyard-server build failed ({rc}). It needs a C linker "
              f"(`cc`, from gcc or clang) and access to crates.io.\n"
              f"   Retry it with: {sy.CARGO_INSTALL}   (cargo is in {cargo.parent})")


def _start_chat(venv) -> None:
    """Hand the terminal over to `glq-chat`, replacing this process.

    `exec` rather than a subprocess so Ctrl-C reaches the chat directly and there is no
    installer left sitting in the process tree waiting on it. Everything the user needs to
    read has already been printed by the time this runs — nothing after it happens.
    """
    chat = str(_venv_bin(Path(venv), "glq-chat"))
    print(f"\nStarting GLQ — {chat}\n")
    try:
        os.execv(chat, [chat])
    except OSError as exc:
        # "GLQ is installed." is already on screen, so a traceback here would read as a
        # failed install when only the handoff failed. Say what broke and stop.
        print(f"could not start {chat}: {exc}\n"
              f"Everything is installed — run it yourself when you are ready.")


#: Width the summary wraps commands to — the same 74 columns as its own rule, so anything
#: that fits the rule fits the commands.
_COMMAND_WIDTH = 74
_COMMAND_INDENT = "     "


def _shell_arg(arg: str) -> str:
    """One argv entry as it must appear in a command someone will paste into a shell.

    JSON arguments do not survive a paste unquoted, which was measured by running the printed
    gemma-4 command through bash against a stub binary:

      * `{"temperature":1.0,"top_k":64,"top_p":0.95}` is **brace expansion** — bash turned it
        into three separate arguments;
      * the double quotes are removed, so `{"enable_thinking":true}` arrived as
        `{enable_thinking:true}`, which is not JSON. That one predates the sampling flags.

    Compact JSON was believed to make these safe. It prevents word-splitting only; quote
    removal and brace expansion are unaffected.

    This lives at the PRINTING layer on purpose. `glq-code` hands the same args to
    `subprocess` as a list, where no shell is involved — quoting them there would deliver
    literal quote characters to vLLM.
    """
    return shlex.quote(arg)


def _wrap_command(cmd: str) -> list[str]:
    """A printed command as one or more lines, continued with a trailing backslash.

    The gemma-4 serve line is 401 characters — a tool parser, a reasoning parser, a template
    path and two JSON blobs — which at 80 columns wraps mid-flag four times, and mid-flag is
    exactly where a copy-paste goes wrong. Breaks go BETWEEN tokens and never between a flag
    and its value, so each line reads as a complete thought.

    Not every printed command can be re-flowed, and the summary holds one of each kind, so
    anything that is not a plain single-line token sequence is returned untouched. Each guard
    below prevents a *corrupted* command, not merely an ugly one:

      * **an embedded newline** — already hand-wrapped with its own continuations and indent
        (the `curl` example), so re-flowing it would fight that formatting;
      * **a `#` comment** — `glq-code # --model <repo-id> for another checkpoint`. A break
        after the `#` puts the continuation backslash inside the comment, which comments the
        backslash out and turns the remainder into a second command;
      * **a quoted argument spanning whitespace** (`--limit-mm-per-prompt '{"image": 0}'`),
        found by comparing `shlex`'s token count with a naive split: splitting on whitespace
        cuts such an argument into pieces that rejoin identically but cannot be broken across
        lines. A quote CHARACTER alone is not the hazard — `{"enable_thinking":true}` is JSON
        inside one unquoted token, and that is the longest argument here.

    A single flag-and-value group can still exceed the width (gemma-4's `--chat-template` plus
    an absolute path is 81 characters). Breaking that would separate the flag from its value,
    which is the one thing this must not do, so it is left over-long.
    """
    tokens = cmd.split()
    body_width = _COMMAND_WIDTH - len(_COMMAND_INDENT)
    if len(cmd) + len(_COMMAND_INDENT) <= _COMMAND_WIDTH:
        return [f"{_COMMAND_INDENT}{cmd}"]
    if "\n" in cmd or "#" in cmd:
        return [f"{_COMMAND_INDENT}{cmd}"]
    try:
        if len(shlex.split(cmd)) != len(tokens):
            return [f"{_COMMAND_INDENT}{cmd}"]
    except ValueError:                       # unbalanced quotes: not ours to re-flow
        return [f"{_COMMAND_INDENT}{cmd}"]

    # Group each flag with the value that follows it, so a break cannot separate them. The
    # leading tokens before the first flag are one group too: `vllm serve <model>` is the
    # command being run, and splitting `serve` from what it serves reads as a typo.
    groups: list[str] = []
    for token in tokens:
        head = not groups or not any(g.startswith("--") for g in groups)
        if groups and not token.startswith("--") and (head or groups[-1].startswith("--")):
            groups[-1] = f"{groups[-1]} {token}"
        else:
            groups.append(token)

    lines: list[str] = []
    current = ""
    for group in groups:
        candidate = f"{current} {group}" if current else group
        # +2 for the " \" this line will carry if another follows it.
        if current and len(candidate) + 2 > body_width:
            lines.append(current)
            current = group
        else:
            current = candidate
    if current:
        lines.append(current)
    return [f"{_COMMAND_INDENT}{ln}" + (" \\" if i < len(lines) - 1 else "")
            for i, ln in enumerate(lines)]


def next_steps(*, venv, model: str, components, port: int, size_gib: float = 0.0,
               fp8_kv: bool = False, device: str = "cuda") -> str:
    """The whole user manual for someone who arrived via `curl … | bash`.

    They have no repo checkout and no docs open, so every command must be copy-pasteable
    exactly as printed — which means absolute paths into the venv (the installer never
    activates it) and nothing under `examples/`, which is not in the wheel.
    """
    venv = Path(venv)
    py, out, n = _venv_bin(venv, "python"), [], 0

    def step(title, *cmds):
        nonlocal n
        n += 1
        out.append(f"{n}. {title}")
        for c in cmds:
            out.extend(_wrap_command(c))
        out.append("")

    out += ["", "=" * 74, "GLQ is installed.", ""]

    # The first start is the one that looks broken: it downloads GiB of weights and then
    # JIT-builds the CUDA extension, in silence. Say so, or it reads as a hang.
    first_run = (f"downloads ~{size_gib:.1f} GiB of weights and then " if size_gib
                 else "downloads the weights and then ")

    # pi is a tool-using agent: without these flags every request it makes fails with
    # `400 "auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser`.
    # Only added when picode was installed — they change server behaviour, so someone who
    # just wants to chat should not silently get them. The parser follows the model's
    # FAMILY, from glq.tooling: hermes for SmolLM3's JSON-in-<tool_call> markup, qwen3_xml
    # for Qwen's <function=/<parameter= XML, and gemma-4 needs its own parser plus the
    # external template the picode component downloads (its bundled template is plain chat).
    # A parser from the wrong family produces tool calls that never parse, silently.
    is_gemma4 = "gemma-4" in model.lower()
    tools = ""
    if "picode" in components:
        # glq-code's own composition (tool calling plus the model card's sampling), so this
        # command starts the server glq-code would have started. `top_k` is the one parameter
        # a tool-using client cannot supply — it is not an OpenAI field — so omitting it here
        # changes what the model samples with while everything still appears to work.
        #
        # hermes for families the shared helper does not know: the by-hand command is
        # advisory, and printing SOMETHING beats printing nothing — glq-code, which
        # actually starts servers, refuses unknown families instead.
        args = (role_serve_args(model, "code", templates_dir=GLQ_HOME / "templates")
                or ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"])
        tools = " " + " ".join(_shell_arg(a) for a in args)
    # A serving-time choice, so it belongs on the command the user copies — vLLM's own
    # flags, which is why they can simply be appended.
    kv_flags = kv_env.shell_suffix(fp8_kv)
    # Flags the model needs to answer correctly at all (GLM-5.3: FULL CUDA graphs, NaN logits
    # under vLLM's default), whatever components were installed: glq-chat and glq-code pass
    # them, so the by-hand command must too. CUDA only; the CPU command runs eager.
    fix_flags = "".join(f" {_shell_arg(a)}" for a in correctness_serve_args(model, "cuda"))
    # "~30 s" was a guess copied from a source comment. Measured in a container on 8 cores,
    # cold cache, one arch: 38.3 s — and the build parallelises over MAX_JOBS, so a 4-core
    # machine is proportionally slower. Quote the range rather than the best case; someone
    # who was promised 30 s and waits 90 reasonably concludes it has hung. Whichever command
    # they run first pays this, so the warning goes on step 1 wherever step 1 lands.
    if device == "cpu":
        slow_start = (f"The first run {first_run}serves on the CPU backend —"
                      f"\n   expect single-digit tokens per second on desktop-class machines.")
    else:
        slow_start = (f"The first run {first_run}JIT-builds the CUDA"
                      f"\n   extension if no prebuilt kernel matches this Python (about a minute,"
                      f"\n   longer on fewer cores), so it is slow to start; later runs are not.")

    if "chat" in components:
        # One command, one terminal. glq-chat starts vLLM itself, waits for it, opens the
        # browser, and stops the server again when the chat is closed — which is the part
        # that matters on a desktop, because vLLM never releases VRAM on its own.
        step(f"Chat in a browser. This starts vLLM for you, opens "
             f"http://localhost:7860,\n   and stops the server again when you press Ctrl-C."
             f"\n   It also prints a public https://….gradio.live link so you can use it "
             f"from\n   a phone or another machine — anyone with that link can use this GPU,"
             f"\n   so pass --no-share to keep it on this machine."
             f"\n   {slow_start}",
             f"{_venv_bin(venv, 'glq-chat')}")

    step(("Serve it by hand instead — for a headless box, another client, or picode."
          if "chat" in components else f"Serve the model. {slow_start}"),
         (f"VLLM_CPU_KVCACHE_SPACE=8 {_venv_bin(venv, 'vllm')} serve {model} "
          f"--quantization glq --enforce-eager --port {port}{tools}"
          if device == "cpu" else
          f"{_venv_bin(venv, 'vllm')} serve {model} --quantization glq "
          f"--port {port}{fix_flags}{kv_flags}{tools}"))
    if tools and is_gemma4:
        out.insert(len(out) - 1,
                   "   (the tool-choice flags are what pi needs; the chat template is "
                   "gemma-4's tool\n    template, downloaded by the installer — the "
                   "model's own template is plain chat)\n")
    elif tools:
        # Names the parser that was actually chosen. The note used to say `hermes`
        # unconditionally, which is wrong for a Qwen model — it is served with qwen3_xml —
        # and a note that contradicts the command above it is worse than no note.
        out.insert(len(out) - 1,
                   "   (the tool-choice flags are what pi needs; the parser matches this "
                   "model's\n    tool markup — another family needs a different one)\n")

    step("Check it is up (from another terminal):",
         f"curl -s http://127.0.0.1:{port}/v1/models")

    # /v1/models answers "is the port open", which is not the question that matters here.
    # GLQ compiles its CUDA kernels on this machine, so the server can start and list the
    # model while still being unable to run a forward pass — and someone who arrived via
    # `curl … | bash` has no client wired up, so without this their first real inference is
    # whenever they write one, far from the install that caused the failure. Same completion
    # the distro suite gates on, so "Paris" means the whole stack works.
    step("Generate a token — the check that the model actually decodes:",
         f"curl -s http://127.0.0.1:{port}/v1/completions \\",
         "       -H 'Content-Type: application/json' \\",
         f"       -d '{{\"model\": \"{model}\", \"prompt\": \"The capital of France is\", "
         f"\"max_tokens\": 8, \"temperature\": 0}}'",
         "",
         "   A working install completes it with Paris.")

    if "picode" in components:
        # One command: glq-code resolves pi (no nvm sourcing — one dropped dot there and
        # Ubuntu suggests the unrelated Raspberry-Pi package), serves vLLM with the
        # family-correct tool flags, and frees the GPU when pi exits.
        step("Code with the pi agent — starts its own tool-calling server, stops it "
             "when pi exits:",
             f"{_venv_bin(venv, 'glq-code')}   # --model <repo-id> for another "
             f"checkpoint")

    if "switchyard" in components and "picode" in components:
        # The key is read from the terminal, never typed onto a command line, where it would
        # land in shell history. glq-code passes it on through the environment only.
        step("Or let the local model hand tasks it rates beyond itself to an OpenRouter "
             "model\n   (Switchyard routes each task; OpenRouter bills what it answers):",
             "read -rs OPENROUTER_API_KEY && export OPENROUTER_API_KEY",
             f"{_venv_bin(venv, 'glq-code')} --switchyard --switchyard-model <openrouter-id>")
    elif "switchyard" in components:
        step("glq-code --switchyard also needs the pi coding agent:",
             f"{_venv_bin(venv, 'glq-setup')} --components picode")

    if fp8_kv:
        out += ["   KV cache: fp8 (vLLM's own) — about twice the context per GiB, at lower",
                "   attention precision; sliding-window layers are left alone.",
                "   `glq-chat --no-fp8-kv-cache` serves it at full precision.", ""]

    step("Serve a different checkpoint (--list shows all of them):",
         f"{_venv_bin(venv, 'glq-setup')} --list",
         f"{_venv_bin(venv, 'glq-setup')} --model <repo-id>")

    if "quantize" in components:
        step("Quantize a model of your own:",
             f"{_venv_bin(venv, 'glq-quantize')} --model <hf-repo> --output ./out "
             f"--bpw 4 --nsamples 128")
    else:
        step("Quantize a model of your own:",
             f"{_venv_bin(venv, 'pip')} install 'glq[quantize]'",
             f"{_venv_bin(venv, 'glq-quantize')} --model <hf-repo> --output ./out "
             f"--bpw 4 --nsamples 128")

    out += [f"Python in this venv: {py}",
            f"Config written to:   {GLQ_HOME / 'config.json'}",
            "Docs: https://github.com/cnygaard/glq",
            "🐚🐬🤿 GLQ READY",
            "=" * 74]
    return "\n".join(out)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="glq-setup", description="Set up GLQ serving, a chat UI and picode.")
    p.add_argument("--components",
                   help="comma-separated: core,vllm,picode,chat,quantize,bench,switchyard")
    p.add_argument("--model", help="HF repo id to serve (default: chosen interactively)")
    p.add_argument("--chat", choices=("gradio", "openwebui", "none"), default="gradio")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--venv", default=str(GLQ_HOME / "venv"))
    p.add_argument("--yes", action="store_true", help="accept defaults, never prompt")
    p.add_argument("--fp8-kv-cache", dest="fp8_kv", action="store_true", default=None,
                   help="vLLM's fp8 KV cache: about twice the context per GiB")
    p.add_argument("--no-fp8-kv-cache", dest="fp8_kv", action="store_false",
                   help="keep the KV cache at full precision")
    p.add_argument("--start", dest="start", action="store_true", default=None,
                   help="start GLQ and open the chat when the install succeeds")
    p.add_argument("--no-start", dest="start", action="store_false",
                   help="never start GLQ, just print the steps")
    p.add_argument("--list", action="store_true", help="list checkpoints and exit")
    p.add_argument("--verify", action="store_true",
                   help="self-check an existing install and exit (no network)")
    p.add_argument("--dry-run", action="store_true", help="print commands, change nothing")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                   help="serving device (default: auto — cuda when an NVIDIA GPU is "
                        "detected, else cpu via the vLLM CPU backend)")
    p.add_argument("--cpu", dest="device", action="store_const", const="cpu",
                   help="shorthand for --device cpu: install the vLLM CPU wheel and "
                        "serve on CPU even if a GPU is present")
    # Back-compat: install.sh shipped --assume-no-gpu before --cpu existed. Hidden.
    p.add_argument("--assume-no-gpu", dest="device", action="store_const", const="cpu",
                   help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    venv = Path(args.venv)
    run = Runner(args.dry_run)

    if args.verify:
        components = tuple(c.strip() for c in (args.components or "core,vllm").split(","))
        # A --cpu verify (or a config that records a cpu install) must not probe the
        # CUDA rows — the probe attempts a JIT build that cannot succeed there.
        vdev = args.device if args.device != "auto" else None
        if vdev is None:
            try:
                vdev = json.loads((GLQ_HOME / "config.json").read_text()).get("device")
            except Exception:                                     # noqa: BLE001
                vdev = None
        checks = verify.run_checks(components, device=vdev)
        print(verify.render(checks))
        return 0 if verify.all_ok(checks) else 1

    gpu, vram = hardware.gpu_name(), hardware.vram_bytes()
    print(f"GPU:  {gpu or 'none detected'}"
          + (f"  ({vram / 1024**3:.1f} GiB)" if vram else ""))
    # Device: the flag wins; auto follows detection. This choice drives which vLLM wheel
    # gets installed, what the model menu sizes against, and the printed serve commands —
    # the serving commands themselves re-detect at runtime (the installed wheel wins).
    device = args.device if args.device != "auto" else ("cuda" if vram else "cpu")
    ram = hardware.ram_bytes() if device == "cpu" else None
    if device == "cpu":
        print("Serving on CPU (vLLM CPU backend) — expect single-digit tok/s."
              + (f"  Sizing from system RAM ({ram / 1024**3:.0f} GiB)." if ram else ""))

    try:
        checkpoints = discovery.discover()
    except discovery.DiscoveryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if device == "cpu":
        # RAM is the budget; trellis serves on the CPU backend (dense or MoE — the fused
        # CPU expert kernel covers both), e8p/shell still refuse at load. Gate the
        # recommendation accordingly; the menu still lists everything.
        from .recommend import CPU_WEIGHT_FRACTION
        ranked = rank(checkpoints, ram, weight_fraction=CPU_WEIGHT_FRACTION,
                      require_trellis=True)
        print("note: e8p/shell checkpoints do not serve on the CPU backend — only trellis"
              " builds are recommended here (a trellis MoE reads only its top-k experts"
              " per token, so it is the faster choice at a given size).")
    else:
        ranked = rank(checkpoints, vram)
    print(f"Found {len(checkpoints)} checkpoints in the GLQ collection.")

    if args.list:
        for r in ranked:
            fit = "recommended" if r.recommended else (
                "fits" if r.fits else "too large" if r.fits is False else "unknown")
            print(f"  {r.checkpoint.size_gib:6.1f} GiB  {r.checkpoint.repo_id}  [{fit}]")
        return 0

    tty = None if (args.yes or args.dry_run) else prompt.open_tty()
    try:
        if args.components:
            components = tuple(c.strip() for c in args.components.split(",") if c.strip())
        else:
            components = prompt.select_components(prompt.DEFAULT_COMPONENTS, tty=tty)

        kv_on = args.fp8_kv
        if device == "cpu":
            # Unvalidated on the CPU backend; silently serving with an unvalidated flag
            # is worse than a narrower install. Forced off, said once.
            if kv_on:
                print("fp8 KV cache is not validated on the CPU backend — serving at "
                      "full precision.")
            kv_on = False
        elif kv_on is None:
            kv_on = prompt.confirm(
                "\nUse vLLM's fp8 KV cache? The cache holds 8 bits per element instead of "
                "16, so about twice the context fits in the same VRAM, at lower attention "
                "precision. Sliding-window layers are left alone",
                default=False, tty=tty)

        if args.model:
            chosen = next((c for c in checkpoints if c.repo_id == args.model), None)
            if chosen is None:                      # not in the collection: still allowed
                chosen = discovery.Checkpoint(args.model, 0)
        else:
            chosen = prompt.select_model(ranked, tty=tty)
    finally:
        if tty is not None:
            tty.close()

    print(f"\nComponents: {', '.join(components)}")
    print(f"Model:      {chosen.repo_id}")

    _install_python_extras(run, venv, components, device=device)
    if "picode" in components:
        _install_picode(run)
    if "switchyard" in components:
        _install_switchyard(run)
    if args.chat == "openwebui":
        _install_open_webui(run, venv)

    base_url = f"http://127.0.0.1:{args.port}/v1"
    # Per-command defaults: glq-code prefers a fitting Qwen (tool markup its own template
    # already emits, AIME at bf16 parity), glq-chat a fitting gemma-4 (fastest MoE
    # decode). Fit-gated by
    # the same VRAM budget as the menu; the user's generic pick is the floor.
    if device == "cpu":
        from .recommend import CPU_WEIGHT_FRACTION
        picks = per_command_picks(checkpoints, ram, fallback=chosen.repo_id,
                                  weight_fraction=CPU_WEIGHT_FRACTION,
                                  require_trellis=True)
    else:
        picks = per_command_picks(checkpoints, vram, fallback=chosen.repo_id)
    if not args.dry_run:
        configure.write_glq_config(
            GLQ_HOME / "config.json", model=chosen.repo_id, base_url=base_url,
            components=components, available=[c.repo_id for c in checkpoints],
            fp8_kv=bool(kv_on),
            code_model=picks["code_model"], chat_model=picks["chat_model"],
            device=device)
        if "picode" in components:
            # Same limits glq-code serves with; without them pi asks for the full
            # window as output and every request 400s (see configure.pi_models_json).
            # The id listed is what glq-code will SERVE — its per-command pick.
            from glq.code import DEFAULT_CODE_MAX_MODEL_LEN
            configure.write_pi_models(
                Path.home() / ".pi" / "agent" / "models.json", base_url,
                [picks["code_model"]],
                context_window=DEFAULT_CODE_MAX_MODEL_LEN,
                max_tokens=max(1024, DEFAULT_CODE_MAX_MODEL_LEN // 4))
    else:
        print(f"  [dry-run] would write {GLQ_HOME / 'config.json'}")

    # Make the pip CUDA wheels usable by every compiler that will meet them, not just GLQ's.
    # They ship no `libcudart.so` and no `lib64/`, so `-lcudart` cannot resolve — measured in
    # a container, this stops **vLLM** dead (it JIT-builds flashinfer) long after GLQ's own
    # kernels have built and the self-check has gone green. Runs once, here, because this is
    # the point where the toolchain is known to be installed.
    if not args.dry_run:
        try:
            from glq import inference_kernel as _ik
            _ik.repair_cuda_wheel_layout()
        except Exception as exc:                                      # noqa: BLE001
            print(f"  note: could not normalise the CUDA wheel layout ({exc})")

    # Assert the install can do what next_steps is about to promise. Printing
    # "GLQ is installed." over a venv whose plugin does not resolve sends the user to
    # "Unknown quantization method: glq" with no clue the installer already knew.
    if not args.dry_run:
        rc, check_output = _self_check(venv, components, device)
        print(check_output, end="" if check_output.endswith("\n") else "\n")
        if rc != 0:
            print("\n" + "=" * 74)
            print("Install INCOMPLETE — the checks above failed, so serving would not "
                  "work.\nFix the FAIL lines and re-run, or run "
                  f"{_venv_bin(venv, 'glq-setup')} --verify to re-check.")
            print("=" * 74)
            return 1

    print(next_steps(venv=venv, model=chosen.repo_id, components=components,
                     port=args.port, size_gib=chosen.size_gib, fp8_kv=bool(kv_on),
                     device=device))

    # The handoff. `glq-chat` starts vLLM, opens the browser and stops the server again on
    # exit, so this turns "installed, now read four steps" into "installed, here is your
    # model" — which is where Ollama and LM Studio have been all along.
    #
    # It is deliberately hard to trigger by accident: only after a green self-check, only
    # when the chat was installed, and never from a non-interactive run. `--yes` is what
    # CI and `docker build` use, and an installer that seizes a GPU there is worse than one
    # that prints instructions.
    if "chat" in components and not args.dry_run and args.start is not False:
        start = args.start
        if start is None:
            # `confirm`'s default answers for a *user* who pressed Enter. With no terminal
            # there is no user, and defaulting to yes there would start a server in CI and
            # in `docker build` — so absence of a terminal means no, not the default.
            tty = None if args.yes else prompt.open_tty()
            if tty is None:
                start = False
            else:
                try:
                    start = prompt.confirm(
                        "\nStart GLQ now and open the chat? "
                        "(Ctrl-C stops it and frees the GPU)", default=True, tty=tty)
                finally:
                    tty.close()
        if start:
            _start_chat(venv)               # replaces this process
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
