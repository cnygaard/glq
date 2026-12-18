"""Resolve the vLLM CPU wheel for a CPU-only install.

vLLM publishes its CPU backend as GitHub-release wheels (a `+cpu` local version), not on
PyPI: `pip install vllm` always resolves the CUDA build. The CPU path installs the wheel from
the SAME release as the CUDA path's `vllm==` pin (`VLLM` in `__main__`), so both devices
serve on one vLLM, beside one transformers pin.

The wheel's file name carries a `manylinux_2_NN` tag that has drifted twice: circulating docs
said 2_35 while the assets said 2_34, and v0.30.0 moved them to 2_39. This module used to
match the 2_34 name in the latest release, found nothing from v0.30.0 on, and sent every CPU
install to a pinned v0.29.0 beside a transformers pinned for a newer vLLM. So it reads the
pinned release's **asset list**, which proves the file exists before pip sees a URL, and
accepts any 2_NN tag. When that list cannot be read (network, the 60/hr unauthenticated API
limit), the fallback is the same version's wheel under the tag it had when the pin was set,
announced, never an older vLLM.

The tag is also the wheel's glibc floor: manylinux_2_39 needs glibc 2.39 or newer, which
Ubuntu 22.04 (2.35) does not have. A machine below it is refused with both versions named,
rather than left to pip's "is not a supported wheel on this platform".

`fetch` is injected for tests, following discovery.py's pattern.
"""
from __future__ import annotations

import json
import platform
import re
import urllib.request

_RELEASE_API = "https://api.github.com/repos/vllm-project/vllm/releases/tags/v{version}"
_DOWNLOAD = "https://github.com/vllm-project/vllm/releases/download/v{version}/"

#: The manylinux tag on the pinned release's CPU wheels (2_39 from v0.30.0 through v0.35.0).
#: It names the fallback file only, when the release's asset list cannot be read, so check it
#: whenever the vLLM pin moves.
FALLBACK_MANYLINUX = "2_39"

#: The torch index the +cpu wheel's dependencies resolve against.
PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"

#: Distributions the glibc refusal can point to, with the glibc each ships. It names only
#: those at or above the wheel's floor.
_DISTROS = (("Ubuntu 24.04", (2, 39)), ("Fedora 40", (2, 39)), ("Debian 13", (2, 41)))

#: `glibc_refusal`'s default: read this machine's glibc when called.
_THIS_HOST = object()


def _fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=15) as resp:   # noqa: S310 - pinned https
        return json.loads(resp.read().decode())


def wheel_arch(machine=platform.machine) -> str | None:
    """The wheel arch tag for this machine, or None when vLLM ships no CPU wheel for it."""
    m = machine()
    if m in ("x86_64", "AMD64"):
        return "x86_64"
    if m in ("aarch64", "arm64"):
        return "aarch64"
    return None


def asset_pattern(version: str, arch: str) -> re.Pattern:
    """File names of vLLM `version`'s CPU wheels for `arch`, under any manylinux_2_NN tag.
    Group 1 is NN, the glibc minor version the wheel needs."""
    return re.compile(rf"vllm-{re.escape(version)}\+cpu-cp\d+-abi3-manylinux_2_(\d+)_"
                      rf"{re.escape(arch)}\.whl")


def fallback_url(version: str, arch: str) -> str:
    """vLLM `version`'s CPU wheel for `arch` under FALLBACK_MANYLINUX, its known name."""
    return (_DOWNLOAD.format(version=version)
            + f"vllm-{version}+cpu-cp38-abi3-manylinux_{FALLBACK_MANYLINUX}_{arch}.whl")


def cpu_wheel_url(version: str, arch: str, fetch=_fetch_json) -> str:
    """vLLM `version`'s +cpu wheel URL for `arch`, read from that release's asset list."""
    pattern = asset_pattern(version, arch)
    try:
        release = fetch(_RELEASE_API.format(version=version))
        found = []
        for asset in release.get("assets", []):
            m = pattern.fullmatch(asset.get("name", ""))
            if m:
                found.append((int(m.group(1)), asset["browser_download_url"]))
        if found:
            # The lowest glibc floor installs on the most machines. The API percent-encodes
            # the `+` in the local version (%2B); pip accepts either, and the printed command
            # stays greppable with the literal one.
            return min(found)[1].replace("%2B", "+")
    except Exception:                                       # noqa: BLE001 - fallback path
        pass
    url = fallback_url(version, arch)
    print(f"  (could not read vLLM v{version}'s release assets from GitHub — using "
          f"{url.rsplit('/', 1)[-1]}, the name it had when glq pinned v{version})")
    return url


def glibc_floor(wheel_url: str) -> tuple[int, int] | None:
    """The glibc a manylinux wheel needs, from its tag: manylinux_2_39 -> (2, 39)."""
    m = re.search(r"-manylinux_(\d+)_(\d+)_", wheel_url.rsplit("/", 1)[-1])
    return (int(m.group(1)), int(m.group(2))) if m else None


def host_glibc(libc_ver=platform.libc_ver) -> tuple[int, int] | None:
    """This machine's glibc as (major, minor), or None for musl or an unreadable libc."""
    lib, ver = libc_ver()
    m = re.match(r"(\d+)\.(\d+)", ver or "")
    return (int(m.group(1)), int(m.group(2))) if lib == "glibc" and m else None


def glibc_refusal(wheel_url: str, version: str, host=_THIS_HOST) -> str | None:
    """Why this machine cannot install the CPU wheel at `wheel_url`, or None when it can, or
    when there is nothing to compare (no tag, or no glibc to read: pip then decides)."""
    floor = glibc_floor(wheel_url)
    if host is _THIS_HOST:
        host = host_glibc()
    if floor is None or host is None or host >= floor:
        return None
    names = [name for name, ships in _DISTROS if ships >= floor]
    examples = f" ({', '.join(names)} or newer)" if names else ""
    return (f"vLLM {version}'s CPU wheel needs glibc {floor[0]}.{floor[1]} or newer"
            f"{examples}, and this machine has glibc {host[0]}.{host[1]}. glq serves on the "
            f"CPU only on distributions that new; here it needs an NVIDIA GPU, where it "
            f"installs vLLM's CUDA build instead.")


def cpu_install_args(wheel_url: str) -> list[str]:
    """pip arguments installing the CPU wheel with its torch deps from the CPU index."""
    return [wheel_url, "--extra-index-url", PYTORCH_CPU_INDEX]
