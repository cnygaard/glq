"""Resolving the vLLM CPU wheel (glq/installer/cpu_wheel.py).

vLLM ships its CPU backend as GitHub-release wheels (`+cpu` local version), not on PyPI.
The installer takes the CPU wheel from the SAME release as the CUDA path's `vllm==` pin, so
both devices serve on one vLLM. It reads that release's asset list, proving the file exists
before pip sees the URL, and matches any `manylinux_2_NN` tag: the tag has drifted twice
(docs said 2_35 while the assets said 2_34; v0.30.0 moved them to 2_39), and a name matched
to one tag sent every CPU install from v0.30.0 to v0.35.0 to an old fallback vLLM.

The tag is also the wheel's glibc floor. A machine below it is refused with both versions
named, rather than left to pip's "not a supported wheel on this platform".
"""
from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from glq.installer import cpu_wheel as W  # noqa: E402

V = "0.35.0"


def _asset(name, url=None):
    return {"name": name, "browser_download_url": url or f"https://example.invalid/{name}"}


#: v0.35.0's asset list as GitHub lists it (2026-12-18), plus the CUDA wheel beside them.
RELEASE = {
    "tag_name": "v0.35.0",
    "assets": [
        _asset("vllm-0.35.0+cpu-cp38-abi3-macosx_11_0_arm64.whl"),
        _asset("vllm-0.35.0+cpu-cp38-abi3-manylinux_2_39_aarch64.whl"),
        _asset("vllm-0.35.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl"),
        _asset("vllm-0.35.0-cp38-abi3-manylinux_2_31_x86_64.whl"),
    ],
}


# ---- which wheel -------------------------------------------------------------------------

def test_reads_the_asset_list_of_the_pinned_release_not_the_latest():
    """`releases/latest` moves with every vLLM release, while the CUDA path's pin moves only
    when someone bumps it; reading `latest` would let the two devices drift apart."""
    asked = []
    W.cpu_wheel_url(V, "x86_64", fetch=lambda url: asked.append(url) or RELEASE)
    assert asked == ["https://api.github.com/repos/vllm-project/vllm/releases/tags/v0.35.0"]


def test_matches_the_x86_cpu_asset():
    assert W.cpu_wheel_url(V, "x86_64", fetch=lambda url: RELEASE) == \
        "https://example.invalid/vllm-0.35.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl"


def test_matches_the_aarch64_cpu_asset():
    assert W.cpu_wheel_url(V, "aarch64", fetch=lambda url: RELEASE) == \
        "https://example.invalid/vllm-0.35.0+cpu-cp38-abi3-manylinux_2_39_aarch64.whl"


def test_any_manylinux_tag_matches():
    """2_34 (v0.29.0 and before) and 2_39 (v0.30.0 on) both, and the next one too."""
    for tag in ("2_34", "2_39", "2_41"):
        name = f"vllm-0.35.0+cpu-cp38-abi3-manylinux_{tag}_x86_64.whl"
        got = W.cpu_wheel_url(V, "x86_64", fetch=lambda url, n=name: {"assets": [_asset(n)]})
        assert got.endswith(name), (tag, got)


def test_the_lowest_glibc_floor_wins_when_a_release_lists_two():
    """A manylinux_2_34 wheel installs on every machine a 2_39 one does, and more."""
    release = {"assets": [_asset("vllm-0.35.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl"),
                          _asset("vllm-0.35.0+cpu-cp38-abi3-manylinux_2_34_x86_64.whl")]}
    assert "manylinux_2_34" in W.cpu_wheel_url(V, "x86_64", fetch=lambda url: release)


def test_never_matches_the_cuda_or_the_macos_wheel():
    """The CUDA asset lacks the +cpu local version; a slip here would install a CUDA vLLM on
    a CPU box and fail at import."""
    release = {"assets": [a for a in RELEASE["assets"]
                          if not ("+cpu" in a["name"] and "manylinux" in a["name"])]}
    assert len(release["assets"]) == 2
    assert W.cpu_wheel_url(V, "x86_64", fetch=lambda url: release) == \
        W.fallback_url(V, "x86_64")


def test_never_matches_another_versions_wheel():
    release = {"assets": [_asset("vllm-0.34.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl")]}
    assert W.cpu_wheel_url(V, "x86_64", fetch=lambda url: release) == \
        W.fallback_url(V, "x86_64")


def test_an_unreadable_release_falls_back_to_the_same_version(capsys):
    """The fallback is the pinned version's own wheel, under the name it had when the pin was
    set, never an older vLLM: the old fallback silently installed v0.29.0 beside a
    transformers pinned for v0.35.0."""
    def _api_unreachable(url):
        raise OSError("rate limited")
    url = W.cpu_wheel_url(V, "x86_64", fetch=_api_unreachable)
    assert url == W.fallback_url(V, "x86_64")
    assert "/download/v0.35.0/vllm-0.35.0+cpu-" in url and url.endswith("_x86_64.whl")
    out = capsys.readouterr().out
    assert "v0.35.0" in out and url.rsplit("/", 1)[-1] in out, out


def test_a_garbage_response_falls_back():
    assert W.cpu_wheel_url(V, "x86_64", fetch=lambda url: {"weird": 1}) == \
        W.fallback_url(V, "x86_64")


def test_the_fallback_name_is_one_the_matcher_accepts():
    """The fallback is built from the same rule the asset scan matches, so a pin bump cannot
    leave one of the two describing a different file than the other."""
    for arch in ("x86_64", "aarch64"):
        name = W.fallback_url(V, arch).rsplit("/", 1)[-1]
        assert W.asset_pattern(V, arch).fullmatch(name), name


def test_the_version_is_escaped_in_the_pattern():
    """`.` in a version is a literal dot: 0.35.0 must not match 0x35y0."""
    assert isinstance(W.asset_pattern(V, "x86_64"), re.Pattern)
    assert not W.asset_pattern(V, "x86_64").fullmatch(
        "vllm-0x35y0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl")


def test_percent_encoded_plus_is_normalized():
    """The live API returns %2B for the + in the local version; the printed pip command
    should carry the literal + (pip accepts both, humans grep for one)."""
    name = "vllm-0.35.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl"
    release = {"assets": [_asset(name, "https://example.invalid/" + name.replace("+", "%2B"))]}
    assert "%2B" not in W.cpu_wheel_url(V, "x86_64", fetch=lambda url: release)


def test_wheel_arch_maps_uname():
    assert W.wheel_arch(machine=lambda: "x86_64") == "x86_64"
    assert W.wheel_arch(machine=lambda: "aarch64") == "aarch64"
    assert W.wheel_arch(machine=lambda: "riscv64") is None


def test_install_args_carry_the_pytorch_cpu_index():
    args = W.cpu_install_args("https://example.invalid/x86.whl")
    assert args[0] == "https://example.invalid/x86.whl"
    assert "--extra-index-url" in args
    assert "download.pytorch.org/whl/cpu" in " ".join(args)


# ---- the glibc floor ---------------------------------------------------------------------

WHEEL_239 = "https://example.invalid/vllm-0.35.0+cpu-cp38-abi3-manylinux_2_39_x86_64.whl"


def test_the_glibc_floor_is_read_from_the_manylinux_tag():
    assert W.glibc_floor(WHEEL_239) == (2, 39)
    assert W.glibc_floor(WHEEL_239.replace("2_39", "2_34")) == (2, 34)
    assert W.glibc_floor("https://example.invalid/vllm-0.35.0+cpu-macosx_11_0_arm64.whl") is None


def test_the_host_glibc_comes_from_libc_ver():
    assert W.host_glibc(libc_ver=lambda: ("glibc", "2.35")) == (2, 35)
    assert W.host_glibc(libc_ver=lambda: ("glibc", "2.39")) == (2, 39)
    assert W.host_glibc(libc_ver=lambda: ("", "")) is None          # musl, or unreadable


def test_ubuntu_22_04_is_refused_with_both_versions_named():
    """Ubuntu 22.04 ships glibc 2.35. Without this, pip ends the install with "is not a
    supported wheel on this platform", which names neither the cause nor a way out."""
    why = W.glibc_refusal(WHEEL_239, V, host=(2, 35))
    assert why is not None
    assert "glibc 2.39" in why and "glibc 2.35" in why and "0.35.0" in why, why
    assert "Ubuntu 24.04" in why and "NVIDIA GPU" in why, why


def test_glibc_at_or_above_the_floor_is_not_refused():
    assert W.glibc_refusal(WHEEL_239, V, host=(2, 39)) is None      # Ubuntu 24.04
    assert W.glibc_refusal(WHEEL_239, V, host=(2, 41)) is None      # Debian 13
    assert W.glibc_refusal(WHEEL_239, V, host=(3, 0)) is None


def test_an_unknown_host_glibc_is_left_to_pip():
    """musl or an unreadable libc: nothing to compare, so no refusal from a guess."""
    assert W.glibc_refusal(WHEEL_239, V, host=None) is None
