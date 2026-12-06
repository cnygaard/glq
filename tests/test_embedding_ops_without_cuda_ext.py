"""A CUDA install whose GLQ extension failed to build must still reach GLQ's own error.

Seen in the 0.8.40 distro matrix (source installs on Fedora 44/45, Arch and openSUSE, whose
gcc 16 CUDA 13.0 refuses): `_ensure_registered` found no extension and registered the
pure-torch embedding ops only for the CPU platform. On CUDA, gemma-4's PLE lookup then
called `torch.ops.glq.embedding_dequant` during vLLM's profile run and the engine stopped on

    AttributeError: '_OpNamespace' 'glq' object has no attribute 'embedding_dequant'

instead of on "GLQ CUDA extension is not available, so this kernel cannot run", which names
the cause and the fix. The embedding ops are pure torch, so they register on any platform.

Runs in a subprocess: torch op registration is process-wide, and the platform has to look
like CUDA without vLLM or a GPU being present, so a stand-in `vllm.platforms` is put first
on the child's path.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

CHILD = textwrap.dedent("""
    import torch
    import glq.inference_kernel as ik
    ik._try_load_cuda_ext = lambda: False          # the build failed
    ik._glq_cuda = None
    from glq_vllm import custom_ops
    custom_ops._ensure_registered()
    ns = getattr(torch.ops, "glq")
    for op in ("embedding_dequant", "embedding_dequant_trellis"):
        print(op, hasattr(ns, op))
    # Registered for the platform's key, not just defined.
    from vllm.platforms import current_platform
    for op in ("embedding_dequant", "embedding_dequant_trellis"):
        print(op + "_kernel", torch._C._dispatch_has_kernel_for_dispatch_key(
            "glq::" + op, current_platform.dispatch_key))
""")


def _run(tmp_path, dispatch_key):
    fake = tmp_path / "fakevllm" / "vllm"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("")
    (fake / "platforms.py").write_text(
        "class _Platform:\n"
        f"    dispatch_key = {dispatch_key!r}\n"
        f"    device_type = {dispatch_key.lower()!r}\n"
        "current_platform = _Platform()\n")
    env = {**os.environ, "PYTHONPATH": f"{fake.parent}{os.pathsep}{ROOT}"}
    proc = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True,
                          timeout=120, env=env, cwd=str(tmp_path))
    assert proc.returncode == 0, proc.stderr[-3000:]
    return dict(ln.split() for ln in proc.stdout.splitlines() if ln.strip())


@pytest.mark.parametrize("dispatch_key", ["CUDA", "CPU"])
def test_embedding_ops_register_without_the_extension(tmp_path, dispatch_key):
    got = _run(tmp_path, dispatch_key)
    assert got == {"embedding_dequant": "True", "embedding_dequant_trellis": "True",
                   "embedding_dequant_kernel": "True",
                   "embedding_dequant_trellis_kernel": "True"}, got
