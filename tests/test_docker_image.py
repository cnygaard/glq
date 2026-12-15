"""The glq-env Docker image: what the Dockerfile installs, and how docker.yml tags a release.

Tagging: docker.yml runs on ``workflow_run`` (after Publish to PyPI succeeds), and in that
event ``github.ref`` is the default branch, never ``refs/tags/v…``. Tag rules that read it never
fire. Measured 2026-12-14: the 0.8.43 build pushed only ``sha-77b9538`` with the version
label ``sha-77b9538``, while ``:latest`` and ``:0.8`` still pointed at a 2026-08-17 image
holding glq 0.8.7 (the last build before the switch to ``workflow_run`` in #64), which is
what the README's ``docker pull …:latest`` hands a reader.

Contents: the image is built by install.sh, so its components decide what is in it. With
``core,vllm,chat,picode`` the 0.8.43 image had no ``accelerate`` (vLLM 0.35.0 does not depend
on it), and the README's transformers example, which loads with ``device_map="cuda"``, failed
in it with "Using a `device_map` … requires `accelerate`" (measured 2026-12-14, image
``4e4503eb…``). The ``quantize`` component is the one that installs it.
"""
import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "docker.yml"
DOCKERFILE = ROOT / "Dockerfile"
# The tag the Publish to PyPI run was started by, e.g. "v0.8.43". Empty on workflow_dispatch.
RELEASE_TAG = "github.event.workflow_run.head_branch"


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())


def _tag_rules() -> list[str]:
    steps = _workflow()["jobs"]["build-and-push"]["steps"]
    meta = next(s for s in steps if str(s.get("uses", "")).startswith("docker/metadata-action@"))
    return [line.strip() for line in meta["with"]["tags"].splitlines() if line.strip()]


def _install_sh_components() -> list[str]:
    """The ``--components`` of the Dockerfile's install.sh RUN, continuation lines joined."""
    lines = DOCKERFILE.read_text().replace("\\\n", " ").splitlines()
    runs = [l for l in lines if l.startswith("RUN ") and "install.sh" in l and "--components" in l]
    assert len(runs) == 1, runs
    return re.search(r"--components\s+(\S+)", runs[0]).group(1).split(",")


def test_the_build_runs_after_publish_not_on_the_tag_push():
    wf = _workflow()
    on = wf.get("on", wf.get(True))      # YAML 1.1 reads a bare `on:` key as True
    assert "workflow_run" in on
    assert "push" not in on


def test_version_tags_are_read_from_the_release_tag():
    semver = [r for r in _tag_rules() if r.startswith("type=semver")]
    assert {p for r in semver for p in ("{{version}}", "{{major}}.{{minor}}") if p in r} == {
        "{{version}}", "{{major}}.{{minor}}"}
    for rule in semver:
        assert "value=${{ %s }}" % RELEASE_TAG in rule, rule


def test_latest_is_switched_on_by_the_release_tag():
    latest = [r for r in _tag_rules() if "value=latest" in r]
    assert len(latest) == 1
    assert "enable=${{ startsWith(%s, 'v') }}" % RELEASE_TAG in latest[0]


def test_no_tag_rule_reads_github_ref():
    for rule in _tag_rules():
        assert "github.ref" not in rule, rule


def test_image_installs_the_serving_quantize_and_bench_components():
    assert _install_sh_components() == ["core", "vllm", "chat", "picode", "quantize", "bench"]


def test_image_gets_accelerate_for_the_transformers_device_map():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert any(re.match(r"accelerate\b", dep) for dep in extras["quantize"]), extras["quantize"]
    assert "quantize" in _install_sh_components()
