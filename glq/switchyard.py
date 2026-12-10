"""NVIDIA's Switchyard router between pi and two models, for `glq-code --switchyard`.

Switchyard (https://github.com/NVIDIA-NeMo/Switchyard, Apache-2.0) is an OpenAI-compatible proxy
that picks a model per request. glq-code runs its `switchyard-server` (a Rust binary, built by
the installer's `switchyard` component) in one of two modes.

**review** (the default): one `passthrough` route per tier, `local` and `capable`. glq-code's
own proxy (`glq.switchyard_review`) sits between pi and the router, lets the local model answer
first, rates the answer through vLLM's `/v1/systemone`, and picks the route.

**judge**: a route of type `llm_classifier`, mode `capability`:

* the **local GLQ model** answers, and also **judges** each new user task: Switchyard asks it for
  `p_solve`, the chance that it (the efficient tier) finishes the whole task;
* when `p_solve` is below the threshold, that task goes to a **hosted model on OpenRouter**, the
  capable tier, and stays there through the tool calls that follow (`classify_trigger =
  "user_turn"`, keyed on the `x-session-id` header pi sends).

Two properties of Switchyard 0.4.0 shape everything below, both from its own docs
(`docs/routing_algorithms/llm_classifier_routing.md`, `docs/reference/toml_schema.md`):

* The judge's verdict must be JSON in the message `content`. Switchyard does not read
  `reasoning_content`, and a verdict it cannot parse sends the task to the capable tier — the
  paid one. So the judge runs with its family's reasoning turned off where the template allows
  (`tooling.judge_request`), and with room to reason first where it does not.
* With `fail_open = true` (the default) a judge timeout or failure also goes to the capable tier.

Nothing here writes the OpenRouter key anywhere. The routes file names the environment variable
(`api_key_env`), and the server inherits the environment glq-code was started with.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

#: The release glq-code is written and tested against. Pre-1.0, so a minor release may change
#: the routes schema or the CLI; `version_supported` accepts this minor only.
SWITCHYARD_VERSION = "0.4.0"
SERVER_BIN = "switchyard-server"
CARGO_INSTALL = f"cargo install --locked {SERVER_BIN} --version {SWITCHYARD_VERSION}"

#: The route's public model id: what pi sends as `model`, and pi's model id in its config.
ROUTE_ID = "switchyard"
#: Review mode's two passthrough routes. pi still asks for `ROUTE_ID`, from glq-code's review
#: proxy (`glq.switchyard_review`), which picks one of these per request.
LOCAL_ROUTE = "local"
CAPABLE_ROUTE = "capable"
#: `review`: the local model answers first and rates its own answer (the default).
#: `judge`: the local model judges each task before anyone answers it.
MODES = ("review", "judge")
DEFAULT_MODE = "review"
#: pi's provider name for the router, beside the `glq` one that reaches vLLM directly.
PI_PROVIDER = "switchyard"
DEFAULT_PORT = 4000
#: The lowest `p_solve` that keeps a task on the local model. Switchyard's documented example.
DEFAULT_THRESHOLD = 0.5

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_KEY_ENV = "OPENROUTER_API_KEY"
#: Public, no key needed: one GET per glq-code start, to check the model id before vLLM loads.
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

#: pi's provider-level `compat` for a Switchyard route, as Switchyard's pi guide gives it
#: (`docs/integrations/pi.md`, tested there with pi 0.84.3):
#:
#: * `supportsDeveloperRole: false` keeps pi's system prompt in the `system` role. pi itself
#:   turns the developer role off for OpenRouter models other than anthropic/ and openai/
#:   (pi-ai 0.85.1 `detectCompat`), and either tier may answer here.
#: * `sendSessionAffinityHeaders` + `sessionAffinityFormat: "openrouter"` make pi send its
#:   session id as `x-session-id` (pi-ai 0.85.1 `openai-completions.js` `createClient`), which
#:   Switchyard reads as the session id (`protocol/src/metadata.rs`). Without a session id,
#:   `classify_trigger = "user_turn"` judges every tool step instead of every user turn.
PI_COMPAT = {"supportsDeveloperRole": False,
             "sendSessionAffinityHeaders": True,
             "sessionAffinityFormat": "openrouter"}


def _glq_home() -> Path:
    return Path(os.environ.get("GLQ_HOME", Path.home() / ".glq"))


def routes_path() -> Path:
    return _glq_home() / "switchyard" / "routes.toml"


def log_path() -> Path:
    return _glq_home() / "switchyard.log"


def routing_log_path() -> Path:
    """One JSON record per routed call (model, target, tokens), appended across sessions."""
    return _glq_home() / "switchyard" / "routing.jsonl"


#: `SwitchyardServer.__init__` takes a `log_path` argument, which hides the function there.
_default_log_path = log_path


# ---- the binary -------------------------------------------------------------------------------

def find_server() -> Path | None:
    """`switchyard-server`, preferring cargo's own bin dir over PATH.

    `cargo install` puts it in `~/.cargo/bin`, and the installer bootstraps Rust without
    editing shell start-up files, so that directory is often not on PATH.
    """
    cargo_bin = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "bin" / SERVER_BIN
    if cargo_bin.is_file() and os.access(cargo_bin, os.X_OK):
        return cargo_bin
    found = shutil.which(SERVER_BIN)
    return Path(found) if found else None


def server_version(binary, run=subprocess.run) -> str | None:
    """The version `binary --version` reports (clap prints `switchyard-server 0.4.0`)."""
    try:
        proc = run([str(binary), "--version"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    m = re.search(r"\b(\d+\.\d+\.\d+)\b", proc.stdout or "")
    return m.group(1) if m else None


def version_supported(version: str | None) -> bool:
    if not version:
        return False
    return version.split(".")[:2] == SWITCHYARD_VERSION.split(".")[:2]


def dry_run(binary, config, env=None, run=subprocess.run) -> tuple[bool, str]:
    """Validate `config` with Switchyard's own loader, binding nothing.

    `--dry-run` parses the file, builds every route and checks each `api_key_env` names a
    non-empty variable, then prints `server OK: <route ids>`. Returns (ok, its output).
    """
    try:
        proc = run([str(binary), "--config", str(config), "--dry-run"],
                   capture_output=True, text=True, env=env, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    out = ((proc.stdout or "") + (proc.stderr or "")).strip()
    return proc.returncode == 0, out


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    """Does anything accept connections on `host:port`?"""
    try:
        with socket.create_connection((host, int(port)), timeout=1.0):
            return True
    except OSError:
        return False


# ---- the routes file --------------------------------------------------------------------------

_BARE_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


def _toml_value(v) -> str:
    """One TOML value. JSON's string escapes are a subset of TOML basic strings', so
    `json.dumps` quotes correctly; `ensure_ascii=False` keeps non-ASCII text as itself rather
    than as `\\ud83d` surrogate pairs, which TOML rejects."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError(f"TOML has no spelling for {v!r} here")
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, dict):
        if not v:
            return "{}"
        return "{ " + ", ".join(f"{_toml_key(k)} = {_toml_value(x)}"
                                for k, x in v.items()) + " }"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(f"no TOML value for {type(v).__name__}")


def _toml_key(k: str) -> str:
    return k if _BARE_KEY.match(k) else json.dumps(k, ensure_ascii=False)


def _table(name: str, fields: dict) -> list[str]:
    return [f"[{name}]", *(f"{_toml_key(k)} = {_toml_value(v)}" for k, v in fields.items()
                           if v is not None), ""]


def routes_toml(*, local_base_url: str, local_model: str, capable_model: str,
                mode: str = "judge", judge_body: dict | None = None,
                judge_max_tokens: int | None = None, threshold: float = DEFAULT_THRESHOLD,
                context_window: int | None = None,
                capable_base_url: str = OPENROUTER_BASE_URL,
                capable_key_env: str | None = OPENROUTER_KEY_ENV) -> str:
    """The routes file for one glq-code session.

    `judge` mode: `judge` and `local` are two targets on the same served model. Switchyard keeps
    per-target `extra_body`, so the judge's call can turn reasoning off while the answers keep
    it. Target names are what `/v1/stats` breaks calls down by, which is how the exit summary
    tells the two tiers apart even when both name one model id.

    `review` mode: one passthrough route per tier and no judge. glq-code's review proxy decides
    which route serves each request, and rates answers itself, so the threshold and the judge
    settings are not Switchyard's business there and are not written.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}, not {mode!r}")
    if mode == "judge":
        if judge_body is None or judge_max_tokens is None:
            raise ValueError("judge mode needs judge_body and judge_max_tokens")
        if not (isinstance(threshold, (int, float)) and 0.0 <= float(threshold) <= 1.0):
            raise ValueError(f"threshold must be between 0 and 1, not {threshold!r}")
    lines = ["# Written by glq-code --switchyard on every start. Pass --switchyard-config to",
             "# use a file of your own instead.",
             "schema_version = 1", ""]
    lines += _table("llm_clients.glq", {"format": "openai_chat", "base_url": local_base_url})
    lines += _table("llm_clients.openrouter", {"format": "openai_chat",
                                               "base_url": capable_base_url,
                                               "api_key_env": capable_key_env})
    lines += _table("targets.local", {"id": local_model, "llm_client": "glq"})
    window = int(context_window) if context_window else None
    if mode == "review":
        lines += _table("targets.capable", {"id": capable_model, "llm_client": "openrouter"})
        for route in (LOCAL_ROUTE, CAPABLE_ROUTE):
            lines += _table(f"routes.{route}", {"id": route, "type": "passthrough",
                                                "target": route, "context_window": window})
        return "\n".join(lines)
    lines += _table("targets.judge", {"id": local_model, "llm_client": "glq",
                                      "extra_body": dict(judge_body) or None})
    lines += _table("targets.capable", {"id": capable_model, "llm_client": "openrouter"})
    lines += _table(f"routes.{ROUTE_ID}", {
        "id": ROUTE_ID, "type": "llm_classifier", "mode": "capability",
        "classifier_target": "judge", "weak_target": "local", "strong_target": "capable",
        "base_threshold": float(threshold), "classify_trigger": "user_turn",
        "max_output_tokens": int(judge_max_tokens),
        "context_window": int(context_window) if context_window else None})
    return "\n".join(lines)


def write_routes(path, text: str) -> Path:
    """Write the routes file at mode 0600, through a temporary file so a reader never sees half
    of it. It holds no secret, but it does name the user's models and local endpoints."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    return path


# ---- OpenRouter's catalog and Switchyard's stats ------------------------------------------------

def _fetch_json(url: str):
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:                    # noqa: S310
        return json.load(r)


def openrouter_model(slug: str,
                     fetch=_fetch_json) -> tuple[str, int | None, bool, dict | None]:
    """`(status, context_length, supports_tools, reasoning)` for `slug` in OpenRouter's public
    catalog.

    status is "ok", "missing" (the catalog loaded and does not list it) or "unreachable" (no
    answer, or not the shape documented: `data[]` of `{id, context_length,
    supported_parameters}`). pi drives tools on every turn, so a model without `tools` in its
    supported parameters cannot serve as the capable tier.

    `reasoning` is the entry's `reasoning` block as the catalog gives it, e.g.
    `{"mandatory": false, "supported_efforts": ["max", "high", "low", "none"], ...}`
    (deepseek-v4.1-flash-1017, read 2026-12-10), or None. Review mode's proxy picks the effort
    for pi's thinking level from it (`switchyard_review.capable_body`).
    """
    try:
        doc = fetch(OPENROUTER_MODELS_URL)
        models = doc["data"]
        if not isinstance(models, list):
            raise ValueError("data is not a list")
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError):
        return "unreachable", None, False, None
    for m in models:
        if isinstance(m, dict) and m.get("id") == slug:
            ctx = m.get("context_length")
            tools = "tools" in (m.get("supported_parameters") or [])
            reasoning = m.get("reasoning") if isinstance(m.get("reasoning"), dict) else None
            return ("ok", (int(ctx) if isinstance(ctx, (int, float)) and ctx > 0 else None),
                    tools, reasoning)
    return "missing", None, False, None


def stats(base_url: str, fetch=_fetch_json) -> dict | None:
    """Switchyard's `/v1/stats` snapshot, or None when the server cannot be read."""
    try:
        doc = fetch(base_url.rstrip("/") + "/v1/stats")
    except (OSError, ValueError, urllib.error.URLError):
        return None
    return doc if isinstance(doc, dict) else None


def stats_line(snapshot: dict) -> str:
    """One line for the end of a session: answers per target, then judge calls.

    Per TARGET, not per model: `/v1/stats` keys `targets` by the routes file's target names,
    while its `models` view merges targets that share a model id (`docs/reference/
    toml_schema.md`), and the judge and the local tier always do.
    """
    targets = (snapshot or {}).get("targets") or {}
    judged = ((snapshot or {}).get("classifier") or {}).get("targets") or {}
    parts = []
    for name, t in targets.items():
        calls = int((t or {}).get("calls") or 0)
        model = (t or {}).get("model")
        label = f"{name} answered {calls} calls" if not parts else f"{name} {calls}"
        parts.append(f"{label} ({model})" if model else label)
    asked = sum(int((t or {}).get("calls") or 0) for t in judged.values())
    if not parts and not asked:
        return "switchyard: no calls were routed"
    line = "switchyard: " + ", ".join(parts)
    if asked:
        line += f"; the judge was asked {asked} times"
    return line


def health_ok(base_url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(base_url, timeout=timeout) as r:      # noqa: S310
            return 200 <= r.status < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False


# ---- the server process -------------------------------------------------------------------------

class SwitchyardServer:
    """Start `switchyard-server`, wait for `/health`, and end its process group on the way out.

    The same lifecycle as `supervisor.VllmSupervisor`, without the planning: a session of its
    own so `stop` can signal the group, a log FILE rather than a pipe (a pipe blocks the writer
    once ~64 KiB sit unread), and every external call injectable.

    Unlike the vLLM supervisor it never attaches to a server already on the port. A router
    someone else started may hold any routes, including paid models this session never named.
    """

    def __init__(self, *, binary, config, port: int = DEFAULT_PORT, host: str = "127.0.0.1",
                 log_path=None, routing_log=None, env=None,
                 spawn=subprocess.Popen, probe=health_ok, sleep=time.sleep,
                 monotonic=time.monotonic, killpg=os.killpg, getpgid=os.getpgid,
                 timeout: float = 30.0, out=None):
        self.binary, self.config = str(binary), str(config)
        self.host, self.port = host, int(port)
        self.log_path = Path(log_path) if log_path else _default_log_path()
        self.routing_log = Path(routing_log) if routing_log else routing_log_path()
        self.env = env
        self._spawn, self._probe, self._sleep = spawn, probe, sleep
        self._monotonic, self._killpg, self._getpgid = monotonic, killpg, getpgid
        self.timeout = float(timeout)
        self._out = out if out is not None else sys.stderr
        self.proc = None
        self._log_fh = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def argv(self) -> list[str]:
        return [self.binary, "--config", self.config, "--host", self.host,
                "--port", str(self.port), "--routing-log-file", str(self.routing_log)]

    def start(self) -> None:
        health = self.base_url + "/health"
        if self._probe(health):
            raise RuntimeError(
                f"a Switchyard server is already answering on {self.base_url}. glq-code does "
                f"not reuse it: its routes may name other models. Stop it, or pass "
                f"--switchyard-port for another port.")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.routing_log.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(self.log_path, "w", buffering=1)
        self.proc = self._spawn(self.argv(), stdout=self._log_fh, stderr=subprocess.STDOUT,
                                env=self.env, start_new_session=True)
        try:
            self._wait_until_ready(health)
        except BaseException:
            self.stop()
            raise

    def _wait_until_ready(self, health: str) -> None:
        started = self._monotonic()
        while True:
            rc = self.proc.poll()
            if rc is not None:
                raise RuntimeError(f"switchyard-server exited with status {rc} before it was "
                                   f"ready.\n{self._tail()}")
            if self._probe(health):
                return
            if self._monotonic() - started >= self.timeout:
                raise RuntimeError(f"switchyard-server did not answer {health} within "
                                   f"{self.timeout:.0f}s.\n{self._tail()}")
            self._sleep(0.25)

    def _tail(self, keep: int = 20) -> str:
        try:
            with open(self.log_path, errors="replace") as fh:
                lines = deque((ln.rstrip("\n") for ln in fh if ln.strip()), maxlen=keep)
        except OSError:
            lines = deque()
        body = "\n".join(lines) or "(switchyard-server produced no output)"
        return f"{body}\n\nFull log: {self.log_path}"

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None:
            self._signal(proc, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except Exception:                   # noqa: BLE001 - TimeoutExpired, or a fake's
                self._signal(proc, signal.SIGKILL)
                try:
                    proc.wait(timeout=5)
                except Exception:               # noqa: BLE001 - nothing further to do
                    pass
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except OSError:
                pass
            self._log_fh = None

    def _signal(self, proc, sig) -> None:
        """The group when the child leads one (it was spawned with its own session); the child
        alone otherwise — never a group this process does not own."""
        try:
            if self._getpgid(proc.pid) == proc.pid:
                self._killpg(proc.pid, sig)
                return
        except (OSError, ProcessLookupError):
            pass
        proc.kill() if sig == signal.SIGKILL else proc.terminate()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *_exc):
        self.stop()
        return False
