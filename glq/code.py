"""Run the pi coding agent against a supervised, tool-calling-correct vLLM server.

The manual sequence this replaces failed four separate ways in one evening: `pi` only
resolves after sourcing nvm (and a dropped dot makes Ubuntu suggest the unrelated
Raspberry-Pi package), the server needs `--enable-auto-tool-choice` plus a parser that
matches the model's tool markup (hermes silently mangles gemma-4's), gemma-4 needs an
external tool template that is in neither the checkpoint nor the vLLM wheel, and
`~/.pi/agent/models.json` has to agree with what is being served.

Same architecture as glq-chat: `VllmSupervisor` owns the server's lifetime, pi is the
foreground, and quitting pi frees the GPU — which matters more here than in the chat,
because coding sessions are long and people walk away from them.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

from glq import fit
from glq import switchyard as sy
from glq import switchyard_rater as swrt
from glq import switchyard_review as swr
from glq.chat import (DEFAULT_BASE_URL, _available_ram_bytes, _gpu_name,
                      _installed_config, _model_max_len, _ram_bytes,
                      _server_port, _swap_bytes, _vram_bytes, add_dspark_flags,
                      checkpoint_mtp, checkpoint_offload_bytes, default_model,
                      dspark_kwargs, positive_seconds, resolve_mtp_tokens,
                      sizing_weights_bytes)
from glq.installer.configure import pi_max_tokens, write_pi_models
from glq.installer.discovery import DiscoveryError, cached_discover
from glq.installer.prompt import open_tty, select_model
from glq.installer.recommend import PREFERRED_FAMILIES
from glq.supervisor import (DEFAULT_READY_TIMEOUT,
                            WINDOW_OFFLOAD_MAX_EXTRA_GIB, VllmSupervisor,
                            _compute_cap)
from glq.tooling import (ensure_gemma4_template, judge_request, pi_adapter,
                         pi_model_fields, plugin_vllm, required_plugin,
                         role_serve_args, serving_gpus, unsupported_gpu)

#: The window a coding session falls back to when the card cannot be sized — a CPU box, or
#: a `--model` whose config we could not read. A coding agent carries file contents, diffs
#: and multi-turn tool results, so glq-chat's 8192 is a conversation, not a working set.
#:
#: This stays small deliberately. It is a FLOOR, not a target: the supervisor tiers up from
#: here to the model's declared maximum when it knows the VRAM, and raising the floor itself
#: would hand a CPU server a quarter-million-token window against an 8 GiB pool.
DEFAULT_CODE_MAX_MODEL_LEN = 16384

#: pi issues one request at a time, so one stream is both what the server should admit and
#: what the window should be priced at. The chat default of 16 (priced at 8) describes a
#: server nobody is running here, and it is expensive: the same 96 GB card and checkpoint
#: reach 131072 at eight streams and the model's full 262144 at one, because the window's KV
#: cost is multiplied by the concurrency it must hold.
#:
#: The cost of 1 is that a second client — glq-chat pointed at this server, say — queues
#: instead of batching. Correct for an agent, and `--max-num-seqs` re-prices the window with
#: it for anyone who wants otherwise.
DEFAULT_CODE_MAX_NUM_SEQS = 1


def _find_pi() -> Path | None:
    """The pi binary, preferring nvm's node installs over PATH.

    Order matters: a bare `which pi` can resolve the unrelated Raspberry-Pi `pi` from
    apt/snap — exactly what Ubuntu suggests installing when the real one is missing.
    Newest node version first, matching what `nvm use default` would put on PATH.
    """
    candidates = sorted(glob.glob(str(Path.home() / ".nvm" / "versions" / "node"
                                      / "*" / "bin" / "pi")), reverse=True)
    if candidates:
        return Path(candidates[0])
    found = shutil.which("pi")
    return Path(found) if found else None


def _run_pi(cmd, env) -> int:
    return subprocess.call(cmd, env=env)


def _download_adapter(adapter) -> str:
    """The local snapshot of `adapter` at its pinned revision, downloading it if needed.

    Only the files vLLM reads (`adapter.files`), into the usual Hugging Face cache. vLLM then
    gets the path, so it serves exactly this revision and never fetches the adapter itself.
    """
    from huggingface_hub import snapshot_download
    return snapshot_download(adapter.repo, revision=adapter.revision,
                             allow_patterns=list(adapter.files))


def _serves_adapter(base_url: str, name: str) -> bool | None:
    """Does the server at `base_url` serve `name` as a LoRA? None when /models cannot be read.

    vLLM lists a LoRA with its base model as `parent` and a base model with none. The adapter
    takes the checkpoint's own id, so a server we did not start that serves only the base
    model would answer pi with the base, silently: this is how glq-code tells them apart.
    """
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=5) as r:
            cards = json.load(r).get("data") or []
    except (OSError, ValueError):
        return None
    return any(c.get("id") == name and c.get("parent") for c in cards)


#: Worked examples, because the `--` convention lived in one `help=` string on a positional
#: and the README never showed a glq-code command line at all.
_EPILOG = """examples:
  glq-code                               serve, and start a fresh pi session
  glq-code -- --continue                 = pi --continue   (resume the last session)
  glq-code -- --resume                   = pi --resume     (pick a session to resume)
  glq-code --max-model-len 65536 -- -c   glq-code's own flags first, pi's after `--`
  glq-code --switchyard --switchyard-model <openrouter id>
                                         the local model answers first and rates its
                                         own answer; a probably-wrong answer, a
                                         stuck turn, or a message asking for the
                                         capable model goes to the OpenRouter model
                                         (needs OPENROUTER_API_KEY)

Everything after `--` is handed to pi verbatim; run `pi --help` for its flags. Note they
take two dashes or one letter -- `--resume` or `-r`, never `-resume`."""


class _PiAwareParser(argparse.ArgumentParser):
    """argparse, plus a hint that names the `--` separator when a pi flag was meant.

    `nargs=REMAINDER` cannot absorb a leading-dash token: argparse's option branch claims it
    first, so `glq-code --continue` exits 2 on `unrecognized arguments: --continue` and leaves
    the reader to guess that a separator exists. This appends the fix to exactly that message.

    Conditional on the extras looking like flags, deliberately. A hint on every parse failure
    is standing noise, and standing noise trains a reader past the error that matters -- the
    same reasoning `spot_scout.partition_scannable` records for `AuthFailure`.
    """

    def error(self, message):                                   # noqa: D102 - argparse hook
        if message.startswith("unrecognized arguments:"):
            flags = [a for a in message.split(":", 1)[1].split() if a.startswith("-")]
            if flags:
                message = (f"{message}\n  pi's own flags go after a `--` separator:  "
                           f"glq-code -- {' '.join(flags)}")
        super().error(message)


def _plugin_installed(module: str) -> bool:
    """Is this plugin importable? Asked WITHOUT importing it.

    Importing `aleph_alpha_inference` runs its registration side effects —
    `ModelRegistry.register_model`, `AutoConfig.register`, and two parser registrations —
    which is not something a *check* gets to do, least of all one that may be followed by a
    refusal. `find_spec` answers presence from the module finders alone.

    Reached through `importlib.util` rather than a `from` import so tests can patch the
    lookup on this module without touching every other import in the process.
    """
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):       # a broken or namespace-shadowed install
        return False


def _installed_vllm():
    """The installed vLLM version string, or None. Cosmetic — it only makes a pin mismatch
    self-evident in the plugin-guard message."""
    try:
        from importlib.metadata import version
        return version("vllm")
    except Exception:                       # noqa: BLE001 - absent, or metadata unreadable
        return None


def _fit_device():
    """The backend to judge checkpoints against, resolved ONCE per invocation.

    Separate function so `fit_ranked` is not asked to probe per checkpoint: `detect_device`
    reads wheel metadata and can shell out to nvidia-smi, and paying that for each entry in
    the menu is a slow start nobody would attribute to the picker.
    """
    from glq.supervisor import detect_device
    return detect_device()


def _pick_model(cfg, *, current=None):
    """`(repo_id, chosen_by_a_human)`, or `(None, why_not)` when nothing can be offered.

    The curated collection, filtered to families this command can actually serve, ranked
    against this machine with the serve-time math, and offered through the installer's own
    `select_model` — which with no terminal answers without prompting, so CI and
    `curl | bash` need no separate path.
    """
    try:
        checkpoints = cached_discover()
    except DiscoveryError as exc:
        return None, str(exc)

    # BEFORE ranking, not after. `fit_ranked` marks one entry of the list it is handed as
    # recommended; filtering afterwards would strip that mark whenever the recommendation
    # happened to be an unsupported family, and `select_model` then defaults to index 1 —
    # the largest entry. A wrong default that still looks like a considered one.
    #
    # The filter itself is not optional: `role_serve_args(…, "code")` is what decides, the
    # same call `main` refuses on, and glq-code exits 2 on anything it does not know. In the
    # live collection the two entries it removes are the SmolLM2 pair, which are also the
    # smallest and most inviting.
    # Both halves of "can this command actually serve it": a known tool parser, AND any
    # plugin that family needs. Offering an entry the guard below would immediately refuse
    # is the same inconsistency this filter exists to prevent — a menu that lies. Latent
    # rather than active today, since no Kolibri build is in the start-here collection.
    # A family that serves on some GPUs only (Kolibri 1.1) is a third half, for the same reason.
    _cap = []

    def _gpu_ok(rid):
        if not serving_gpus(rid):
            return True
        if not _cap:
            _cap.append(_compute_cap())
        return unsupported_gpu(rid, _cap[0]) is None

    def _servable(rid):
        if role_serve_args(rid, "code") is None:
            return False
        plug = required_plugin(rid)
        return (plug is None or _plugin_installed(plug[0])) and _gpu_ok(rid)

    offerable = [c for c in checkpoints if _servable(c.repo_id)]
    if not offerable:
        return None, ("the published collection has nothing this command can serve "
                      "(no known tool-calling setup, or a missing vLLM plugin, for "
                      "every entry)")

    ranked = fit.fit_ranked(
        offerable, vram_bytes=_vram_bytes(), ram_bytes=_ram_bytes(),
        swap_bytes=_swap_bytes(), prefer_family=PREFERRED_FAMILIES.get("code"),
        concurrency=DEFAULT_CODE_MAX_NUM_SEQS, floor=DEFAULT_CODE_MAX_MODEL_LEN,
        window_extra_gib=WINDOW_OFFLOAD_MAX_EXTRA_GIB, device=_fit_device())

    tty = open_tty()
    try:
        picked = select_model(ranked, tty=tty)
    finally:
        if tty is not None:
            try:
                tty.close()
            except Exception:                   # noqa: BLE001 - closing is best-effort
                pass
    # A pick made at a prompt is CONSENT: `select_model` deliberately warns and obeys on an
    # entry that may not fit, so a fit check that then refused the choice would make the menu
    # a liar. Only an unattended auto-pick stays subject to the gate.
    #
    # `select_model` returns a Checkpoint, not an id.
    return picked.repo_id, tty is not None


def _unit_interval(text: str) -> float:
    """argparse type for `--switchyard-threshold`: a probability, 0 to 1 inclusive."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0.0 <= value <= 1.0:                 # NaN fails both comparisons, so it lands here
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return value


def _tcp_port(text: str) -> int:
    """argparse type for `--switchyard-port`."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a port number") from None
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError(f"{value} is outside 1-65535")
    return value


_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
_SWITCHYARD_SETTINGS = ("switchyard_model", "switchyard_threshold", "switchyard_port",
                        "switchyard_config", "switchyard_mode", "switchyard_rater")


def _own_routes(path: Path, mode: str = "judge"):
    """`(context_window | None, None)` for a routes file of the user's, or `(None, error)`.

    Only what glq-code itself depends on is checked here. In judge mode pi asks Switchyard for
    the model `switchyard`; in review mode glq-code's proxy asks for `local` and `capable`. The
    file needs routes of those ids, and pi's window is the smallest they declare. Everything
    else is Switchyard's dry run.
    """
    try:
        doc = tomllib.loads(path.read_text())
    except OSError as exc:
        return None, f"cannot read the routes file {path}: {exc.strerror or exc}"
    except tomllib.TOMLDecodeError as exc:
        return None, f"the routes file {path} is not valid TOML: {exc}"
    routes = doc.get("routes") if isinstance(doc.get("routes"), dict) else {}
    wanted = (sy.LOCAL_ROUTE, sy.CAPABLE_ROUTE) if mode == "review" else (sy.ROUTE_ID,)
    windows = []
    for rid in wanted:
        route = next((r for r in routes.values()
                      if isinstance(r, dict) and r.get("id") == rid), None)
        if route is None:
            if mode == "review":
                why = (f'  In review mode glq-code sends each request to the route "'
                       f'{sy.LOCAL_ROUTE}" or "{sy.CAPABLE_ROUTE}".\n  For a file with a '
                       f'"{sy.ROUTE_ID}" route of your own, pass --switchyard-mode judge.')
            else:
                why = (f'  pi asks Switchyard for the model "{sy.ROUTE_ID}", so glq-code needs '
                       f"a route of that id.")
            return None, f'the routes file {path} has no route with id = "{rid}".\n{why}'
        ctx = route.get("context_window")
        if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
            windows.append(ctx)
    return (min(windows) if windows else None), None


def _switchyard_preflight(args, cfg):
    """Everything `--switchyard` needs, checked before vLLM loads: `(plan, None)` or
    `(None, error)`.

    Each of these would otherwise fail after minutes of weight loading, or worse, quietly: a
    capable-tier id OpenRouter does not list fails every escalated task, and only those.
    """
    mode = args.switchyard_mode or cfg.get("switchyard_mode") or sy.DEFAULT_MODE
    if mode not in sy.MODES:
        return None, (f"switchyard_mode in glq's config.json is {mode!r}; it must be one of "
                      f"{', '.join(sy.MODES)}.")
    # Who rates review mode's answers (`glq.switchyard_rater`). The judge is the router's own.
    if args.switchyard_rater is not None and mode != "review":
        return None, ("--switchyard-rater applies to review mode only: in judge mode the "
                      "served model judges each task itself.")
    rater = args.switchyard_rater or cfg.get("switchyard_rater") or swrt.DEFAULT_CHOICE
    if rater not in swrt.CHOICES:
        return None, (f"switchyard_rater in glq's config.json is {rater!r}; it must be one of "
                      f"{', '.join(swrt.CHOICES)}.")
    own = Path(args.switchyard_config).expanduser() if args.switchyard_config else None
    slug = ctx = None
    if own is not None:
        # Review mode's threshold is glq-code's own (the proxy rates answers), so it goes
        # beside your file. The judge's threshold is a line in the file, so a flag would be
        # ignored there.
        clashes = [("--switchyard-model", args.switchyard_model)]
        if mode == "judge":
            clashes.append(("--switchyard-threshold", args.switchyard_threshold))
        for flag, value in clashes:
            if value is not None:
                what = ("the models and the threshold come" if mode == "judge"
                        else "the models come")
                return None, (f"{flag} cannot be combined with --switchyard-config: {what} "
                              f"from your routes file ({own}).")
        ctx, err = _own_routes(own, mode)
        if err:
            return None, err
    else:
        slug = args.switchyard_model or cfg.get("switchyard_model")
        if not slug:
            return None, ("--switchyard needs the OpenRouter model to send a task to when the "
                          "local model rates it beyond itself.\n  Pass --switchyard-model <id>, "
                          "with an id from https://openrouter.ai/models, or set "
                          "switchyard_model in glq's config.json.\n  There is no default: "
                          "models bill differently.")
        if not (os.environ.get(sy.OPENROUTER_KEY_ENV) or "").strip():
            key = sy.OPENROUTER_KEY_ENV
            return None, (f"{key} is not set. Switchyard reads it from the environment glq-code "
                          f"starts it with; glq-code never writes it to disk.\n"
                          f"  read -rs {key} && export {key}    # keeps it out of shell history")

    binary = sy.find_server()
    if binary is None:
        return None, (f"{sy.SERVER_BIN} is not installed. Install the switchyard component:\n"
                      f"  glq-setup --components switchyard\n"
                      f"or build it with Rust 1.96.1 or newer:\n  {sy.CARGO_INSTALL}")
    version = sy.server_version(binary)
    if not sy.version_supported(version):
        return None, (f"{binary} reports version {version or '(unreadable)'}; glq-code is written "
                      f"for Switchyard {sy.SWITCHYARD_VERSION}, and before 1.0 a minor release "
                      f"may change the routes file.\n  {sy.CARGO_INSTALL}")

    port = args.switchyard_port or sy.DEFAULT_PORT
    vllm = urlparse(args.base_url)
    if port == _server_port(args.base_url) and (vllm.hostname or "") in _LOCAL_HOSTS:
        return None, (f"--switchyard-port {port} is vLLM's port ({args.base_url}); pick "
                      f"another.")
    if sy.port_in_use(port):
        return None, (f"something already answers on 127.0.0.1:{port}. glq-code starts its own "
                      f"router and never reuses one; pass --switchyard-port <free port>.")

    # The capable model's `reasoning` block from the same catalog read: review mode's proxy
    # turns pi's thinking level into one of the efforts it lists.
    reasoning = None
    if slug:
        status, ctx, tools, reasoning = sy.openrouter_model(slug)
        if status == "missing":
            return None, (f"OpenRouter's catalog does not list {slug}. Model ids are on "
                          f"https://openrouter.ai/models, in the provider/name form.")
        if status == "ok" and not tools:
            return None, (f"{slug} does not take tool calls on OpenRouter (`tools` is not among "
                          f"its supported parameters), and pi sends tools on every turn.")
        if status == "unreachable":
            level = (" and pi's thinking level does not reach it (the efforts it takes are "
                     "unknown)," if mode == "review" else "")
            print(f"  warning: could not check {slug} against OpenRouter's catalog "
                  f"({sy.OPENROUTER_MODELS_URL}).\n  Going on with the id as given;{level} pi's "
                  f"window is the local model's alone.", file=sys.stderr)

    threshold = (args.switchyard_threshold if args.switchyard_threshold is not None
                 else sy.DEFAULT_THRESHOLD)
    return SimpleNamespace(binary=binary, slug=slug, ctx=ctx, port=port, threshold=threshold,
                           own=own, mode=mode, rater=rater, reasoning=reasoning), None


def _review_banner(plan, router, *, model, cfg_path, window, rater=None, rater_sup=None,
                   rater_note=""):
    """Review mode, said once before vLLM loads."""
    capable = plan.slug or "the capable route"
    head = (f"  switchyard: pi -> glq-code's review proxy -> {router.base_url}/v1, routes "
            f"\"{sy.LOCAL_ROUTE}\" and \"{sy.CAPABLE_ROUTE}\"")
    if rater is not None:
        rates = ["             answers first; its final answers are rated by",
                 f"    rater    {rater.repo}, through /v1/systemone",
                 f"             a second vLLM server on {rater_sup.base_url}, started first; "
                 f"{rater.reserved_bytes / 2**30:.2f} GiB",
                 f"             of the card is reserved for it. Log: {rater_sup.log_path}"]
        who = "the rater"
    else:
        rates = ["             answers first, then rates its own final answer through "
                 "/v1/systemone"]
        if rater_note:
            rates.append(f"             ({rater_note})")
        who = "the local model"
    if plan.own is not None:
        lines = [f"{head}, from your routes file {cfg_path}.",
                 "  glq-code did not check which models it names or what they cost.",
                 f"    local    {model}", *rates]
    else:
        lines = [f"{head}.",
                 f"    local    {model}", *rates,
                 f"    capable  {plan.slug} on OpenRouter, billed to your OpenRouter account",
                 f"  routes: {cfg_path}"]
    lines += [
        f"  An answer stays local when {who} rates P(solved) >= {plan.threshold}. "
        f"Below that,",
        f"  the same request goes to {capable}, which keeps the turn until your next message.",
        f"  So does a turn that repeats one tool call {swr.REPEAT_LIMIT} times, or is rated "
        f"stuck {swr.STUCK_CONFIRM} times in a row",
        f"  (asked from step {swr.STUCK_FROM}, every {swr.STUCK_EVERY} steps), or that opens "
        f"with a message of yours",
        f"  that asks for the capable model, as {who} rates it before the local model starts",
        f"  (P(asked) >= {swr.ASKED_P}). A rating that fails keeps the local answer.",
        f"  router log: {sy.log_path()}   routing log: {sy.routing_log_path()}",
        f"  review log: {swr.log_path()}",
        f"  pi window: {window} tokens"]
    print("\n".join(lines), file=sys.stderr)


def _switchyard_banner(plan, router, *, model, cfg_path, judge_tokens, judge_off, window):
    """What the router will do with this session, said once before vLLM loads."""
    head = f"  switchyard: pi -> {router.base_url}/v1, route \"{sy.ROUTE_ID}\""
    if plan.own is not None:
        lines = [f"{head}, from your routes file {cfg_path}.",
                 "  glq-code did not check which models it names or what they cost."]
    else:
        judge = ("reasoning off for the verdict" if judge_off else
                 f"it reasons before its verdict: up to {judge_tokens} tokens per new task")
        lines = [f"{head}.",
                 f"    local    {model}",
                 f"             answers, and judges each new task ({judge})",
                 f"    capable  {plan.slug} on OpenRouter, billed to your OpenRouter account",
                 f"  A task stays local when the judge rates p_solve >= {plan.threshold}. A "
                 f"verdict it cannot read,",
                 f"  or a judge that fails, sends the task to {plan.slug}.",
                 f"  routes: {cfg_path}"]
    lines.append(f"  router log: {sy.log_path()}   routing log: {sy.routing_log_path()}")
    lines.append(f"  pi window: {window} tokens")
    print("\n".join(lines), file=sys.stderr)


def main(argv=None) -> int:
    cfg = _installed_config()
    # allow_abbrev=False because prefix matching SILENTLY redirects abbreviated pi flags into
    # glq-code's own options, and several are unique prefixes: `--c` -> --cpu-offload-gb (which
    # then eats the next token as its int), `--r`/`--re` -> --ready-timeout (likewise),
    # `--v` -> --verbose (pi never gets it), `--no-s` -> --no-serve (vLLM is not started at
    # all). `glq-code --c 3` parsed cleanly and did the wrong thing, which is the failure class
    # this project treats as worst. Off, each of those becomes an error the hint explains.
    #
    # The cost is that glq-code's own flags must now be spelled in full: `--max-model` used to
    # work and no longer does.
    p = _PiAwareParser(description=__doc__.splitlines()[0], epilog=_EPILOG,
                       allow_abbrev=False,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    # default=None, resolved after parsing, because "the user named a model" and "the
    # installer's config named one" must behave differently: an explicit --model is honoured
    # and fit-checked, a config default that no longer fits falls through to the picker.
    # Sharing one default made the two indistinguishable.
    p.add_argument("--model", default=None,
                   help="checkpoint to serve (default: the installer's code pick, then its "
                        "generic one, then an interactive picker)")
    p.add_argument("--base-url", default=cfg.get("base_url", DEFAULT_BASE_URL))
    p.add_argument("--gpu-memory-utilization", type=float, default=None,
                   help="fraction of VRAM vLLM may reserve (default: sized from the "
                        "checkpoint)")
    # The plan now sizes this for the window as well as for the card, so this flag is the
    # override for what the policy cannot see -- a long session that will never fill the
    # context (`0` keeps every token fast), or a card where the measured PCIe cost is worse
    # than the g7 figures behind WINDOW_OFFLOAD_MAX_EXTRA_GIB.
    p.add_argument("--cpu-offload-gb", type=int, default=None, metavar="N",
                   help="GiB of MoE experts to keep in host RAM, overriding the plan "
                        "(0 = none; raising it buys context and costs PCIe decode time)")
    p.add_argument("--max-model-len", type=int, default=None,
                   help=f"context window to serve (default: sized from VRAM headroom, "
                        f"floor {DEFAULT_CODE_MAX_MODEL_LEN} — a coding agent carries "
                        f"file contents and diffs; pass a number to pin it)")
    p.add_argument("--max-num-seqs", type=int, default=None,
                   help="concurrent sequences (default: 16 on GPU, 4 on the CPU backend)")
    p.add_argument("--mtp", type=int, default=None, metavar="N",
                   help="speculate N draft tokens per step with the checkpoint's MTP draft "
                        "head (default OFF). Which N wins is hardware-dependent: 1 beat 3 on "
                        "an L4, 3 beat 1 on a 32 GiB Blackwell. Output is NOT byte-identical "
                        "with speculation on, even at temperature 0.")
    add_dspark_flags(p)
    p.add_argument("--pi-adapter", action="store_true",
                   help="serve the LoRA adapter trained to drive pi on top of the checkpoint "
                        "(Qwen3.8-27B and Arete-27B: harness-hub/Qwen3.8-27B-pi-adapted), served "
                        "under the checkpoint's own id (the base model as <model>-base) with its "
                        "trained sampling and pi's reasoning levels; it was trained with "
                        "thinking off (/thinking off). Default OFF: it was "
                        "trained on Qwen3.8-27B's bf16 weights and has not been evaluated on "
                        "these builds.")
    # Off unless asked for by name: the router can send work to a paid model. Every other
    # --switchyard-* flag is refused without it, rather than quietly ignored.
    p.add_argument("--switchyard", action="store_true",
                   help="route pi through NVIDIA's Switchyard: the served model answers first "
                        "and rates its own answer, and a probably-wrong answer, a stuck turn, "
                        "or a message asking for the capable model goes to "
                        "--switchyard-model on OpenRouter (billed there; needs "
                        "OPENROUTER_API_KEY and the switchyard component)")
    p.add_argument("--switchyard-mode", choices=sy.MODES, default=None,
                   help=f"review: the local model answers, then rates its answer through "
                        f"/v1/systemone (default). judge: it judges each task before anyone "
                        f"answers. Or switchyard_mode in glq's config.json")
    p.add_argument("--switchyard-model", default=None, metavar="ID",
                   help="the OpenRouter model id for tasks the local model hands on (no "
                        "default; or switchyard_model in glq's config.json)")
    p.add_argument("--switchyard-threshold", type=_unit_interval, default=None, metavar="P",
                   help=f"review: the lowest P(solved) that keeps a local answer. judge: the "
                        f"lowest p_solve that keeps a task local (default "
                        f"{sy.DEFAULT_THRESHOLD}; higher sends more to OpenRouter)")
    p.add_argument("--switchyard-port", type=_tcp_port, default=None, metavar="PORT",
                   help=f"the router's port on 127.0.0.1 (default {sy.DEFAULT_PORT})")
    p.add_argument("--switchyard-rater", choices=swrt.CHOICES, default=None,
                   help="review: who rates the answers. auto (default): above 24 GiB a "
                        "clef-flash GLQ build on a second vLLM server, where the worker still "
                        "fits beside it, otherwise the served model itself. self: always the "
                        "served model. clef: the second server or refuse. Or switchyard_rater "
                        "in glq's config.json")
    p.add_argument("--switchyard-config", default=None, metavar="PATH",
                   help=f"serve your own Switchyard routes file instead of the generated one; "
                        f"review mode needs routes with id = \"{sy.LOCAL_ROUTE}\" and "
                        f"\"{sy.CAPABLE_ROUTE}\", judge mode one with id = \"{sy.ROUTE_ID}\"")
    p.add_argument("--ready-timeout", type=positive_seconds,
                   default=DEFAULT_READY_TIMEOUT, metavar="SECONDS")
    p.add_argument("--no-serve", dest="serve", action="store_false",
                   help="do not start vLLM; attach to a server you started yourself")
    p.add_argument("--force", action="store_true",
                   help="serve a checkpoint this machine was measured too small for "
                        "(vLLM will most likely fail during the weight load)")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("pi_args", nargs=argparse.REMAINDER,
                   help="everything after `--` goes to pi verbatim")
    args = p.parse_args(argv)

    if not args.switchyard:
        _given = [f"--{k.replace('_', '-')}" for k in _SWITCHYARD_SETTINGS
                  if getattr(args, k) is not None]
        if _given:
            print(f"error: {', '.join(_given)} only applies with --switchyard, which is off "
                  f"unless named:\n  the router can send work to a paid model.",
                  file=sys.stderr)
            return 2

    explicit_model = args.model is not None
    picked_interactively = False
    if not explicit_model:
        args.model = default_model(cfg, "code")
        if not args.model:
            # No flag and no config: offer the collection instead of refusing. With no
            # terminal this still answers — `select_model` returns the recommendation — so
            # a scripted or `curl | bash` invocation never blocks on a prompt.
            args.model, picked_interactively = _pick_model(cfg)
            if not args.model:
                print("error: no model to serve — pass --model <repo-id> or run the "
                      f"installer\n  ({picked_interactively})", file=sys.stderr)
                return 2

    # Both guards run BEFORE the supervisor: starting vLLM costs minutes of weight
    # loading, all wasted if the agent cannot run or the parser would be wrong.
    pi = _find_pi()
    if pi is None:
        print("error: the pi coding agent is not installed. Install the picode "
              "component:\n  glq-setup --components picode   (or re-run install.sh "
              "and pick it)", file=sys.stderr)
        return 3

    # Tool calling plus the model card's sampling, from the profile table (`tooling.PROFILES`)
    # through the one composition glq-code shares with the installer's printed command. The
    # sampling is pinned server-side because pi cannot send `top_k` at all (not an OpenAI
    # field, and the pi config has no slot for it).
    tool_args = role_serve_args(args.model, "code")
    if tool_args is None:
        print(f"error: no known tool-calling setup for {args.model}. A wrong parser "
              f"fails silently\n(tool calls that never parse), so glq-code refuses to "
              f"guess. Supported families:\ngemma-4, SmolLM3, Qwen (and the Qwen fine-tune "
              f"Arete-27B), Kolibri 1, Nemotron 3.5, GLM-5.3.",
              file=sys.stderr)
        return 2

    # The pi adapter, refused here with the other cheap guards: an adapter trained on another
    # family's weights is meaningless. A draft model does not apply the LoRA (vLLM 0.33's
    # LoRA config says so), so it drafts for the base model and the target verifies with the
    # adapter: output stays the adapter's, and only acceptance pays. That was measured for
    # DSpark on Arete-27B 4 bpw (36.0% accepted at depth 3, 32.8 -> 55-60 tok/s;
    # benchmarks/arete_pi_adapter/), never for MTP, so --mtp stays refused.
    adapter = None
    if args.pi_adapter:
        adapter = pi_adapter(args.model)
        if adapter is None:
            print(f"error: no pi adapter is known for {args.model}. The one glq-code serves "
                  f"was trained on Qwen3.8-27B,\nso --pi-adapter applies to Qwen3.8-27B and "
                  f"its fine-tune Arete-27B only.", file=sys.stderr)
            return 2
        if args.mtp:
            print("error: --pi-adapter cannot be combined with --mtp: the MTP head does not "
                  "apply the adapter,\nand that pairing has not been run. --dspark has been "
                  "run with the adapter;\npass --draft-model <repo> --dspark to speculate.",
                  file=sys.stderr)
            return 2

    # Some families need a third-party vLLM plugin as well as glq. Guarded here, with the
    # other pre-supervisor guards, for the same reason: without it vLLM fails at startup
    # with an unknown-architecture or unknown-parser error — minutes into a multi-GiB weight
    # load, naming neither the plugin nor how to get it.
    _plugin = required_plugin(args.model)
    if _plugin is not None and not _plugin_installed(_plugin[0]):
        _mod, _pip = _plugin
        _pin = plugin_vllm(args.model)
        # Comment column derived from the longer command, so the two lines stay aligned
        # whatever the pip string is — a hardcoded pad drifts the moment it changes.
        _cmds = [(_pip, f"also installs the vLLM it supports ({_pin})"),
                 ("pip install glq", "kernels only; does not move vLLM")]
        _w = max(len(c) for c, _ in _cmds)
        _lines = "\n".join(f"  {c.ljust(_w)}   # {note}" for c, note in _cmds)
        _parser = (tool_args[tool_args.index("--tool-call-parser") + 1]
                   if "--tool-call-parser" in tool_args else "family's")
        print(f"error: {args.model} needs a vLLM plugin that is not installed.\n"
              f"       vLLM has no built-in implementation of this model, and the {_parser}\n"
              f"       tool and reasoning parsers are registered by the plugin, not by vLLM.\n"
              f"\n{_lines}\n\n"
              f"       That order matters: the `glq[vllm]` extra could pull a vLLM outside\n"
              f"       the plugin's {_pin} pin.\n"
              f"       Installed now: vllm {_installed_vllm() or 'not found'}.",
              file=sys.stderr)
        return 2

    # A family whose plugin serves only some GPUs (Kolibri 1.1: compute capability 9.0 or
    # 10.x). The plugin raises at model load, after the download; this asks nvidia-smi first.
    # Only when serving: an attached server is somebody else's to have started.
    if args.serve and serving_gpus(args.model):
        _gpu_err = unsupported_gpu(args.model, _compute_cap())
        if _gpu_err:
            print(f"error: {_gpu_err}", file=sys.stderr)
            return 2

    # Declared host-offloadable bytes: the supervisor sizes the pool and window from
    # what actually lands in VRAM, and turns PLE offload on for a checkpoint that
    # cannot serve without it. (0, 0) for everything that declares nothing.
    _offload = checkpoint_offload_bytes(args.model)
    # Before the supervisor, with the pi and tool-parser guards above, and for the same
    # reason: a `--speculative-config` this checkpoint cannot honour makes vLLM refuse
    # minutes into a weight load. DSpark first, so `--dspark --mtp N` is reported as the
    # conflict it is rather than as a missing MTP head.
    _dspark, _dspark_err = dspark_kwargs(args, p)
    if _dspark_err:
        print(f"error: {_dspark_err}", file=sys.stderr)
        return 2
    _mtp_layers, _mtp_quantized, _decoder_layers = checkpoint_mtp(args.model)
    _mtp, _mtp_err = resolve_mtp_tokens(args.mtp, _mtp_layers, _mtp_quantized)
    if _mtp_err:
        print(f"error: {_mtp_err}", file=sys.stderr)
        return 2
    # Last of the cheap guards because it is the one that reaches the network (OpenRouter's
    # catalog), and still before the supervisor: each refusal here saves a weight load.
    _sw_plan = None
    if args.switchyard:
        _sw_plan, _sw_err = _switchyard_preflight(args, cfg)
        if _sw_err:
            print(f"error: {_sw_err}", file=sys.stderr)
            return 2
    # One value for both knobs, so what the server admits and what the window was priced for
    # can never disagree. Letting them drift is how a pool sized for one request ends up
    # admitting eight.
    _seqs = args.max_num_seqs or DEFAULT_CODE_MAX_NUM_SEQS
    # The adapter is resident VRAM the plan must make room for. It goes in as weights, the one
    # figure every planner and `fit.check_fit` read. An unsized checkpoint stays unsized.
    _weights = sizing_weights_bytes(args)
    if adapter is not None and _weights is not None:
        _weights += adapter.gpu_bytes

    _model_max = (None if args.max_model_len is not None or not args.model
                  else _model_max_len(args.model))
    _card = None if args.gpu_memory_utilization is not None else _vram_bytes()
    _host = _ram_bytes()

    # A function of one figure, the VRAM a separate review-mode rater holds on the same card
    # (`glq.switchyard_rater`): the worker is planned alone first, then again beside each
    # rater build until one fits. Construction is pure planning, so a discarded plan costs
    # nothing.
    def _plan_worker(reserved_bytes=0):
        return VllmSupervisor(
            reserved_bytes=reserved_bytes,
            model=args.model,
            port=_server_port(args.base_url),
            base_url=args.base_url,
            gpu_memory_utilization=args.gpu_memory_utilization,
            serve=args.serve,
            verbose=args.verbose,
            max_model_len=args.max_model_len,
            max_model_len_floor=DEFAULT_CODE_MAX_MODEL_LEN,
            model_max_len=_model_max,
            max_num_seqs=_seqs,
            window_concurrency=_seqs,
            timeout=args.ready_timeout,
            extra_args=tool_args,
            weights_bytes=_weights,
            vram_bytes=_card,
            # Host RAM, so the pinnable-expert cap can bind. Without it this command planned a
            # 42 GiB pinned offload for Flash-Next regardless of the host, which only a
            # workstation can hold.
            ram_bytes=_host,
            # Declared host-offloadable bytes, so the supervisor sizes the pool and the window
            # from what actually lands in VRAM and turns PLE offload on for a checkpoint that
            # cannot serve without it. 0/0 for everything that declares nothing, which is every
            # checkpoint today except Qwen3.8-Flash-Next.
            ple_offload_bytes=_offload[0], expert_offload_bytes=_offload[1],
            nontext_bytes=_offload[2],
            # Speculation changes the budget three ways, all handled in the supervisor: the MTP
            # head is loaded (so `nontext_bytes` stops being subtracted), its own MoE layer
            # becomes offloadable, and every decode step widens to `1 + mtp` tokens per stream.
            mtp_tokens=_mtp, mtp_layers=_mtp_layers, decoder_layers=_decoder_layers,
            # DSpark: the drafter's bytes are resident, and its verify step sizes the arena.
            **_dspark,
            expert_offload_gib=args.cpu_offload_gb,
            # glq-code opts into spending a bounded amount of extra offload on a longer window;
            # glq-chat does not. For a coding agent the window IS the product -- pi carries file
            # contents, diffs and multi-turn tool results, and runs ONE stream, so a tier costs it
            # an eighth of what it would cost a chat server. Measured on a g7: 65536 -> 262144 for
            # 5 GiB of offload, about 3% of decode. See WINDOW_OFFLOAD_MAX_EXTRA_GIB.
            window_offload_extra_gib=WINDOW_OFFLOAD_MAX_EXTRA_GIB,
        )

    supervisor = _plan_worker()

    if adapter is not None and args.serve and supervisor.device == "cpu":
        print("error: --pi-adapter is CUDA only: vLLM's LoRA path has not been run on its CPU "
              "backend here.", file=sys.stderr)
        return 2

    # The last guard, and the most expensive failure it prevents: a checkpoint larger than
    # this machine used to reach vLLM and die with a CUDA out-of-memory several minutes into
    # the weight load, after the download, with nothing in the message naming the cause.
    #
    # Asked of the supervisor rather than of the arguments, because the supervisor has already
    # planned the offload, the window and the arena, and it is THAT footprint which either
    # fits or does not. Construction is pure planning — no process, no files — so there is
    # nothing to undo if the answer is no.
    #
    # `fits is None` whenever the box or the checkpoint could not be sized, and proceeds: a
    # check that blocks a working setup because it could not reach HuggingFace would be worse
    # than no check. See `glq.fit`.
    if args.serve and not args.force and not picked_interactively:
        _verdict = fit.check_fit(supervisor, ram_bytes=_ram_bytes(),
                                 swap_bytes=_swap_bytes(),
                                 available_ram_bytes=_available_ram_bytes(),
                                 floor=DEFAULT_CODE_MAX_MODEL_LEN)
        if _verdict.fits is False:
            print(*fit.refusal_lines(_verdict, command="glq-code",
                                     gpu_name=_gpu_name()),
                  sep="\n", file=sys.stderr)
            return 2

    # Review mode's rater. Above 24 GiB a clef-flash build on a second vLLM server, the
    # largest one the worker still fits beside; the worker is then the plan made around it,
    # with a shorter window where the card is tight. Otherwise the worker rates itself.
    rater_build = rater_sup = None
    _rater_note = ""
    if _sw_plan is not None and _sw_plan.mode == "review":
        _builds, _rater_note = swrt.candidates(
            _sw_plan.rater, vram_bytes=supervisor.vram_bytes, serve=args.serve,
            util_given=args.gpu_memory_utilization is not None)
        _passed = []
        if _builds:
            rater_build, _beside, _passed = swrt.choose(
                _builds, _plan_worker,
                lambda s: fit.check_fit(s, ram_bytes=_host, swap_bytes=_swap_bytes(),
                                        available_ram_bytes=_available_ram_bytes(),
                                        floor=DEFAULT_CODE_MAX_MODEL_LEN))
            if rater_build is not None:
                supervisor = _beside
            else:
                _rater_note = (f"{args.model} does not fit beside clef-flash "
                               f"({', '.join(f'{b.bpw} bpw' for b, _ in _passed)}) on this card")
        if rater_build is None and _sw_plan.rater == "clef":
            print(f"error: --switchyard-rater clef needs a second server, but {_rater_note}.",
                  file=sys.stderr)
            for _b, _r in _passed:
                print(f"  beside the {_b.bpw} bpw build ({_b.reserved_bytes / 2**30:.2f} GiB "
                      f"reserved): SHORT by {_r.vram_short_bytes / 2**30:.2f} GiB of KV for a "
                      f"{DEFAULT_CODE_MAX_MODEL_LEN}-token window", file=sys.stderr)
            print("  --switchyard-rater auto lets the served model rate its own answers "
                  "instead.", file=sys.stderr)
            return 2
        if rater_build is not None:
            rater_sup = swrt.rater_supervisor(
                rater_build, vram_bytes=supervisor.vram_bytes,
                port=swrt.free_port(avoid=(_server_port(args.base_url), _sw_plan.port)),
                factory=VllmSupervisor, timeout=args.ready_timeout, verbose=args.verbose)

    if "gemma4" in tool_args:
        # The template is in neither the checkpoint nor the vLLM wheel; the installer
        # downloads it, but this install may predate that or have skipped picode.
        #
        # AFTER the fit check on purpose: `tool_serve_args` already put the template's PATH
        # into tool_args, so this call only has to make the file exist — which a refused
        # invocation never needs. Fetching it first would download for a serve that is about
        # to be declined.
        ensure_gemma4_template()

    # Downloaded AFTER the fit check, like the template above: a refused invocation never
    # needed it. Only `extra_args` changes, and the plan never reads it, so the supervisor
    # planned above is still the one that serves.
    pi_model = args.model
    if adapter is not None:
        if args.serve:
            try:
                path = _download_adapter(adapter)
            except Exception as exc:                # noqa: BLE001 - offline, 404, disk, …
                print(f"error: could not download the pi adapter {adapter.repo} at "
                      f"{adapter.revision[:7]}: {exc}", file=sys.stderr)
                return 2
            supervisor.extra_args = role_serve_args(args.model, "code", adapter_path=path)
        print(f"  pi adapter: {adapter.repo} @ {adapter.revision[:7]}, served as {args.model}"
              f" (the base model as {adapter.base_alias(args.model)})"
              f"\n  sampling {adapter.sampling['temperature']} / top-p "
              f"{adapter.sampling['top_p']}, as it was trained. It was trained and measured with "
              f"thinking off\n  (pi's /thinking off); pi starts at its own level, and thinking "
              f"on with the adapter has not been measured.\n  It was trained on Qwen3.8-27B in "
              f"bf16, and its card's results were not measured on {args.model}.",
              file=sys.stderr)

    # pi resolves `glq/<model>` through ~/.pi/agent/models.json; refresh it so the
    # provider always points at the server this process is about to own (merge-safe:
    # other providers are preserved). After supervisor construction, because in auto
    # mode the served window is the supervisor's choice, not an args value.
    # maxTokens is a share of the window (`pi_max_tokens`; why half, in
    # `configure._PI_OUTPUT_SHARE`).
    #
    # The family's reasoning levels go into the same entry, where the profile table has them
    # (Arete-27B and Qwen3.8-27B): without them pi shows "Thinking level: off" and offers no
    # levels, while the server still thinks at the template's default. Which level a session
    # starts at stays pi's choice (see `tooling._QWEN38_27B`), so no `--thinking` is passed.
    #
    # With the adapter, the id is the same (the adapter is served under it) and so are the
    # levels (it showed "off" with none to pick); pi's display `name` says the adapter is on.
    # pi sends its level on every request, over the server's thinking-off default; at `off`
    # that is how the adapter was trained and measured.
    # The router, built here and started inside the supervisor's lifetime (it forwards to
    # vLLM). Its routes file needs the served window and the served id, so this comes after the
    # plan; Switchyard's own dry run still rejects a bad file before vLLM loads.
    router = None
    review = None
    if _sw_plan is not None:
        # pi compacts at one window for both tiers, so it gets the smaller: past the OpenRouter
        # model's, an escalated turn would be refused (Switchyard's pi guide says the same).
        _route_window = (min(supervisor.max_model_len, _sw_plan.ctx) if _sw_plan.ctx
                         else supervisor.max_model_len)
        # In judge mode these are the judge's request fields; in review mode the same fields
        # turn reasoning off for /v1/systemone, which reads the first generated token.
        _judge_body, _judge_tokens = judge_request(args.model)
        if _sw_plan.own is not None:
            _routes_path = _sw_plan.own
        elif _sw_plan.mode == "review":
            _routes_path = sy.write_routes(sy.routes_path(), sy.routes_toml(
                mode="review", local_base_url=args.base_url, local_model=pi_model,
                capable_model=_sw_plan.slug, context_window=_route_window))
        else:
            _routes_path = sy.write_routes(sy.routes_path(), sy.routes_toml(
                local_base_url=args.base_url, local_model=pi_model,
                capable_model=_sw_plan.slug, judge_body=_judge_body,
                judge_max_tokens=_judge_tokens, threshold=_sw_plan.threshold,
                context_window=_route_window))
        if _sw_plan.mode == "review":
            # Pure objects: nothing binds or connects until the router is up.
            _rater = (swr.Rater(rater_sup.base_url, rater_build.repo, swrt.THINKING_OFF)
                      if rater_build is not None
                      else swr.Rater(args.base_url, pi_model, _judge_body))
            review = swr.ReviewPolicy(_rater, _sw_plan.threshold,
                                      log=swr.jsonl_log(swr.log_path()))
        # The environment, key included, is how the key reaches the router: never argv, never
        # the routes file (which names the variable only).
        _sw_env = dict(os.environ)
        _ok, _out = sy.dry_run(_sw_plan.binary, _routes_path, env=_sw_env)
        if not _ok:
            print(f"error: Switchyard rejected the routes file {_routes_path}:\n{_out}",
                  file=sys.stderr)
            return 2
        router = sy.SwitchyardServer(binary=_sw_plan.binary, config=_routes_path,
                                     port=_sw_plan.port, env=_sw_env)
        if review is not None:
            _review_banner(_sw_plan, router, model=pi_model, cfg_path=_routes_path,
                           window=_route_window, rater=rater_build, rater_sup=rater_sup,
                           rater_note=_rater_note)
        else:
            _switchyard_banner(_sw_plan, router, model=pi_model, cfg_path=_routes_path,
                               judge_tokens=_judge_tokens, judge_off=bool(_judge_body),
                               window=_route_window)

    fields = pi_model_fields(args.model)
    if adapter is not None:
        fields["name"] = adapter.display_name(args.model)
    _pi_config = Path.home() / ".pi" / "agent" / "models.json"
    write_pi_models(_pi_config,
                    args.base_url, [pi_model],
                    context_window=supervisor.max_model_len,
                    max_tokens=pi_max_tokens(supervisor.max_model_len),
                    model_fields={pi_model: fields})

    def _pi_router_entry(base_url, levels=None):
        # A provider of its own beside `glq`, so `pi --provider glq` still reaches vLLM
        # directly. `levels` are the served family's thinking levels, as in the `glq` entry:
        # without them pi shows "thinking off" and sends no level, and each tier thinks at its
        # own default (on the box, 2026-12-10: 8,192 reasoning tokens from each, then `length`).
        # Only review mode on routes glq-code wrote gets them: its proxy passes pi's fields to
        # the local model and turns them into OpenRouter's `reasoning` for the capable one. In
        # judge mode pi talks to Switchyard directly, and your own routes file names a capable
        # target glq-code cannot look up, so neither has anything to translate pi's fields.
        write_pi_models(_pi_config, base_url + "/v1", [sy.ROUTE_ID],
                        context_window=_route_window,
                        max_tokens=pi_max_tokens(_route_window),
                        provider=sy.PI_PROVIDER, compat=sy.PI_COMPAT,
                        model_fields={sy.ROUTE_ID: levels} if levels else None)

    if router is not None and review is None:
        _pi_router_entry(router.base_url)

    # `kill` and a closed terminal end the process without unwinding the context
    # manager below; turn them into SystemExit so the server still comes down.
    def _exit_on(signum, _frame):
        raise SystemExit(128 + signum)

    for _sig in (signal.SIGTERM, signal.SIGHUP):
        try:
            signal.signal(_sig, _exit_on)
        except (ValueError, OSError, AttributeError):
            pass

    # The rater first and the worker second: each server sizes itself from what the card has
    # free when it starts, so they start one after the other, and the rater is the quick one
    # that fails early (repo access, download) before the long weight load. Stopped in reverse.
    with contextlib.ExitStack() as _servers:
        if rater_sup is not None:
            try:
                _servers.enter_context(rater_sup)   # a failed start stops its own process
            except RuntimeError as exc:
                if _sw_plan.rater == "clef":
                    print(f"error: --switchyard-rater clef: the rater's server did not start.\n"
                          f"{exc}\n  Its log: {rater_sup.log_path}", file=sys.stderr)
                    return 2
                # The routes file and pi's window are already written for this plan, so the
                # worker keeps it: correct, with the window it was given beside the rater.
                # The error carries the log's tail; its last error line is the cause (on the
                # box, a private repo without a token: RepositoryNotFoundError: 401).
                _lines = str(exc).splitlines() or [repr(exc)]
                _cause = next((ln.strip() for ln in reversed(_lines[1:]) if "Error" in ln), "")
                print(f"  note: the rater's server did not start: {_lines[0]}\n"
                      + (f"    {_cause}\n" if _cause else "")
                      + f"    Its log: {rater_sup.log_path}\n"
                      f"  {pi_model} rates its own answers instead, with the "
                      f"{supervisor.max_model_len}-token window planned beside the rater; "
                      f"--switchyard-rater self plans the card for one server.",
                      file=sys.stderr)
                review.rater = swr.Rater(args.base_url, pi_model, _judge_body)
        _servers.enter_context(supervisor)
        if supervisor.proc is None and args.serve:
            # We attached to a server someone else started — most likely glq-chat's,
            # which deliberately serves WITHOUT tool flags. pi's requests will then fail
            # with 400 "auto tool choice requires --enable-auto-tool-choice".
            print("  warning: attached to an already-running server — if it was not "
                  "started with tool\n  support, pi's requests will fail with a 400; "
                  "stop it and re-run glq-code.", file=sys.stderr)
        if adapter is not None and supervisor.proc is None:
            # Not our server (attached, or --no-serve). The adapter goes by the checkpoint's
            # own id, so a server with only the base model would answer pi with the base.
            served = _serves_adapter(args.base_url, args.model)
            if served is False:
                print(f"error: the server at {args.base_url} does not serve the pi adapter as "
                      f"{args.model}, so pi would get the base model without it.\n  Stop that "
                      f"server and re-run glq-code --pi-adapter, or drop --pi-adapter.",
                      file=sys.stderr)
                return 2
            if served is None:
                print(f"  warning: could not check that {args.base_url} serves the pi adapter "
                      f"as {args.model}; pi will report what the server says.",
                      file=sys.stderr)
        # Drop a literal leading "--" from REMAINDER; everything else goes to pi as-is.
        passthrough = [a for i, a in enumerate(args.pi_args)
                       if not (i == 0 and a == "--")]
        # npm bin shims are `#!/usr/bin/env node`: pi's own bin dir must be on the
        # child's PATH or the shebang cannot resolve node.
        env = {**os.environ,
               "PATH": f"{pi.parent}{os.pathsep}{os.environ.get('PATH', '')}"}
        if router is None:
            return _run_pi([str(pi), "--provider", "glq", "--model", pi_model,
                            *passthrough], env)
        try:
            router.start()              # stops itself if it never becomes ready
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        pi_cmd = [str(pi), "--provider", sy.PI_PROVIDER, "--model", sy.ROUTE_ID, *passthrough]
        try:
            if review is None:
                return _run_pi(pi_cmd, env)
            # The served model must answer /v1/systemone sensibly before any answer depends on
            # it: one obvious question, now that vLLM is up. A model that cannot is refused
            # rather than silently keeping every answer local.
            _ok, _detail = review.rater.probe()
            if not _ok:
                _self = ("--switchyard-rater self to have the served model rate its own answers, "
                         "or " if review.rater.model != pi_model else "")
                print(f"error: {review.rater.model} does not rate answers through /v1/systemone "
                      f"({_detail}).\n  Review mode needs it; pass {_self}--switchyard-mode "
                      f"judge to have the model judge each task before answering instead.",
                      file=sys.stderr)
                return 2
            proxy = swr.ReviewProxy(router_url=router.base_url, policy=review,
                                    capable_reasoning=_sw_plan.reasoning)
            try:
                _pi_router_entry(proxy.base_url, pi_model_fields(args.model)
                                 if _sw_plan.own is None else None)
                proxy.start()
                print(f"  review: the probe question rated {_detail}", file=sys.stderr)
                return _run_pi(pi_cmd, env)
            finally:
                proxy.stop()
                print(review.summary(), file=sys.stderr)
        finally:
            try:
                _snap = sy.stats(router.base_url)
                if _snap is not None:
                    print(sy.stats_line(_snap), file=sys.stderr)
            finally:
                router.stop()


if __name__ == "__main__":
    raise SystemExit(main())
