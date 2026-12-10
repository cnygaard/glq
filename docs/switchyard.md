# Switchyard: hand hard tasks to a hosted model

Part of the GLQ documentation; start at the [README](../README.md).

**Handing hard tasks to a hosted model, with Switchyard (opt-in).** `glq-code --switchyard`
puts NVIDIA's [Switchyard](https://github.com/NVIDIA-NeMo/Switchyard) router (0.4.0,
Apache-2.0) between pi and two models: the GLQ model glq-code serves, and an
[OpenRouter](https://openrouter.ai/models) model you name. The local model always tries
first. Then its final answer is rated, and the turn calls for help when the answer is probably
wrong or when it is stuck.

Who rates (`--switchyard-rater`, default `auto`):

- **24 GiB cards and smaller:** the served model rates its own answers, so no second model
  takes VRAM.
- **Larger cards:** a GLQ build of Cloudflare's
  [clef-flash](https://huggingface.co/Cloudflare/clef-flash) decision model rates them, on a
  second vLLM server that starts before the worker.
  - glq-code plans the worker around the rater's reserved VRAM: the 4 bpw build reserves
    6.80 GiB, the 2 bpw build 4.67 GiB. That is the measured per-process peak plus 256 MiB
    (RTX PRO 6000, vLLM 0.33.0, 8,192-token window, eager).
  - It uses the larger build the worker still fits beside.
  - On a 32 GB card that costs the worker context: Arete-27B 4 bpw served 16,384 tokens beside
    the 4 bpw rater, against 65,536 alone (RTX PRO 4500, vLLM 0.33.0,
    `benchmarks/switchyard_glq_code/RATER.md`).
  - Where the worker fits beside neither build, the served model rates itself, as it does on
    smaller cards.
  - If the rater's server does not start (no access to the repo, no network), the served
    model rates itself, and the worker keeps the window it was planned beside the rater.
- `--switchyard-rater self` keeps the served model as the rater on any card, with the card
  planned for one server.
- `--switchyard-rater clef` refuses to start without the second server.

On 9 labelled agent answers, clef-flash GLQ 4 bpw was right 8 times and Arete-27B 4 bpw rating
itself 7 times (`benchmarks/switchyard_glq_code/`).

```bash
curl -fsSL https://raw.githubusercontent.com/cnygaard/glq/main/install.sh | bash -s -- --components core,vllm,chat,picode,switchyard
read -rs OPENROUTER_API_KEY && export OPENROUTER_API_KEY   # read, so it stays out of shell history
glq-code --switchyard --switchyard-model <openrouter-id>
```

How a turn is decided (review mode, the default):

- **Tool steps** stream from the local model to pi unchanged, from the first tool-call delta on.
- **The model's thinking** streams to pi as it is written.
- **A final answer** has its text held back, then rated by the rater through vLLM's
  `/v1/systemone`: the first-token probability of "yes" to "is the final answer correct, and
  does it do what the task asked?", with the tool results as evidence, at temperature 0, with
  reasoning off.
  - At or above the threshold (0.5 unless `--switchyard-threshold` says otherwise), the answer
    goes to pi.
  - Below it, the answer is dropped and the same request goes to the OpenRouter model. Its
    reply streams to pi after the local model's thinking, so pi shows both thoughts and only
    the OpenRouter model's answer.
- **A stuck turn** goes to the OpenRouter model before the local model spends another step on
  it. A turn counts as stuck when:
  - it calls one tool with the same arguments 3 times; or
  - the rater calls it stuck twice in a row (asked from step 8, every 4 steps).
- **Asking for it.** Before the local model starts on a message of yours, the rater is asked
  whether that message asks for the capable model: for example "let the capable model review
  the code", or a request for the hosted, stronger or bigger model, or for OpenRouter.
  - The rater sees that message alone, not the conversation.
  - At P(yes) of 0.5 or above, the whole turn goes to the OpenRouter model and the local model
    is not called. The OpenRouter model gets the full conversation and pi's tools, so it can
    read what the local model wrote.
  - This costs one rating per message you send, tool steps excluded. A rating that fails keeps
    the turn local.
  - pi's own summary requests (compaction) are not rated: pi sends them without tools, and an
    ask quoted inside one would read as a new one.
  - On 20 labelled messages (10 asks, 10 near misses), at the 0.5 bar:
    - clef-flash GLQ 4 bpw was right 18 times and caught every ask;
    - Arete-27B rating itself was right 17 times (3 bpw) and 18 times (4 bpw). It missed
      "capable model: write unit tests …" and "This is too hard for you, let the capable model
      do it."
    - "Let the capable model review the code." went on with all three.
    - One rating took about 120 ms on clef and 350 ms on Arete.

    Measured on one RTX PRO 4500 with vLLM 0.35.0. The counts include a compaction-shaped
    message, which glq-code no longer rates
    (`benchmarks/switchyard_glq_code/RATE_REQUESTS.md`).
- **Once a turn goes to OpenRouter it stays there** until your next message, which starts on the
  local model again.
- **A rating that fails** (an HTTP error, a timeout, a first token that is not a label) keeps the
  local answer, so a broken rater never bills OpenRouter. A turn whose local reply fails or is
  cut off at the length limit goes to OpenRouter.
- **Probe:** glq-code asks the rater one obvious question through `/v1/systemone` once vLLM is
  up. A rater that cannot answer it is refused. `--switchyard-rater self` is the way out when
  the rater is clef-flash, and `--switchyard-mode judge` otherwise.

`--switchyard-mode judge` keeps the earlier behaviour: Switchyard asks the local model, before
anyone answers, how likely it is to finish each new task (`p_solve`), and a task rated below the
threshold goes to OpenRouter, tool calls and all.

- **Installing it:** the `switchyard` component builds `switchyard-server` with cargo, since
  Switchyard publishes no binaries. It installs Rust through rustup when none is new enough
  (1.96.1), and the build takes several minutes.
- **Your key:** the router reads `OPENROUTER_API_KEY` from the environment glq-code starts it
  in. The generated routes file (`~/.glq/switchyard/routes.toml`) names the variable, never the
  key. glq-code writes the key nowhere.
- **What it costs:** OpenRouter bills each request it answers, at that model's rates. In review
  mode an escalated turn costs a local attempt (free) plus OpenRouter's answer. In judge mode:
  - the router also sends a task to OpenRouter when it cannot read the local model's verdict,
    or when the judge fails or times out (Switchyard's `fail_open` default);
  - so the judge runs with reasoning turned off wherever the family's chat template allows it:
    gemma-4, Qwen3.8 / Arete, Nemotron 3.5, SmolLM3 and Kolibri. GLM-5.3 and other families
    reason before their verdict, with up to 8,192 tokens of room for it.
- **Checks before vLLM loads:** before spending minutes on the weights, glq-code checks that:
  - the model id is in OpenRouter's catalog and takes tool calls;
  - the key is set;
  - `switchyard-server` 0.4.x is installed and its port (4000, `--switchyard-port`) is free;
  - Switchyard's own `--dry-run` accepts the routes file.
- **pi's side:** pi gets a provider `switchyard` beside the usual `glq` one. In review mode it
  points at glq-code's review proxy (127.0.0.1, a free port), which reaches Switchyard's `local`
  and `capable` routes. pi's window is the smaller of the two models', so pi compacts before
  either model would refuse a turn.
  - The proxy sends pi its response headers at once, and an SSE comment after every 15 s
    without output. pi's HTTP client gives up after 300 s without either, and one local turn on
    a hard task can take longer than that.
  - When you interrupt pi mid-turn, the proxy closes the local request, so vLLM stops
    generating, and nothing goes to OpenRouter.
  - **Thinking level.** In review mode the `switchyard` entry carries the served family's
    thinking levels, as the `glq` entry does, so pi's `/thinking` works there too:
    - the local model gets pi's own fields as pi sends them (for Arete, the chat template's
      `enable_thinking` and `reasoning_effort`);
    - the OpenRouter model gets OpenRouter's `reasoning` field instead, at the nearest effort its
      catalog entry lists, a tie going to the higher one. For
      `deepseek/deepseek-v4.1-flash-1017`, which lists none / low / high / max: off → none,
      low → low, medium → high, xhigh → max;
    - if OpenRouter's catalog cannot be read, the OpenRouter model keeps its own default.

    Judge mode and a routes file of your own (`--switchyard-config`) have nothing to translate
    pi's fields for OpenRouter, so their entry has no levels: pi shows "off" there, and each
    model thinks at its own default.
- **Seeing what was routed:** when pi exits, glq-code prints:
  - how many calls each tier answered;
  - in review mode, how many answers were rated, kept and handed on, and how many turns were
    handed on as stuck or at your request;
  - in judge mode, how often the judge was asked.
- **Logs:** Switchyard logs every routed call to `~/.glq/switchyard/routing.jsonl`. The review
  logs each decision, as numbers only (P, label mass, ms, decision), to
  `~/.glq/switchyard/review.jsonl`.
- **Your own routes file:** `--switchyard-config PATH` serves a file you wrote. The models then
  come from that file alone.
  - Review mode needs routes with `id = "local"` and `id = "capable"`, and takes
    `--switchyard-threshold` beside the file.
  - Judge mode needs a route with `id = "switchyard"`, and its threshold is in the file.

glq-code accepts Switchyard's 0.4 releases only: before 1.0, a minor release may change the
routes schema.

The measurements below are judge mode, from before review mode existed.

**Wiring test** (one RTX PRO 4500 32 GB, vLLM 0.33.0, Nemotron 3.5 Lightning 4 bpw, 2026-12-01).
Both tiers pointed at the local vLLM, so no OpenRouter call was made.

- **Install:** the component built `switchyard-server` in 48 s, after installing Rust through
  rustup.
- **Judge:** it answered with reasoning off (0 reasoning tokens) and was asked once per task,
  not once per tool step.
- **Routing:**
  - a verdict the router could read kept the task local;
  - a verdict cut to one token sent the whole task to the capable tier.
- **Each arm:** pi answered from `hello.py`, and both processes left the GPU afterwards.

**Against OpenRouter** (same box and day, `deepseek/deepseek-v4.1-flash` as the capable tier):

- **The real setup:** glq-code checked the model against OpenRouter's catalog, found the key,
  and served the generated routes file.
- **Escalation:** forced through an unreadable verdict, OpenRouter answered a bug-fix task
  end to end. That was 4 calls, at a provider-reported $0.00075.
- **Self-judging:** Lightning rated every task it judged at 1.0. So, measured, it kept every
  task local by its own verdict, even at `--switchyard-threshold 1.0`. A local model that rates
  itself too highly hands nothing on. Pick the judge accordingly; larger local models were not
  measured as judges.

Details: `benchmarks/switchyard_glq_code/RESULT.md`.
