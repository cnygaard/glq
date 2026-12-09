# Docker image (NVIDIA GPU)

Part of the GLQ documentation; start at the [README](../README.md).

A prebuilt image ships everything needed to run GLQ models — `glq`, PyTorch,
vLLM, transformers and lm-eval, plus `glq-chat` and the pi coding agent for
`glq-code`:

```
ghcr.io/cnygaard/glq-env:latest     # glq + vLLM + transformers + lm-eval + chat + pi
```

The image is built on plain `ubuntu:24.04` and gets its CUDA toolchain from PyPI
wheels (the same path `install.sh` takes on your own machine), so there is no system
CUDA version to match — `--gpus all` supplies the driver at run time. Versions
are not pinned here because the installer resolves them; the image records what
it actually got at `/home/glq/glq-image-versions`.

> **Tags before 0.8.28 are stale.** The image build failed from v0.8.6 through
> v0.8.27 — `docker build` has no GPU, so the installer correctly chose the CPU
> stack while the Dockerfile asserted the CUDA one. `:latest` therefore pointed
> at a v0.8.6-era build for seven releases. Pin `:0.8.28` or newer.

**Prerequisite — GPU access in Docker.** You need an NVIDIA GPU plus
the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
installed on the host; that's what makes the `--gpus all` flag pass
the GPU into the container. Verify it works:

```bash
docker run --rm --gpus all ghcr.io/cnygaard/glq-env:latest nvidia-smi
```

If that prints your GPU table, you're set. (No toolkit → `--gpus`
errors with "could not select device driver".)

**Produce output.** Give the model cache a **named volume** (the image's
`HF_HOME` is `/cache/hf`, so models persist across runs instead of
re-downloading), then generate:

```bash
docker run --rm --gpus all \
    -v glq-hf:/cache/hf \
    ghcr.io/cnygaard/glq-env:latest \
    python -c '
import glq.hf_integration, torch                      # registers GLQ with HF
from transformers import AutoModelForCausalLM, AutoTokenizer
mid = "xv0y5ncu/SmolLM2-360M-Instruct-GLQ-trellis-3inst-4bpw"
tok = AutoTokenizer.from_pretrained(mid)
model = AutoModelForCausalLM.from_pretrained(
    mid, device_map="cuda", torch_dtype=torch.float16)
ids = tok("The capital of France is", return_tensors="pt").to("cuda")
print(tok.decode(model.generate(**ids, max_new_tokens=20)[0],
                 skip_special_tokens=True))
'
```

A **named volume** rather than a bind mount, deliberately. The image runs as
an unprivileged user (uid 10001, high enough not to collide with `ubuntu`'s
1000) and `/cache/hf` is owned by that user *inside the image*. Docker
initialises a named volume from the image's contents **and ownership**, so it
is writable; a bind mount instead replaces the directory with the host's,
carrying the host uid, and the container cannot write to it:

```
OSError: PermissionError at /cache/hf/hub/models--… when downloading …
         Check cache directory permissions.
```

Mounting the host cache somewhere else (`-v "$HOME/.cache/huggingface:/tmp/hf"`)
silences that, but only because `HF_HOME` still points at the image's own
`/cache/hf` — the download then happens inside the container and `--rm`
discards it, so nothing is shared or persisted.

**To share an existing host cache**, run as yourself so the uids match:

```bash
docker run --rm --gpus all \
    --user "$(id -u):$(id -g)" \
    -e HF_HOME=/cache/hf \
    -v "$HOME/.cache/huggingface:/cache/hf" \
    ghcr.io/cnygaard/glq-env:latest …
```

It prints the prompt followed by the model's continuation. The first run downloads the model into the mounted cache; later runs
reuse it. Swap `mid` for any GLQ checkpoint (see
[Available pre-quantized checkpoints](../README.md#available-pre-quantized-checkpoints)).

**Flag reference:**

| Flag | Why |
|---|---|
| `--gpus all` | binds **all** host GPUs into the container (needs the NVIDIA Container Toolkit). Use `--gpus '"device=0"'` to pick one. |
| `-v glq-hf:/cache/hf` | persists downloaded weights in a named volume (`HF_HOME=/cache/hf` inside) so they survive `--rm`. A **bind** mount here fails: the image runs as uid 10001 and a host directory arrives owned by the host uid — see above for sharing an existing host cache. |
| `--rm` | remove the container when it exits (drop it to keep the container around). |

**Serving (vLLM) & an interactive shell.** The image bundles vLLM, so
you can serve an OpenAI-compatible endpoint — publish the port and
mount the cache:

```bash
# Plain chat — the model ships its own chat template, so nothing extra needed:
docker run --rm --gpus all -p 8000:8000 \
    -v glq-hf:/cache/hf \
    ghcr.io/cnygaard/glq-env:latest \
    vllm serve xv0y5ncu/Gemma-4-E4B-it-GLQ-4bpw --max-model-len 64000
```

**Tool-calling + thinking.** Gemma-4's tool template is *not* in the model (its
bundled `chat_template.jinja` is plain chat) and *not* in the vLLM pip wheel, so
fetch it from vLLM's `examples/` first, then mount it:

```bash
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm/v0.20.2/examples/tool_chat_template_gemma4.jinja \
    -o tool_chat_template_gemma4.jinja

docker run --rm --gpus all -p 8000:8000 \
    -v glq-hf:/cache/hf \
    -v "$PWD/tool_chat_template_gemma4.jinja:/work/tool.jinja:ro" \
    ghcr.io/cnygaard/glq-env:latest \
    vllm serve xv0y5ncu/Gemma-4-E4B-it-GLQ-4bpw \
        --max-model-len 64000 \
        --enable-auto-tool-choice \
        --tool-call-parser gemma4 \
        --reasoning-parser gemma4 \
        --chat-template /work/tool.jinja \
        --default-chat-template-kwargs '{"enable_thinking": true}'
```

Pass `--chat-template` the **in-container** mount path (`/work/tool.jinja`), not
the host path. `--default-chat-template-kwargs '{"enable_thinking": true}'`
defaults Gemma-4 reasoning on. The `gemma4` parsers and all of these flags were checked
with the vLLM the image carried then, 0.20.2, and the model loaded. The image now carries the
vLLM the installer pins (0.35.0 for glq 0.8.42), where these commands have not been re-run.
Note that
startup runs a multi-minute `torch.compile` + CUDA-graph capture before the
endpoint is ready. See the
[vLLM Gemma-4 recipe](https://docs.vllm.ai/projects/recipes/en/latest/Google/Gemma4.html)
for the full tool-calling / reasoning reference.

> **Image vs. pip:** the image is a convenience bundle and may lag the PyPI
> package — `pip install -U glq` inside the container (or your own venv) always
> gets the newest release. The pip package is the source of truth; the image just
> saves you assembling a matching CUDA + vLLM + transformers stack.

The image's default command is a shell (`docker run --rm -it --gpus all
ghcr.io/cnygaard/glq-env:latest`) if you'd rather poke around interactively.
