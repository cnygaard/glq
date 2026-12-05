"""Render the model cards for the GLQ builds of Cloudflare/clef-flash (4 and 2 bpw).

`glq.model_card.build_card` writes a card for a text-generation model: an `LLM.generate`
example, a Transformers snippet and a glq-code section. clef-flash generates no text. It answers
typed questions through vLLM's `/v1/systemone` (vLLM 0.33 serves it as `ClefFlashForJointSchema`
when `joint_head_config.json` is in the repo). So this script keeps what `build_card` derives
from the checkpoint (frontmatter inherited from the base card, title, method bullets, benchmark
table, "How GLQ works", the base card appended verbatim) and replaces the usage sections with
what was actually run.

Everything replaced sits in the GLQ part of the card, above the appended base card, and every
anchor must occur exactly once there, so a template change makes this fail rather than edit the
wrong text.

Writes <dir>/README.md for each build and prints it. Upload is a separate step (`hf upload`).

    PYTHONPATH=<this worktree> python -I benchmarks/clef_flash/_clef_card.py \
        --dir4 /tmp/clef_card/4bpw --dir2 /tmp/clef_card/2bpw
"""
import argparse
import os
import sys

import glq
from glq.model_card import _dump_frontmatter, _split_frontmatter, build_card

BASE = "Cloudflare/clef-flash"
ORG = "xv0y5ncu"
NAME = "clef-flash-GLQ-trellis-3inst-{b}bpw"
BASE_CARD_MARKER = "<details>\n<summary>Original model card"

# EvalSafe O*NET, first 30 documents (1,500 questions), RTX PRO 6000, vLLM 0.33.0, glq 0.8.39,
# 2026-12-04. benchmarks/clef_flash/evalsafe/<run>/summary.json.
EVAL = {
    "bf16": {"overall": 0.8526, "noul": 0.9208, "score": 0.8810, "choice": 0.7560, "excl": 0.8692},
    4: {"overall": 0.8507, "noul": 0.9187, "score": 0.8798, "choice": 0.7535, "excl": 0.8672},
    2: {"overall": 0.8382, "noul": 0.9062, "score": 0.8710, "choice": 0.7374, "excl": 0.8544},
}
# vLLM "Model loading took" (GiB), same box and session.
LOADED = {"bf16": "17.8", 4: "8.16", 2: "6.54"}
DISK_GB = {4: "8.71", 2: "6.98"}


def bench_section(b):
    """The template's table has one value column; this one puts bf16 and both GLQ builds side
    by side, with the build this card belongs to marked."""
    head = {"bf16": "bf16", 4: "GLQ 4 bpw", 2: "GLQ 2 bpw"}
    head[b] += " (this repo)"
    cols = ("bf16", 4, 2)
    rows = [("EvalSafe O\\*NET, overall", "mean of the 3 type means", "1,500", "overall"),
            ("… yes/no questions", "1 − JSD", "810", "noul"),
            ("… score questions", "score agreement", "480", "score"),
            ("… choice questions", "1 − JSD", "210", "choice"),
            ("… overall without the 13 refused questions", "mean of the 3 type means",
             "1,487", "excl")]
    out = ["## Benchmarks", "",
           "| Benchmark | Metric | Questions | " + " | ".join(head[c] for c in cols) + " |",
           "|---|---|--:|--:|--:|--:|"]
    for task, metric, n, k in rows:
        out.append(f"| {task} | {metric} | {n} | "
                   + " | ".join(f"{EVAL[c][k]:.4f}" for c in cols) + " |")
    return "\n".join(out) + "\n\n" + NOTE + "\n\n"


def usage(b):
    repo = f"{ORG}/{NAME.format(b=b)}"
    other = 2 if b == 4 else 4
    sibling = f"{ORG}/{NAME.format(b=other)}"
    if b == 4:
        sibling_note = (f"A 2 bpw build, [`{sibling}`](https://huggingface.co/{sibling}), loads "
                        f"{LOADED[2]} GiB, only 1.6 GiB less than this one, and scores lower on "
                        "every EvalSafe question type.")
    else:
        sibling_note = (f"This build is only 1.6 GiB smaller than the 4 bpw build, "
                        f"[`{sibling}`](https://huggingface.co/{sibling}) ({LOADED[4]} GiB), "
                        "because 4.66 GiB of bf16 tensors (mostly the embeddings, `lm_head` and "
                        "the vision tower) is the same in both. "
                        "It scores lower than 4 bpw on every EvalSafe question type (table "
                        "below), so prefer 4 bpw unless that 1.6 GiB decides whether it fits.")
    return f"""## What is quantized

- **GLQ trellis {b} bpw:** the 200 linear projections of the 32 text decoder layers (full-attention
  q/k/v/o, GatedDeltaNet `in_proj_qkv` / `in_proj_z` / `out_proj`, and the MLPs).
- **Kept bf16:** the token embeddings, `lm_head` (the joint schema head reads it), the vision
  tower, the GatedDeltaNet `in_proj_a` / `in_proj_b`, and the joint schema head itself
  (`joint_head.safetensors`, copied unchanged from the base repo).

{DISK_GB[b]} GB on disk. {sibling_note}

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install 'glq[vllm]>=0.8.39' 'vllm==0.33.0'
```

These are the versions this card was tested with. `glq`'s `[vllm]` extra does not pin vLLM, so
the second requirement keeps pip on the tested 0.33.0. Installing both in one pip command lets
them agree on one torch.

## Serve with vLLM

```bash
vllm serve {repo} \\
    --quantization glq \\
    --dtype bfloat16 \\
    --max-model-len 16384
```

vLLM serves this repo with its built-in `ClefFlashForJointSchema`. It picks that class because
`joint_head_config.json` is in the repo, and GLQ's plugin supplies the quantized layers, so no
import is needed. vLLM is the only runtime this checkpoint was tested with. The base card's
Python path (`joint_schema_model.py`, `load_release_model`) is not included in this repo and was
not tested with GLQ weights, and neither was SGLang.

The server answers Jev/SystemOne requests at `/v1/systemone`:

```bash
curl http://localhost:8000/v1/systemone \\
  -H 'Content-Type: application/json' \\
  -d '{{"model": "{repo}",
       "state": {{"message": "My Stripe integration keeps failing. Please help ASAP."}},
       "questions": {{"urgency": {{"type": "noul",
                                 "instructions": "Does this message express urgency?"}}}}}}'
```

The response has `answers` keyed by question ID. Each answer carries `probabilities` over the
allowed options: `yes` and `no` for a `noul` question, the option names for a `choice` question,
and the level indices for a `score` question, which also returns the expected `score`.

Limits seen with vLLM 0.33.0, the same for the bf16 model:

- A question may have at most 26 options; more is refused with HTTP 400.
- A top-level `instructions` field is refused with HTTP 400 ("this model reads a fixed prompt").
  Put the instructions on each question.
- Image and video inputs were not tested with this build.

## Memory and speed

Measured on one RTX PRO 6000 (96 GB) with vLLM 0.33.0 and glq 0.8.39, all three models in the
same session:

| | bf16 `{BASE}` | GLQ 4 bpw | GLQ 2 bpw |
|---|--:|--:|--:|
| Weights in VRAM (vLLM `Model loading took`) | {LOADED['bf16']} GiB | {LOADED[4]} GiB | {LOADED[2]} GiB |
| One rating of a coding-agent state, 9 states, sequential requests | 23–38 ms | 64–89 ms | 64–89 ms |
| All 1,500 EvalSafe questions, one request each, 8 in flight at a time | 165 s | 357 s | 358 s |

On this card bf16 is about twice as fast. The GLQ builds trade speed for memory, so use them
where memory is the limit. On top of the weights, vLLM fills `--gpu-memory-utilization` of the
card with KV cache, so lower that flag when clef-flash shares a GPU with another model.

"""


NOTE = f"""*EvalSafe O\\*NET ([`typesafeAI/evalsafe-onet`](https://huggingface.co/datasets/typesafeAI/evalsafe-onet),
revision `bda14bdd85be`) has 150 documents with 50 questions each (27 yes/no, 16 score, 7 choice),
7,500 questions in all. These runs used the first 30 documents in dataset order with all 50 of
their questions: 1,500 questions, not a random sample. Each question was one `/v1/systemone`
request, scored with the dataset's metric. Yes/no and choice questions score
1 − Jensen–Shannon divergence (base 2) against the reference distribution, score questions score
1 − |expected − reference| / range, and the overall is the mean of the three type means. The
references are a consensus of models, not human labels. 13 choice questions have more than 26
options, which vLLM's clef server refuses for bf16 and GLQ alike; they count as 0, as the dataset
specifies; the last row leaves them out. One run per model, all on one RTX PRO 6000 (96 GB) with
vLLM 0.33.0 and glq 0.8.39, in the same session.*"""


def once(text, needle):
    n = text.count(needle)
    if n != 1:
        sys.exit(f"anchor {needle!r} found {n} times in the GLQ part (want 1): template changed?")
    return text.index(needle)


def render(out_dir, b):
    # No `benchmarks=`: the template's one-value-column table is replaced whole by bench_section.
    card = build_card(out_dir, BASE, repo_id=f"{ORG}/{NAME.format(b=b)}", write=False)
    fm, body = _split_frontmatter(card)
    if fm.get("license") != "apache-2.0":
        sys.exit(f"license {fm.get('license')!r}: the base card did not load")
    fm["library_name"] = "vllm"
    fm["tags"] = [t for t in fm["tags"] if t != "custom-code"]  # this repo ships no .py

    cut = once(body, BASE_CARD_MARKER)
    glq_part, base_part = body[:cut], body[cut:]
    if "\n## Benchmarks\n" in glq_part:
        sys.exit("the template rendered its own Benchmarks section")
    i, j = once(glq_part, "\n## Install\n"), once(glq_part, "\n## How GLQ works\n")
    glq_part = glq_part[:i + 1] + usage(b) + bench_section(b) + glq_part[j + 1:]
    for gone in ("LLM(", "AutoModel", "glq-code", "pi-code", "opencode", "262144"):
        if gone in glq_part:
            sys.exit(f"{gone!r} is still in the GLQ part")

    card = _dump_frontmatter(fm) + "\n" + glq_part + base_part
    with open(os.path.join(out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)
    return card, len(base_part)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir4", required=True)
    ap.add_argument("--dir2", required=True)
    a = ap.parse_args()
    print("glq from", glq.__file__)
    for b, d in ((4, a.dir4), (2, a.dir2)):
        card, base_len = render(d, b)
        print(f"wrote {d}/README.md: {len(card)} chars, base card part {base_len} chars")


if __name__ == "__main__":
    main()
