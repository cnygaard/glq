"""EvalSafe O*NET (typesafeAI/evalsafe-onet, Apache-2.0) through vLLM's /v1/systemone.

150 synthetic workplace documents, each with 27 noul, 16 score and 7 choice questions, and a
model-generated consensus target per question (the dataset's default reference; Astra + Fable,
not human labels). Each question is sent as its own request ("question_mode: one", as the
dataset's candidates ran), with the document as `state`:

  noul    {"type": "noul",   "instructions", "criteria": {"true": <True level>, "false": <False>}}
  choice  {"type": "choice", "instructions", "criteria": {<name>: <description>, ...}}
  score   {"type": "score",  "instructions", "criteria": [<level descriptions, by value>]}

Scoring is the dataset's own (README / dataset.json):
  noul, choice  1 - Jensen-Shannon divergence, base-2 logs, against the consensus probabilities;
  score         1 - |expected - consensus expected_score| / (max level value - min level value);
  overall       the equal-weight mean of the three type means. A failed request scores 0.
`--self-check` re-scores every published prediction in the subset with this code and compares
it with the dataset's own recorded score before any model is asked (the metric's mechanism
check), and prints the published models' numbers on the same subset.

  python -I evalsafe_onet.py --out DIR --docs 30 --self-check            # no server
  python -I evalsafe_onet.py --out DIR --docs 30 --model <served id>     # server on :8000
"""
import argparse
import json
import math
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "typesafeAI/evalsafe-onet"
#: The snapshot this was written against (2026-09-29); resolved to the full sha at start-up.
REVISION = "bda14bdd85be"
KINDS = ("noul", "score", "choice")


def _load(name, revision):
    p = hf_hub_download(REPO, f"data/{name}.parquet", repo_type="dataset", revision=revision)
    return pq.read_table(p).to_pylist()


def _j(v):
    return json.loads(v) if isinstance(v, str) else v


def jsd2(p, q):
    """Jensen-Shannon divergence with base-2 logs (not its square root)."""
    def kl(a, m):
        return sum(x * math.log2(x / y) for x, y in zip(a, m) if x > 0)
    m = [(x + y) / 2 for x, y in zip(p, q)]
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def levels_by_value(qj):
    return sorted(qj["levels"], key=lambda lv: lv["value"])


def to_spec(kind, qj):
    if kind == "noul":
        by_label = {str(lv.get("label", "")).lower(): lv for lv in qj["levels"]}
        crit = {side: by_label[side]["description"] for side in ("true", "false")
                if by_label.get(side, {}).get("description")}
        spec = {"type": "noul", "instructions": qj["instruction"]}
        if crit:
            spec["criteria"] = crit
        return spec
    if kind == "choice":
        return {"type": "choice", "instructions": qj["instruction"],
                "criteria": {c["name"]: c.get("description") or None for c in qj["choices"]}}
    if kind == "score":
        return {"type": "score", "instructions": qj["instruction"],
                "criteria": [lv.get("description") or str(lv["value"]) for lv in levels_by_value(qj)]}
    raise ValueError(kind)


def score_one(kind, qj, pred, cons):
    """pred: {"probs": {option: p}} or {"expected": x}; cons: the dataset's consensus dict."""
    opts = [o["option"] for o in cons["probabilities"]]
    ref = [o["probability"] for o in cons["probabilities"]]
    if kind == "score":
        vals = [lv["value"] for lv in levels_by_value(qj)]
        return 1.0 - abs(pred["expected"] - cons["expected_score"]) / (max(vals) - min(vals))
    got = [pred["probs"].get(o, 0.0) for o in opts]
    return 1.0 - jsd2(got, ref)


def from_published(kind, qj, prediction):
    if kind == "score":
        return {"expected": prediction["expected_score"]}
    return {"probs": {o["option"]: o["probability"] for o in prediction["probabilities"]}}


def from_systemone(kind, qj, answer):
    probs = answer["probabilities"]
    if kind == "noul":
        return {"probs": {"true": probs["yes"], "false": probs["no"]}}
    if kind == "choice":
        return {"probs": dict(probs)}
    vals = [lv["value"] for lv in levels_by_value(qj)]
    return {"expected": sum(vals[int(i)] * p for i, p in probs.items())}


def summarize(rows):
    by = {k: [r["score"] for r in rows if r["kind"] == k] for k in KINDS}
    means = {k: (sum(v) / len(v) if v else float("nan")) for k, v in by.items()}
    return {"overall": sum(means.values()) / len(means), "by_type": means,
            "n": {k: len(v) for k, v in by.items()},
            "failed": sum(1 for r in rows if r.get("failed"))}


def post(url, body, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read())
        except ValueError:
            return e.code, None
        finally:
            e.close()
    except (OSError, ValueError) as e:
        return 0, {"error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", type=int, default=30, help="the first N documents of `cases`")
    ap.add_argument("--model")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/systemone")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from huggingface_hub import HfApi
    revision = HfApi().dataset_info(REPO, revision=REVISION).sha
    cases = _load("cases", revision)[: a.docs]
    keep = {c["case_id"]: i for i, c in enumerate(cases)}
    qs = [q for q in _load("questions", revision) if q["case_id"] in keep]
    qs.sort(key=lambda q: (keep[q["case_id"]], q["question_instance_id"]))
    print(f"{REPO}@{revision[:12]}: first {len(cases)} documents, {len(qs)} questions "
          f"({', '.join(f'{k} {sum(q['kind'] == k for q in qs)}' for k in KINDS)})", flush=True)

    if a.self_check:
        ids = {q["question_instance_id"] for q in qs}
        qmap = {q["question_instance_id"]: q for q in qs}
        res = [r for r in _load("run_results", revision) if r["question_instance_id"] in ids]
        worst, checked, per_model = 0.0, 0, {}
        for r in res:
            q = qmap[r["question_instance_id"]]
            qj, cons, pred = _j(q["question_json"]), _j(r["consensus"]), _j(r["prediction"])
            recorded = _j(r["scores"])
            rec = recorded[0]["value"] if recorded else None
            ok = r["status"] == "ok" and pred and pred.get("status") == "ok"
            mine = score_one(q["kind"], qj, from_published(q["kind"], qj, pred), cons) if ok else 0.0
            if ok and rec is not None:
                worst = max(worst, abs(mine - rec))
                checked += 1
            name = _j(r["model"])["name"]
            per_model.setdefault(name, []).append({"kind": q["kind"], "score": mine,
                                                   "failed": not ok})
        print(f"metric check: {checked} published predictions re-scored, max |mine - recorded| "
              f"= {worst:.2e} -> {'METRIC_OK' if worst < 1e-9 else 'METRIC_MISMATCH'}", flush=True)
        board = {m: summarize(rows) for m, rows in per_model.items()}
        for m, s in sorted(board.items(), key=lambda kv: -kv[1]["overall"]):
            bt = s["by_type"]
            print(f"  {m:<45s} overall {s['overall']:.4f}  noul {bt['noul']:.4f}  score "
                  f"{bt['score']:.4f}  choice {bt['choice']:.4f}  failed {s['failed']}")
        with open(os.path.join(a.out, "published_on_subset.json"), "w") as f:
            json.dump({"revision": revision, "docs": a.docs, "max_abs_metric_diff": worst,
                       "checked": checked, "board": board}, f, indent=1)
        if worst >= 1e-9:
            return 1
        if not a.model:
            return 0

    def ask(q):
        qj, cons = _j(q["question_json"]), _j(q["consensus"])
        body = {"model": a.model, "state": _j(q["state_json"]),
                "questions": {"q": to_spec(q["kind"], qj)},
                "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.perf_counter()
        status, doc = post(a.url, body)
        ms = (time.perf_counter() - t0) * 1000
        row = {"id": q["question_instance_id"], "kind": q["kind"], "status": status,
               "ms": round(ms, 1)}
        try:
            pred = from_systemone(q["kind"], qj, doc["answers"]["q"])
            row.update(pred=pred, score=score_one(q["kind"], qj, pred, cons), failed=False)
        except (KeyError, TypeError, ValueError, IndexError) as e:
            row.update(score=0.0, failed=True,
                       error=f"{type(e).__name__}: {json.dumps(doc)[:300] if doc else e}")
        return row

    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(ask, qs))
    wall = time.perf_counter() - t0
    s = summarize(rows)
    ms = sorted(r["ms"] for r in rows)
    s.update(model=a.model, revision=revision, docs=a.docs, wall_s=round(wall, 1),
             workers=a.workers, ms_p50=ms[len(ms) // 2], ms_p90=ms[int(len(ms) * 0.9)])
    with open(os.path.join(a.out, "predictions.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(s, f, indent=1)
    bt = s["by_type"]
    print(f"{a.model}: overall {s['overall']:.4f}  noul {bt['noul']:.4f}  score {bt['score']:.4f}  "
          f"choice {bt['choice']:.4f}  failed {s['failed']}/{len(rows)}  wall {wall:.0f}s "
          f"({len(rows) / wall:.1f} q/s, {a.workers} workers)  ms p50 {s['ms_p50']:.0f} "
          f"p90 {s['ms_p90']:.0f}", flush=True)
    if s["failed"]:
        print("  first failure:", next(r.get("error") for r in rows if r.get("failed")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
