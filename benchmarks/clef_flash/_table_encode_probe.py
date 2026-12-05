"""Encode the first N real rows of clef-flash's embed_tokens and lm_head as GLQ lookup tables.

Sizes the full --embed-bpw / --lm-head-bpw run before committing GPU hours to it: SQNR and
wall time per 16,384-row chunk, per table and rate, through the same `_quantize_lookup_table`
the quantizer calls. A 248,320-row table is 16 such chunks (the last one partial).

    python benchmarks/clef_flash/_table_encode_probe.py --snapshot <clef snapshot dir> \
        --rows 16384 --rates 2 3 4 [--shell4]

--shell4 adds the shell codebook at 4 bpw (two E8 stages, full Hadamard; 4096 is a power of
two, so no padding) as a reference point. The flags themselves only produce trellis.
"""
import argparse
import json
import os
import time

import torch

from glq.quantize_model import _ple_row_reader, _quantize_lookup_table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--rows", type=int, default=16384)
    ap.add_argument("--rates", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--shell4", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    with open(os.path.join(a.snapshot, "model.safetensors.index.json")) as f:
        weight_map = json.load(f)["weight_map"]
    shard_paths = {s: os.path.join(a.snapshot, s) for s in set(weight_map.values())}

    runs = [("trellis", k) for k in a.rates] + ([("shell", 4)] if a.shell4 else [])
    results = []
    for prefix in ("model.language_model.embed_tokens", "lm_head"):
        for cb, k in runs:
            spec = {"prefix": prefix, "codebook": cb, "bpw": k,
                    "block_diagonal": cb == "trellis"}
            n, width, read = _ple_row_reader(weight_map, shard_paths, spec)
            rows = (min(n, a.rows), width, read)
            shell_cb = None
            if cb == "shell":
                from glq.codebook import E8ShellCodebook
                shell_cb = E8ShellCodebook(device="cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            arts, sqnr = _quantize_lookup_table(spec, rows, device="cuda", codebook=shell_cb,
                                                label=f"{prefix} {cb}{k}")
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            nbytes = sum(t.numel() * t.element_size() for t in arts.values())
            r = {"table": prefix, "codebook": cb, "bpw": k, "rows": rows[0], "width": width,
                 "table_rows": n, "sqnr_db": round(sqnr, 2), "seconds": round(dt, 1),
                 "full_table_seconds_est": round(dt * n / rows[0], 0),
                 "bytes_per_row": round(nbytes / rows[0], 1),
                 "full_table_gib_est": round(nbytes / rows[0] * n / 2**30, 3)}
            print("RESULT", json.dumps(r), flush=True)
            results.append(r)
            del arts
            torch.cuda.empty_cache()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
