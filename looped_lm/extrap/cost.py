"""The cost of a looped walk against chain of thought, inside the trained range (README.md, "Cost: a
looped walk against chain of thought"). No training: trained runs only.

    python -m looped_lm.extrap.cost --latent RUN_DIR [RUN_DIR ...] --cot RUN_DIR [RUN_DIR ...] --out FILE.json
        [--depth_max 4] [--samples 1000] [--n_max 10] [--latency_queries 200] [--warmup 20]
        [--batches 256 1024] [--throughput_reps 5] [--flop_queries 4] [--device cuda]

Every query is the first query of a held-out sample (data.eval_set, the grid's sets), cut after
its "?": the same 397-token prompt for both sides, and for the latent side the same as the grid's
first-query readout (causal attention: nothing after the "?" is seen).

Latent runs (direct answers): first-query accuracy at every depth 1 ... depth_max and count
n = 1 ... n_max; n_start per depth (the smallest n at >= threshold); n_all, the smallest n at which
every depth is at >= threshold (the loop without halting: one count for every query); then the costs
at n_all for every depth ("single", the main figure) and at each depth's n_start ("oracle", what a
perfect halting rule would give). Chain-of-thought runs (path_sep, cot.py): greedy decoding with a
KV cache, ending by itself ("self_stop", the main figure) and with the oracle stop at the first node
written that the prompt lists as a target ("oracle": no pass for the end); accuracy, exact path,
nodes and tokens written, forward passes. The two oracles together: both sides halting perfectly.

Costs per (model, setting, depth):
- serial_layers: layer applications on the critical path. Latent: P + C n + K; chain of thought:
  (P + C + K) per forward pass, times the passes (1 + nodes written; oracle: the nodes written);
- flops: per query at batch 1, counted by torch.utils.flop_counter over flop_queries queries (mean);
- latency_ms: per query at batch 1, wall clock with the GPU synchronized (median and 90th percentile
  over latency_queries queries, after warmup ones); the answer read on the host as a decoder must;
- throughput: queries per second at each batch size (the prompts tiled; best of throughput_reps);
- memory: the peak allocated beyond the weights, at batch 1 and at each batch size (CUDA only); and
  the cache: chain of thought keeps every layer's keys and values for its whole sequence (bf16
  bytes); the latent loop keeps none to answer (kv_if_continued: what it would keep to go on
  generating, every layer application's keys and values over the prompt).
- slopes (per run and setting): the added serial layers, median latency and FLOPs per extra hop,
  (value at depth_max - value at depth 1) / (depth_max - 1): at small depths the constants (prelude,
  coda, the first iteration, the end pass) dominate the absolute values.
The log ends with both comparisons side by side. Eager mode, bf16 autocast on CUDA, for both.

Every run's ckpt_latest.pt must exist before anything is measured. The JSON is rewritten after each
model ("complete": false until the last one), so a later failure keeps the finished models. The device name is recorded: the times are its times.
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from .cot import cot_accuracy, decode, listed_targets
from .data import attention_mask, eval_set
from .grid import accuracy_by_n, load_run, refuse_frozen


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def _autocast(device, amp):
    return torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16, enabled=amp)


def prompts_of(batch: dict) -> torch.Tensor:
    """The first query's prompt of every sample, up to and including its "?" (one length per set)."""
    P = int(batch["pos"][0, 0]) + 1
    if not bool((batch["pos"][:, 0] + 1 == P).all()):
        raise ValueError("first-query prompts of different lengths")
    return batch["tokens"][:, :P]


@torch.no_grad()
def latent_answer(model, prompts: torch.Tensor, n: int, isolate: bool) -> torch.Tensor:
    """The answer at the prompt's last position after n iterations."""
    hidden = model(prompts, attn_mask=attention_mask(prompts, isolate), n_loops=n)
    return model.head(hidden[:, -1]).argmax(-1)


def _flops(fn, queries) -> float:
    total = 0
    for q in queries:
        with FlopCounterMode(display=False) as fc:
            fn(q)
        total += fc.get_total_flops()
    return total / len(queries)


def _latency(fn, queries, warmup: int, device) -> dict:
    for q in queries[:warmup]:
        fn(q)
    times = []
    for q in queries[warmup:]:
        _sync(device)
        t0 = time.perf_counter()
        fn(q)
        _sync(device)
        times.append(1000 * (time.perf_counter() - t0))
    times.sort()
    return {"median": statistics.median(times), "p90": times[int(0.9 * (len(times) - 1))], "queries": len(times)}


def _peak(fn, arg, device):
    """Peak memory allocated beyond what was allocated before (bytes; None off CUDA)."""
    if torch.device(device).type != "cuda":
        fn(arg)
        return None
    _sync(device)
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn(arg)
    _sync(device)
    return torch.cuda.max_memory_allocated() - base


def _throughput(fn, prompts, batches, reps: int, device) -> dict:
    out = {}
    for B in batches:
        x = prompts.repeat((B + len(prompts) - 1) // len(prompts), 1)[:B]
        try:
            fn(x)  # warm-up
            best = None
            for _ in range(reps):
                _sync(device)
                t0 = time.perf_counter()
                fn(x)
                _sync(device)
                dt = time.perf_counter() - t0
                best = dt if best is None else min(best, dt)
            out[str(B)] = {"queries_per_s": B / best, "peak_bytes": _peak(fn, x, device)}
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            out[str(B)] = {"queries_per_s": None, "peak_bytes": None, "oom": True}
    return out


def kv_bytes(layers: int, model, tokens: int, bytes_per: int = 2) -> int:
    """Keys and values of `layers` layer applications over `tokens` positions (bf16 by default)."""
    c = model.config
    return layers * 2 * c.num_heads * c.head_dim * tokens * bytes_per


def measure(fn, prompts, args, device) -> dict:
    """flops, latency_ms, throughput and peak memory of fn (one call answers a batch of prompts)."""
    singles = [prompts[i:i + 1] for i in range(min(len(prompts), args.warmup + args.latency_queries))]
    return {"flops": _flops(fn, singles[:args.flop_queries]),
            "latency_ms": _latency(fn, singles, args.warmup, device),
            "peak_bytes_batch1": _peak(fn, singles[0], device),
            "throughput": _throughput(fn, prompts, args.batches, args.throughput_reps, device)}


def latent_report(run_dir: str, args, device, amp: bool) -> dict:
    model, t, data, ck = load_run(run_dir, "latest", device)
    refuse_frozen(t, "cost.py")
    model.eval()
    isolate = bool(t.get("edge_isolation", False))
    c = model.config
    sets = {d: eval_set(data, d, args.samples) for d in range(1, args.depth_max + 1)}
    acc = {d: accuracy_by_n(model, sets[d], args.n_max, device, amp, isolate=isolate)["first"] for d in sets}
    n_start = {d: next((n for n, a in enumerate(a_d, 1) if a >= args.threshold), None) for d, a_d in acc.items()}
    n_all = next((n for n in range(1, args.n_max + 1) if all(acc[d][n - 1] >= args.threshold for d in acc)), None)
    out = {"run": run_dir, "step": ck["step"], "edge_isolation": isolate,
           "walk_supervision": bool(t.get("walk_supervision", False)), "num_params": model.num_params(),
           "layers": {"prelude": c.prelude_layers, "core": c.core_layers, "coda": c.coda_layers},
           "acc": {str(d): a for d, a in acc.items()}, "n_start": {str(d): n for d, n in n_start.items()},
           "n_all": n_all, "single": {}, "oracle": {}}
    for setting in ("single", "oracle"):
        for d in sets:
            n = n_all if setting == "single" else n_start[d]
            if n is None:
                out[setting][str(d)] = {"n": None}
                continue
            prompts = prompts_of(sets[d]).to(device)
            layers = c.prelude_layers + c.core_layers * n + c.coda_layers

            def fn(x, n=n):
                with _autocast(device, amp):
                    return latent_answer(model, x, n, isolate).tolist()  # on the host, as a decoder must
            row = {"n": n, "acc": acc[d][n - 1], "serial_layers": layers, "kv_bytes_kept": 0,
                   "kv_if_continued": kv_bytes(layers, model, prompts.shape[1])}
            row.update(measure(fn, prompts, args, device))
            out[setting][str(d)] = row
            print(f"latent {run_dir} {setting} d = {d}: n {n}, acc {row['acc']:.3f}, {layers} layers, "
                  f"{row['flops'] / 1e9:.2f} GFLOP, {row['latency_ms']['median']:.2f} ms", flush=True)
    return out


def cot_report(run_dir: str, args, device, amp: bool) -> dict:
    model, t, data, ck = load_run(run_dir, "latest", device)
    model.eval()
    if t.get("answer_format") != "path_sep":
        raise ValueError(f"{run_dir}: not a chain-of-thought run (answer_format {t.get('answer_format')!r})")
    c = model.config
    per_pass = c.prelude_layers + c.core_layers + c.coda_layers
    max_nodes = args.depth_max + 4
    out = {"run": run_dir, "step": ck["step"], "num_params": model.num_params(), "layers_per_pass": per_pass,
           "self_stop": {}, "oracle": {}}
    for d in range(1, args.depth_max + 1):
        s = eval_set(data, d, args.samples)
        prompts = prompts_of(s).to(device)
        for setting, k in (("self_stop", 0), ("oracle", data.num_targets)):
            a = cot_accuracy(model, s, device, amp, max_nodes, oracle_targets=k)
            passes, tokens = a["mean_passes"] or 0.0, a["mean_tokens"] or 0.0

            def fn(x, k=k):
                with _autocast(device, amp):
                    return decode(model, x, max_nodes, stop_at=listed_targets(x, k) if k else None)["answer"].tolist()
            # the cache kept: the prompt and every token fed after it (2 per pass after the prefill)
            row = dict(a, generated_tokens=tokens, passes=passes, serial_layers=per_pass * passes,
                       kv_bytes_kept=kv_bytes(per_pass, model, prompts.shape[1] + round(2 * (passes - 1))))
            row.update(measure(fn, prompts, args, device))
            out[setting][str(d)] = row
            print(f"cot {run_dir} {setting} d = {d}: acc {a['acc']:.3f} (exact {a['exact']:.3f}), "
                  f"{a['mean_nodes'] or 0:.2f} nodes, {passes:.2f} passes, {row['serial_layers']:.1f} layers, "
                  f"{row['flops'] / 1e9:.2f} GFLOP, {row['latency_ms']['median']:.2f} ms", flush=True)
    return out


def slopes(rows: dict, lo: int, hi: int) -> dict:
    """The added cost per extra hop from depth lo to depth hi, (value(hi) - value(lo)) / (hi - lo):
    serial layers, median latency at batch 1 (ms) and FLOPs per query (None where a depth has no row)."""
    a, b = rows.get(str(lo), {}), rows.get(str(hi), {})
    if a.get("serial_layers") is None or b.get("serial_layers") is None or hi <= lo:
        return {"serial_layers": None, "latency_ms": None, "flops": None}
    return {"serial_layers": (b["serial_layers"] - a["serial_layers"]) / (hi - lo),
            "latency_ms": (b["latency_ms"]["median"] - a["latency_ms"]["median"]) / (hi - lo),
            "flops": (b["flops"] - a["flops"]) / (hi - lo)}


def side_by_side(res: dict, depth_max: int) -> str:
    """The log's table: main (latent at one n against chain of thought ending by itself) and oracle
    (both halting perfectly), per model and depth, then the slopes per extra hop."""
    lines = []
    ds = range(1, depth_max + 1)
    for title, lat_key, cot_key in (("main: latent one n, chain of thought ending by itself", "single", "self_stop"),
                                    ("oracle: both halting perfectly", "oracle", "oracle")):
        lines.append(f"== {title}")
        lines.append(f"{'model':<40} {'d':>2} {'acc':>6} {'n/passes':>9} {'layers':>7} {'GFLOP':>7} {'ms':>7}")
        models = [(r["run"], r[lat_key], "n") for r in res["latent"]] + [(r["run"], r[cot_key], "passes") for r in res["cot"]]
        for run, rows, count in models:
            for d in ds:
                row = rows.get(str(d), {})
                if row.get("serial_layers") is None:
                    lines.append(f"{os.path.basename(run):<40} {d:>2} {'-':>6}")
                    continue
                lines.append(f"{os.path.basename(run):<40} {d:>2} {row['acc']:>6.3f} {row[count]:>9.2f} "
                             f"{row['serial_layers']:>7.1f} {row['flops'] / 1e9:>7.2f} {row['latency_ms']['median']:>7.2f}")
            s = slopes(rows, 1, depth_max)
            if s["serial_layers"] is not None:
                lines.append(f"{'':<40} per hop: {s['serial_layers']:+.2f} layers, {s['flops'] / 1e9:+.3f} GFLOP, "
                             f"{s['latency_ms']:+.3f} ms")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m looped_lm.extrap.cost", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--latent", nargs="*", default=[])
    p.add_argument("--cot", nargs="*", default=[])
    p.add_argument("--out", required=True)
    p.add_argument("--depth_max", type=int, default=4)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--n_max", type=int, default=10)
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--latency_queries", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--batches", type=int, nargs="*", default=[256, 1024])
    p.add_argument("--throughput_reps", type=int, default=5)
    p.add_argument("--flop_queries", type=int, default=4)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    missing = [os.path.join(r, "ckpt_latest.pt") for r in args.latent + args.cot
               if not os.path.isfile(os.path.join(r, "ckpt_latest.pt"))]
    if missing:  # before measuring anything
        raise SystemExit("missing checkpoints, nothing measured:\n  " + "\n  ".join(missing))
    device = args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    amp = torch.device(device).type == "cuda"
    res = {"device": torch.cuda.get_device_name() if torch.device(device).type == "cuda" else "cpu",
           "torch": torch.__version__, "args": vars(args), "complete": False, "latent": [], "cot": []}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    def write():  # after every model, so that a later failure keeps the finished ones
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f, indent=1)
        os.replace(tmp, args.out)

    for r in args.latent:
        row = latent_report(r, args, device, amp)
        row["slopes"] = {k: slopes(row[k], 1, args.depth_max) for k in ("single", "oracle")}
        res["latent"].append(row)
        write()
    for r in args.cot:
        row = cot_report(r, args, device, amp)
        row["slopes"] = {k: slopes(row[k], 1, args.depth_max) for k in ("self_stop", "oracle")}
        res["cot"].append(row)
        write()
    res["complete"] = True
    write()
    print(side_by_side(res, args.depth_max), flush=True)
    print(f"wrote {args.out} ({res['device']})", flush=True)
    return res


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
