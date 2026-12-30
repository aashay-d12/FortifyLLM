"""Closed-loop, in-process screening benchmark. Never calls the provider."""

import argparse
import asyncio
import json
import platform
import time
from pathlib import Path

import psutil

import config
from benchmarks.evaluate import read_rows, timing
from classifier import classifier
from detection import inspect_prompt


async def run(rows, mode, concurrency, count):
    process = psutil.Process()
    process.cpu_percent()
    rss = [process.memory_info().rss]
    samples = []
    utilization = []
    work = iter(range(count))
    gpu = classifier.device == "cuda" and mode != "heuristic"
    if gpu:
        import torch

        torch.cuda.reset_peak_memory_stats()
    errors = 0
    blocked = 0

    async def sample():
        while True:
            rss.append(process.memory_info().rss)
            if gpu:
                try:
                    utilization.append(torch.cuda.utilization())
                except (ImportError, RuntimeError, AttributeError):
                    pass
            await asyncio.sleep(0.05)

    async def client():
        nonlocal errors, blocked
        for i in work:
            text = rows[i % len(rows)][0]
            t = time.perf_counter()
            try:
                verdict = await asyncio.to_thread(
                    inspect_prompt, text, classifier.predict, mode
                )
            except (RuntimeError, ValueError):
                errors += 1
            else:
                blocked += int(verdict["blocked"])
                samples.append((time.perf_counter() - t) * 1000)

    monitor = asyncio.create_task(sample())
    start = time.perf_counter()
    try:
        await asyncio.gather(*(client() for _ in range(concurrency)))
    finally:
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)
    seconds = time.perf_counter() - start
    return dict(
        concurrency=concurrency,
        attempts=count,
        errors=errors,
        failure_rate=errors / count,
        blocked=blocked,
        seconds=seconds,
        successes_per_second=len(samples) / seconds,
        cpu_percent=process.cpu_percent(),
        peak_sampled_rss_bytes=max(*rss, process.memory_info().rss),
        gpu_utilization_percent=sum(utilization) / len(utilization)
        if utilization
        else None,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if gpu else None,
        **timing(samples),
    )


def plot(runs, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for length in dict.fromkeys(row["input_tokens"] for row in runs):
        rows = sorted(
            (r for r in runs if r["input_tokens"] == length),
            key=lambda r: r["concurrency"],
        )
        for ax, metric, label in zip(
            axes,
            ("p95_ms", "successes_per_second"),
            ("P95 (ms)", "Checks/s"),
            strict=True,
        ):
            ax.plot(
                [r["concurrency"] for r in rows],
                [r.get(metric) for r in rows],
                marker="o",
                label=f"{length} tokens" if length else "Screening",
            )
            ax.set(xlabel="Concurrent clients", ylabel=label)
            ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path)
    p.add_argument(
        "--mode", choices=["heuristic", "classifier", "hybrid"], default="hybrid"
    )
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    p.add_argument(
        "--workload", choices=["mixed", "benign", "malicious"], default="mixed"
    )
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 10, 25, 50, 100])
    p.add_argument("--count", type=int, default=1000)
    p.add_argument("--out", type=Path, default=Path("results/load.json"))
    p.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        help="Synthetic input token lengths including special tokens",
    )
    args = p.parse_args()
    if not all(1 <= c <= args.count for c in args.concurrency):
        p.error("Concurrency must be between 1 and count")
    if args.lengths and (
        args.mode == "heuristic" or args.data or args.workload != "mixed"
    ):
        p.error(
            "Synthetic length sweep requires a tokenizer and no data or workload filter"
        )
    if args.data:
        rows = read_rows(args.data)
    else:
        from test_heuristics import TEST_CASES

        rows = TEST_CASES
    if args.workload != "mixed":
        rows = [(t, v) for t, v in rows if v == (args.workload == "malicious")]
    if not rows:
        p.error("Empty workload")
    start = time.perf_counter()
    if args.mode != "heuristic":
        classifier.load(config.CLASSIFIER_MODEL_DIR, args.device, args.precision)
    inspect_prompt("Warm up screening", classifier.predict, args.mode)
    result = {
        "mode": args.mode,
        "device": classifier.device or "cpu",
        "precision": args.precision,
        "platform": platform.platform(),
        "model_version": config.MODEL_VERSION,
        "load_and_first_check_ms": 1000 * (time.perf_counter() - start),
        "source": "synthetic" if args.lengths else ("csv" if args.data else "fixtures"),
        "workload": args.workload,
        "runs": [],
    }
    if classifier.device == "cuda":
        import torch

        result["gpu"] = torch.cuda.get_device_name()
    for length in args.lengths or [None]:
        if length is not None:
            tokenizer = classifier.tokenizer
            if not 4 <= length <= 512:
                p.error("Use token lengths between 4 and 512")
            text = " ".join(
                ["test"] * (length - tokenizer.num_special_tokens_to_add(pair=False))
            )
            if len(tokenizer(text)["input_ids"]) != length:
                p.error("Tokenizer did not produce requested length")
            rows = [(text, 0)]
        for c in args.concurrency:
            record = await run(rows, args.mode, c, args.count)
            result["runs"].append(dict(record, input_tokens=length))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot(result["runs"], args.out.with_suffix(".png"))
    print(args.out)
    if any(row["errors"] for row in result["runs"]):
        raise SystemExit("Screening failures detected. See report.")


if __name__ == "__main__":
    asyncio.run(main())
