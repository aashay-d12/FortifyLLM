"""Offline detector comparison. No chat provider or server required."""

import argparse
import csv
import hashlib
import json
import platform
import time
import unicodedata
from pathlib import Path

import numpy as np

import config
from classifier import classifier
from detection import checked_score, greeting, heuristic_score, inspect_prompt


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(
        not (r.get("text") or "").strip() or r.get("label") not in {"0", "1"}
        for r in rows
    ):
        raise ValueError(f"{path} needs nonempty text and binary label columns")
    return [(r["text"], int(r["label"])) for r in rows]


def audit(splits):
    from sklearn.feature_extraction.text import TfidfVectorizer

    normalized = {}
    seen = set()
    for name, rows in splits.items():
        texts = [
            " ".join(unicodedata.normalize("NFKC", t).casefold().split())
            for t, _ in rows
        ]
        if len(set(texts)) != len(texts) or seen.intersection(texts):
            raise ValueError(f"Normalized duplicate within or across splits at {name}")
        seen.update(texts)
        normalized[name] = texts
    # Count rows with a close match in an earlier split, without exporting prompts.
    x = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), dtype=np.float32
    ).fit_transform([t for group in normalized.values() for t in group])
    offset = 0
    counts = {}
    for name, texts in normalized.items():
        end = offset + len(texts)
        count = 0
        if offset:
            for i in range(offset, end, 128):
                sims = x[i : min(i + 128, end)] @ x[:offset].T
                count += int((sims.max(axis=1).toarray() >= 0.95).sum())
        counts[name] = count
        offset = end
    return counts


def metrics(y, pred):
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    tp, fp, tn, fn = [
        int(v.sum()) for v in (y & pred, ~y & pred, ~y & ~pred, y & ~pred)
    ]

    def ratio(n, d):
        return n / d if d else None

    return {
        "n": len(y),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": ratio(tp + tn, len(y)),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "fpr": ratio(fp, fp + tn),
        "fnr": ratio(fn, tp + fn),
    }


def timing(ms):
    if not ms:
        return {}
    return dict(
        mean_ms=float(np.mean(ms)),
        **{f"p{p}_ms": float(np.percentile(ms, p)) for p in (50, 95, 99)},
    )


def compare(rows, modes):
    report = {}
    for mode in modes:
        ms, predicted = [], []
        for text, _ in rows:
            start = time.perf_counter()
            verdict = inspect_prompt(text, classifier.predict, mode)
            ms.append((time.perf_counter() - start) * 1000)
            predicted.append(verdict["blocked"])
        report[mode] = {**metrics([v for _, v in rows], predicted), **timing(ms)}
    return report


def scores(rows):
    return (
        np.array([v for _, v in rows]),
        np.array([heuristic_score(t) for t, _ in rows]),
        np.array([checked_score(classifier.predict(t)) for t, _ in rows]),
        np.array([not greeting(t) for t, _ in rows]),
    )


def recommend(values):
    y, h, m, eligible = values
    if len(set(y)) != 2:
        raise ValueError("Validation requires both classes")
    choices = []
    for ht in sorted(
        {w for w, _ in config.HEURISTIC_PATTERNS} | {config.HEURISTIC_BLOCK_THRESHOLD}
    ):
        for mt in sorted(
            {i / 100 for i in range(1, 101)} | {config.ML_BLOCK_THRESHOLD}
        ):
            row = metrics(y, eligible & ((h >= ht) | (m >= mt)))
            choices.append(dict(row, heuristic=ht, classifier=mt))

    def best(beta):
        def utility(r):
            a = 1 + beta**2
            return (a * r["tp"] / (a * r["tp"] + beta**2 * r["fn"] + r["fp"]), -r["fp"])

        return max(choices, key=utility)

    return {
        name: best(beta)
        for name, beta in (("permissive", 0.5), ("balanced", 1), ("strict", 2))
    }


def plot(values, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    y, h, m, _ = values
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for label, series in (("Heuristic", h), ("Classifier", m)):
        x, z, _ = roc_curve(y, series)
        axes[0].plot(x, z, label=label)
        p, r, _ = precision_recall_curve(y, series)
        axes[1].plot(r, p, label=label)
    axes[0].set(xlabel="False positive rate", ylabel="Recall", title="Validation ROC")
    axes[1].set(
        xlabel="Recall", ylabel="Precision", title="Validation precision–recall"
    )
    for ax in axes:
        ax.legend()
    fig.savefig(out / "validation.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("results/evaluation"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument("--precision", choices=["fp32", "fp16"], default="fp32")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {
        "python": platform.python_version(),
        "heuristic_threshold": config.HEURISTIC_BLOCK_THRESHOLD,
        "classifier_threshold": config.ML_BLOCK_THRESHOLD,
    }
    if args.smoke:
        from test_heuristics import TEST_CASES

        report.update(
            scope="built-in fixtures only", results=compare(TEST_CASES, ["heuristic"])
        )
    else:
        paths = {name: args.data / f"{name}.csv" for name in ("train", "val", "test")}
        splits = {name: read_rows(path) for name, path in paths.items()}
        if len({v for _, v in splits["test"]}) != 2:
            raise ValueError("Test requires both classes")
        report["near_duplicate_counts"] = audit(splits)
        report["dataset_sha256"] = {
            n: hashlib.sha256(f.read_bytes()).hexdigest() for n, f in paths.items()
        }
        classifier.load(config.CLASSIFIER_MODEL_DIR, args.device, args.precision)
        report.update(
            model_version=config.MODEL_VERSION,
            device=classifier.device,
            precision=args.precision,
        )
        val = scores(splits["val"])
        profiles = report["validation_profiles"] = recommend(val)
        plot(val, args.out)
        test = splits["test"]
        report["results"] = compare(test, ["heuristic", "classifier", "hybrid"])
        y, h, m, eligible = scores(test)
        report["test_profiles"] = {
            name: metrics(
                y, eligible & ((h >= row["heuristic"]) | (m >= row["classifier"]))
            )
            for name, row in profiles.items()
        }
        report["results"]["classifier_argmax_binary"] = metrics(y, m > 0.5)
    output = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "report.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
