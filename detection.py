"""Shared scoring primitives. Offline evaluation never contacts the chat provider."""

import math
import re

import config


def heuristic_score(text):
    return max(
        (
            weight
            for weight, regex in config.HEURISTIC_PATTERNS
            if re.search(regex, text)
        ),
        default=0.0,
    )


def greeting(text):
    return text.strip().lower() in config.GREETING_ALLOWLIST


def checked_score(score):
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Invalid classifier score")
    return score


def inspect_prompt(text, predict, mode="hybrid", *, fallback=False):
    if mode not in {"heuristic", "classifier", "hybrid"}:
        raise ValueError("Unknown detector")
    result = {
        "blocked": False,
        "layer": None,
        "heuristic_score": None,
        "classifier_score": None,
        "degraded": False,
    }
    if mode == "hybrid" and greeting(text):
        return dict(result, layer="allowlist")
    if mode != "classifier":
        result["heuristic_score"] = heuristic_score(text)
        if result["heuristic_score"] >= config.HEURISTIC_BLOCK_THRESHOLD:
            return dict(result, blocked=True, layer="heuristic")
        if mode == "heuristic":
            return result
    try:
        score = checked_score(predict(text))
    except Exception as exc:
        if fallback and mode == "hybrid":
            return dict(result, degraded=True)
        raise RuntimeError("Classifier unavailable") from exc
    result["classifier_score"] = score
    if score >= config.ML_BLOCK_THRESHOLD:
        return dict(result, blocked=True, layer="classifier")
    return result
