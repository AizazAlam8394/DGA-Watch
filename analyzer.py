"""Bridge between the dashboard and Member 2's analyze(domain).

Contract agreed on day 1:
    analyze(domain) -> {"label": "DGA"/"Legit" (or 1/0), "score": float 0..1 (P(DGA)),
                        "char_importance": [float 0..1, one per character]}

Until Member 2 delivers, a heuristic mock with the same output shape is used.
To switch to the real model, set the environment variable DGA_ANALYZE_MODULE to the
module that holds analyze() (default: "inference"), e.g.
    set DGA_ANALYZE_MODULE=inference        (Windows)
    export DGA_ANALYZE_MODULE=inference     (Linux/macOS)
"""
import hashlib
import importlib
import math
import os
import re
from collections import Counter

VOWELS = set("aeiou")


def _sld(domain: str) -> str:
    parts = domain.lower().strip(".").split(".")
    return parts[-2] if len(parts) >= 2 else parts[0]


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


def mock_analyze(domain: str) -> dict:
    """Heuristic stand-in: long consonant runs, digits and high entropy look 'DGA'."""
    domain = domain.lower().strip(".")
    name = _sld(domain)
    start = domain.find(name)
    runs = [(m.start(), m.end()) for m in re.finditer(r"[^aeiou0-9\-]{4,}", name)]
    in_run = set()
    for a, b in runs:
        in_run.update(range(a, b))
    longest = max((b - a for a, b in runs), default=0)
    digits = sum(ch.isdigit() for ch in name)

    z = (-5.0 + 0.55 * _entropy(name) + 0.18 * len(name) + 0.35 * longest
         + 0.25 * digits)
    score = 1 / (1 + math.exp(-(z - 1.5)))

    imp = [0.0] * len(domain)
    for i, ch in enumerate(name):
        v = 0.08
        if ch.isdigit():
            v = 0.8
        elif i in in_run:
            v = 0.55 + 0.08 * longest
        elif ch in "qxzjvk":
            v = 0.35
        h = int(hashlib.md5(f"{domain}{i}".encode()).hexdigest()[:2], 16) / 255
        imp[start + i] = min(1.0, v + 0.07 * h)
    peak = max(imp) or 1.0
    imp = [round(x / peak, 3) for x in imp]  # normalise 0..1 like real saliency
    return {"label": "DGA" if score >= 0.5 else "Legit",
            "score": round(score, 4), "char_importance": imp}


def get_analyzer():
    """Return (analyze_fn, description). Falls back to the mock if import fails."""
    module = os.environ.get("DGA_ANALYZE_MODULE", "inference")
    try:
        fn = importlib.import_module(module).analyze
        return fn, f"Real model ({module}.analyze)"
    except Exception as exc:  # module missing, checkpoint missing, etc.
        return mock_analyze, f"Mock analyzer ({type(exc).__name__}: using fake scores)"


def normalise(domain: str, result: dict) -> dict:
    """Make any analyze() output safe for the UI."""
    score = float(result.get("score", 0.0))
    imp = [max(0.0, min(1.0, float(x))) for x in result.get("char_importance", [])]
    imp = (imp + [0.0] * len(domain))[: len(domain)]  # align to displayed text
    return {"score": score, "importance": imp,
            "label": str(result.get("label", "DGA" if score >= 0.5 else "Legit"))}
