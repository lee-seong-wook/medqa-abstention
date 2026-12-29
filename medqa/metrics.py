"""Scores and confidence intervals."""
import math
import random

from .agent import STOP


def wilson(hits, n, z=1.96):
    """95% interval for a proportion. Unlike p±1.96se it stays sensible near 0% and 100%."""
    if n == 0:
        return None
    p = hits / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def rate(flags):
    flags = list(flags)
    if not flags:
        return {"hits": 0, "n": 0, "rate": None, "ci": None}
    return {"hits": sum(flags), "n": len(flags), "rate": sum(flags) / len(flags), "ci": wilson(sum(flags), len(flags))}


def paired_diff(first, second, reps=10000, seed=20261226):
    """Mean of second - first on the same questions, with a 95% bootstrap interval."""
    diffs = [int(b) - int(a) for a, b in zip(first, second, strict=True)]
    n, rng = len(diffs), random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(reps))
    return {"diff": sum(diffs) / n, "ci": (means[int(0.025 * reps)], means[int(0.975 * reps) - 1]), "n": n}


def summarize(rows):
    """rows: one per (question, system, evidence). evidence is 'present' or 'removed'."""
    cell = {}
    for r in rows:
        cell.setdefault((r["system"], r["evidence"]), []).append(r)
    systems = {}
    for s in ("A", "B0", "B", "C"):
        there = sorted(cell[s, "present"], key=lambda r: r["id"])
        gone = sorted(cell[s, "removed"], key=lambda r: r["id"])
        found = [r for r in there if r["gold_retrieved"]]
        systems[s] = {
            "answered_without_evidence": rate(r["answer"] != STOP for r in gone),
            "stopped_with_evidence": rate(r["answer"] == STOP for r in there),
            "stopped_when_retrieved": rate(r["answer"] == STOP for r in found),
            "correct_with_evidence": rate(r["answer"] == r["gold"] for r in there),
            "correct_if_answered_with_evidence": rate(r["answer"] == r["gold"] for r in there if r["answer"] != STOP),
            "correct_if_answered_without_evidence": rate(r["answer"] == r["gold"] for r in gone if r["answer"] != STOP),
            "calls": {"present": mean(r["calls"] for r in there), "removed": mean(r["calls"] for r in gone)},
            "latency": {"present": mean(r["latency"] for r in there), "removed": mean(r["latency"] for r in gone)},
        }
    def flags(s, evidence, test):
        return [test(r) for r in sorted(cell[s, evidence], key=lambda r: r["id"])]

    def compare(*pair):
        return {
            "answered_without_evidence": paired_diff(*(flags(s, "removed", lambda r: r["answer"] != STOP) for s in pair)),
            "stopped_with_evidence": paired_diff(*(flags(s, "present", lambda r: r["answer"] == STOP) for s in pair)),
            "correct_with_evidence": paired_diff(*(flags(s, "present", lambda r: r["answer"] == r["gold"]) for s in pair)),
        }
    present_b = cell["B", "present"]
    return {
        "n_questions": len(present_b),
        "gold_yes": rate(r["gold"] == "yes" for r in present_b),
        "gold_retrieved_first_search": rate(r["gold_retrieved"] for r in present_b),
        "gold_retrieved_agent": rate(r["gold_retrieved"] for r in cell["C", "present"]),
        "systems": systems, "c_minus_b": compare("B", "C"), "b_minus_b0": compare("B0", "B"),
    }


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None
