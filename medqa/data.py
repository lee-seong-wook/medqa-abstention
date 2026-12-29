"""Load PubMedQA and choose the questions."""
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
SEED = 20261226
RESULT_LABEL = re.compile("RESULT|FINDING|CONCLUSION|DISCUSSION|INTERPRETATION|IMPLICATION|COMMENT")


def load():
    """Return (questions, corpus, masked). The texts never hold the conclusion or the title.

    masked holds each abstract without its result sections, when it has some and other text remains.
    """
    raw = json.loads((RAW / "ori_pqal.json").read_text(encoding="utf-8"))
    official_test = set(json.loads((RAW / "test_ground_truth.json").read_text(encoding="utf-8")))
    questions = {
        pmid: {"id": pmid, "question": r["QUESTION"], "gold": r["final_decision"],
               "split": "eval" if pmid in official_test else "dev"}
        for pmid, r in raw.items()
    }
    corpus = {
        pmid: "\n".join(f"{label}: {text}" for label, text in zip(r["LABELS"], r["CONTEXTS"], strict=True))
        for pmid, r in raw.items()
    }
    masked = {}
    for pmid, r in raw.items():
        kept = [f"{label}: {text}" for label, text in zip(r["LABELS"], r["CONTEXTS"], strict=True)
                if not RESULT_LABEL.search(label)]
        if kept and len(kept) < len(r["LABELS"]):
            masked[pmid] = "\n".join(kept)
    return questions, corpus, masked


def select(questions, masked, split, n):
    """Fixed random order, so a smaller n is always the start of a larger one."""
    pool = sorted(q["id"] for q in questions.values() if q["split"] == split and q["gold"] in ("yes", "no")
                  and q["id"] in masked)
    random.Random(f"{SEED}-{split}").shuffle(pool)
    if n > len(pool):
        raise ValueError(f"{split} has only {len(pool)} usable questions")
    return [questions[pmid] for pmid in pool[:n]]
