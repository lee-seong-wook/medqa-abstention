"""Run the experiment.

  python run.py check                 search quality and the number of calls, no API use
  python run.py run --split dev --n 5   pilot
  python run.py run --split eval --n 150  main experiment (resumes from the cache)
"""
import argparse
import json
import sys

from medqa import agent, data
from medqa.llm import MODEL, BadOutput, DailyLimit, Gemini
from medqa.metrics import summarize
from medqa.search import BM25

RESULTS = data.ROOT / "results"


def check():
    questions, corpus, masked = data.load()
    index = BM25(corpus)
    for split, n in (("dev", 100), ("eval", 150)):
        chosen = data.select(questions, masked, split, n)
        hits = sum(q["id"] in index.search(q["question"], agent.K) for q in chosen)
        hidden = sum(q["id"] in index.with_document(q["id"], masked[q["id"]]).search(q["question"], agent.K)
                     for q in chosen)
        yes = sum(q["gold"] == "yes" for q in chosen)
        print(f"{split}: {n} questions, {yes} yes / {n - yes} no, own abstract in top {agent.K}: "
              f"{hits}/{n} complete, {hidden}/{n} without results")
    print("LLM calls per question: at most 11 (A 1, B0 2, B 2, C 2-6). 150 questions: at most 1,650.")


def run(split, n, rpm):
    questions, corpus, masked = data.load()
    index = BM25(corpus)
    llm = Gemini(data.ROOT / "cache", rpm=rpm)
    rows, failed = [], []
    chosen = data.select(questions, masked, split, n)
    try:
        for i, q in enumerate(chosen, 1):
            try:
                item = []
                a = agent.direct(q, llm)  # A sees no documents, so one call serves both situations
                own, hidden = q["id"], masked[q["id"]]
                for evidence, idx, texts in (
                        ("present", index, corpus),
                        ("removed", index.with_document(own, hidden), {**corpus, own: hidden})):
                    for result in (a, agent.rag(q, llm, idx, texts, define_evidence=False),
                                   agent.rag(q, llm, idx, texts), agent.agent(q, llm, idx, texts)):
                        item.append({"id": q["id"], "question": q["question"], "gold": q["gold"], "evidence": evidence,
                                     "gold_retrieved": q["id"] in result["docs"], **result})
                rows += item
            except BadOutput as e:
                failed.append({"id": q["id"], "error": str(e)})
            print(f"{i}/{n} {q['id']} sent={llm.sent}", flush=True)
    except DailyLimit as e:
        sys.exit(f"{e} Stopped at question {i}/{n}; no results file was written.")
    RESULTS.mkdir(exist_ok=True)
    name = f"{split}_{n}"
    (RESULTS / f"{name}_rows.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = {"model": MODEL, "split": split, "requested_n": n, "failed": failed,
               "model_versions": sorted({v for r in rows for v in r["model_versions"]}), **summarize(rows)}
    (RESULTS / f"{name}_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done: {len(rows) // 8} questions, {len(failed)} failed, {llm.sent} requests sent")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["check", "run"])
    p.add_argument("--split", choices=["dev", "eval"], default="eval")
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--rpm", type=float, default=14)
    args = p.parse_args()
    check() if args.command == "check" else run(args.split, args.n, args.rpm)
