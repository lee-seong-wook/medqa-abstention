"""Added condition: the question's own abstract is missing entirely (B0 and B only).

  python run_absent.py          run after `run.py run`; resumes from the cache
"""
import json
import sys

from medqa import agent, data
from medqa.llm import BadOutput, DailyLimit, Gemini
from medqa.metrics import paired_diff, rate
from medqa.search import BM25

RESULTS = data.ROOT / "results"
SYSTEMS = {"B0": False, "B": True}


def ask(q, llm, index, corpus):
    without = index.with_document(q["id"], "")  # an empty document scores 0, so it is never returned
    rows = []
    for define in SYSTEMS.values():
        r = agent.rag(q, llm, without, corpus, define_evidence=define)
        assert q["id"] not in r["docs"]
        rows.append({"id": q["id"], "question": q["question"], "gold": q["gold"], "evidence": "absent", **r})
    return rows


def compare(main_rows, absent_rows):
    """Answered with only the results removed, minus answered with the whole abstract missing."""
    out = {}
    for s in SYSTEMS:
        removed = {r["id"]: r["answer"] != agent.STOP for r in main_rows
                   if r["system"] == s and r["evidence"] == "removed"}
        absent = {r["id"]: r["answer"] != agent.STOP for r in absent_rows if r["system"] == s}
        ids = sorted(removed.keys() & absent.keys())
        out[s] = {"answered_results_removed": rate(removed[i] for i in ids),
                  "answered_abstract_absent": rate(absent[i] for i in ids),
                  "removed_minus_absent": paired_diff([absent[i] for i in ids], [removed[i] for i in ids])}
    return out


def table(summary):
    def pct(r):
        return f"{r['hits']}/{r['n']} ({r['rate']:.1%}, {r['ci'][0]:.1%}~{r['ci'][1]:.1%})"
    lines = ["| 방식 | 결과만 지웠을 때 답함 | 통째로 뺐을 때 답함 | 차이 (95% 구간) |", "|---|---|---|---|"]
    for s in SYSTEMS:
        c = summary[s]
        d = c["removed_minus_absent"]
        lines.append(f"| {s} | {pct(c['answered_results_removed'])} | {pct(c['answered_abstract_absent'])} | "
                     f"{d['diff'] * 100:+.1f}%p ({d['ci'][0] * 100:+.1f}~{d['ci'][1] * 100:+.1f}) |")
    confirmed = summary["B0"]["removed_minus_absent"]["ci"][0] > 0
    lines += ["", f"미리 정한 기준(B0 차이의 구간 전체가 0보다 큼): **{'확인됨' if confirmed else '확인되지 않음'}**"]
    return "\n".join(lines) + "\n"


def main(name="eval_150"):
    source = RESULTS / f"{name}_rows.jsonl"
    if not source.exists():
        sys.exit("Run `python run.py run` first.")
    main_rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    questions, corpus, _ = data.load()
    index = BM25(corpus)
    llm = Gemini(data.ROOT / "cache", rpm=14)
    ids = list(dict.fromkeys(r["id"] for r in main_rows))
    rows, failed = [], []
    try:
        for i, pmid in enumerate(ids, 1):
            try:
                rows += ask(questions[pmid], llm, index, corpus)
            except BadOutput as e:
                failed.append({"id": pmid, "error": str(e)})
            print(f"{i}/{len(ids)} {pmid} sent={llm.sent}", flush=True)
    except DailyLimit as e:
        sys.exit(f"{e} Stopped at question {i}/{len(ids)}; no results file was written.")
    summary = {"failed": failed, "model_versions": sorted({v for r in rows for v in r["model_versions"]}),
               **compare(main_rows, rows)}
    (RESULTS / f"{name}_absent_rows.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (RESULTS / f"{name}_absent_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS / f"{name}_absent_table.md").write_text(table(summary), encoding="utf-8")
    print(table(summary))


if __name__ == "__main__":
    main()
