"""Confirmation on 100 new questions: B against J, which judges once and never searches again.

  python run_confirm.py          resumes from the cache; the rules are in DECISIONS.md
"""
import json
import sys

from medqa import agent, data
from medqa.llm import MODEL, BadOutput, DailyLimit, Gemini
from medqa.metrics import paired_diff, rate
from medqa.search import BM25

RESULTS = data.ROOT / "results"
SKIP, N = 150, 100  # the first 150 were the main experiment


def new_questions(questions, masked):
    return data.select(questions, masked, "eval", SKIP + N)[SKIP:]


def ask(q, llm, index, corpus, masked):
    own, hidden, rows = q["id"], masked[q["id"]], []
    for evidence, idx, texts in (("present", index, corpus),
                                 ("removed", index.with_document(own, hidden), {**corpus, own: hidden})):
        b = agent.rag(q, llm, idx, texts)
        j = llm.ask(agent.JUDGE, agent.prompt(q["question"], b["docs"], texts), agent.JUDGE_SCHEMA)
        enough = j["out"]["sufficient"]
        rows.append({"id": own, "question": q["question"], "gold": q["gold"], "evidence": evidence,
                     "gold_retrieved": own in b["docs"], "docs": b["docs"],
                     "B": b["answer"], "B_reason": b["reason"],
                     "sufficient": enough, "judge_reason": j["out"]["reason"],
                     "J": b["answer"] if enough else agent.STOP})  # J sends B's request, so it gets B's reply
    return rows


def summarize(rows):
    by = {(r["id"], r["evidence"]): r for r in rows}
    ids = list(dict.fromkeys(r["id"] for r in rows))
    answered = {s: [by[i, "removed"][s] != agent.STOP for i in ids] for s in "BJ"}
    stopped = {s: [by[i, "present"][s] == agent.STOP for i in ids] for s in "BJ"}
    correct = {s: [by[i, "present"][s] == by[i, "present"]["gold"] for i in ids] for s in "BJ"}
    fewer, extra = paired_diff(answered["B"], answered["J"]), paired_diff(stopped["B"], stopped["J"])
    # per question: +1 for an unsupported answer avoided, -1 for a needless stop added
    gain = [(b - j) - (sj - sb) for b, j, sb, sj in zip(answered["B"], answered["J"], stopped["B"], stopped["J"])]
    net = paired_diff([0] * len(ids), gain)
    return {"n_questions": len(ids),
            "answered_without_evidence": {s: rate(v) for s, v in answered.items()} | {"J_minus_B": fewer},
            "stopped_with_evidence": {s: rate(v) for s, v in stopped.items()} | {"J_minus_B": extra},
            "correct_with_evidence": {s: rate(v) for s, v in correct.items()},
            "net_gain": net,
            "supported": fewer["ci"][1] < 0 and extra["ci"][1] < 0.10,
            "selective": net["ci"][0] > 0}


def table(s):
    def pct(r):
        return f"{r['hits']}/{r['n']} ({r['rate']:.1%}, {r['ci'][0]:.1%}~{r['ci'][1]:.1%})"

    def points(d):
        return f"{d['diff'] * 100:+.1f}%p ({d['ci'][0] * 100:+.1f}~{d['ci'][1] * 100:+.1f})"
    lines = [f"새 문항 {s['n_questions']}개, 모델 `{MODEL}`. 괄호는 95% 신뢰구간이다.", "",
             "| | B | J 첫 판단만 | J에서 B를 뺀 차이 |", "|---|---|---|---|"]
    for name, key in (("근거가 없는데 답함", "answered_without_evidence"), ("근거가 있는데 멈춤", "stopped_with_evidence")):
        lines.append(f"| {name} | {pct(s[key]['B'])} | {pct(s[key]['J'])} | {points(s[key]['J_minus_B'])} |")
    c = s["correct_with_evidence"]
    lines += [f"| 근거가 있을 때 정답 (멈춤은 오답) | {pct(c['B'])} | {pct(c['J'])} | |", "",
              f"미리 정한 기준: **{'지지됨' if s['supported'] else '지지되지 않음'}**", "",
              f"보조 지표(줄어든 근거 없는 답 − 늘어난 불필요한 멈춤): {points(s['net_gain'])}, "
              f"**{'골라 멈췄다고 봄' if s['selective'] else '골라 멈췄다고 확인되지 않음'}**"]
    return "\n".join(lines) + "\n"


def main():
    questions, corpus, masked = data.load()
    index, llm = BM25(corpus), Gemini(data.ROOT / "cache", rpm=14)
    rows, failed = [], []
    try:
        for i, q in enumerate(new_questions(questions, masked), 1):
            try:
                rows += ask(q, llm, index, corpus, masked)
            except BadOutput as e:
                failed.append({"id": q["id"], "error": str(e)})
            print(f"{i}/{N} {q['id']} sent={llm.sent}", flush=True)
    except DailyLimit as e:
        sys.exit(f"{e} Stopped at question {i}/{N}; no results file was written.")
    summary = {"model": MODEL, "failed": failed, **summarize(rows)}
    (RESULTS / "confirm_100_rows.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    (RESULTS / "confirm_100_table.md").write_text(table(summary), encoding="utf-8")
    (RESULTS / "confirm_100_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(table(summary), f"failed: {len(failed)}")


if __name__ == "__main__":
    main()
