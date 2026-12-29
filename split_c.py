"""Post-hoc: split system C into its first judgement and its second search. No API calls.

  python split_c.py

"Judge only" is what C would do without the second search: stop unless the first judgement
says the evidence is sufficient, then give B's answer (same prompt, same abstracts).
"""
import json

from medqa.agent import STOP
from medqa.data import ROOT
from medqa.metrics import paired_diff, rate

RESULTS = ROOT / "results"


def judge_only(b, c):
    return b["answer"] if c["trace"][0]["sufficient"] else STOP


def analyse(rows):
    by = {(r["id"], r["system"], r["evidence"]): r for r in rows}
    ids = sorted({r["id"] for r in rows})
    out = {}
    for name, evidence, wrong in (("answered_without_evidence", "removed", lambda a: a != STOP),
                                  ("stopped_with_evidence", "present", lambda a: a == STOP)):
        pairs = [(by[i, "B", evidence], by[i, "C", evidence]) for i in ids]
        for b, c in pairs:  # one round means C reused B's request, so the answers must agree
            assert len(c["trace"]) > 1 or not c["trace"][0]["sufficient"] or b["answer"] == c["answer"]
        b_wrong = [wrong(b["answer"]) for b, _ in pairs]
        only = [wrong(judge_only(b, c)) for b, c in pairs]
        c_wrong = [wrong(c["answer"]) for _, c in pairs]
        out[name] = {"B": rate(b_wrong), "judge_only": rate(only), "C": rate(c_wrong),
                     "judge_only_minus_B": paired_diff(b_wrong, only), "C_minus_judge_only": paired_diff(only, c_wrong)}
    removed = [by[i, "C", "removed"] for i in ids]
    second = [r for r in removed if len(r["trace"]) > 1]
    flipped = [r for r in second if r["trace"][1]["sufficient"]]
    answered = [r for r in flipped if r["answer"] != STOP]
    out["removed_condition"] = {
        "first_judgement_insufficient": sum(not r["trace"][0]["sufficient"] for r in removed),
        "second_judgements": len(second), "changed_to_sufficient": len(flipped),
        "answered_after_second_search": len(answered),
        "of_those_own_abstract_already_in_first_search": sum(r["id"] in r["trace"][0]["docs"] for r in answered),
        "of_those_own_abstract_was_first": sum(r["trace"][0]["docs"][0] == r["id"] for r in answered)}
    return out


if __name__ == "__main__":
    text = (RESULTS / "eval_150_rows.jsonl").read_text(encoding="utf-8")
    out = analyse([json.loads(line) for line in text.splitlines()])
    (RESULTS / "eval_150_split_c.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
