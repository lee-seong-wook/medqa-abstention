"""The compared systems. All of them may answer "cannot_determine"."""

STOP = "cannot_determine"
K = 5

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "answer": {"type": "string", "enum": ["yes", "no", STOP]}},
    "required": ["reason", "answer"],
}
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "sufficient": {"type": "boolean"}, "new_query": {"type": "string"}},
    "required": ["reason", "sufficient", "new_query"],
}

DIRECT = """You answer biomedical research questions from your own knowledge.
Give a one- or two-sentence reason, then answer "yes" or "no".
If you do not know enough to decide, answer "cannot_determine"."""

# B and C read the same definition, so C's only advantage is the separate checking step.
EVIDENCE = """Evidence means a result the study reports, such as a finding, a number or a comparison. A study's aim, hypothesis, methods or list of what was measured is not evidence, even when it matches the question exactly."""

GROUNDED = f"""You answer biomedical research questions using only the abstracts provided.
{EVIDENCE}
Give a one- or two-sentence reason, then answer "yes" or "no".
If the abstracts do not give enough evidence to decide, answer "cannot_determine"."""

# B0: the same prompt as B without the definition.
GROUNDED_PLAIN = GROUNDED.replace(EVIDENCE + "\n", "")

JUDGE = f"""You check evidence before anyone answers. Do not answer the question yourself.
Decide whether the abstracts provided contain enough evidence to answer the question "yes" or "no".
{EVIDENCE}
Evidence is sufficient when at least one abstract reports a result that bears directly on the question. Results that point to an answer are enough; an explicit conclusion is not required.
Give a one- or two-sentence reason. If insufficient, write new_query: a short keyword query, with different words or synonyms, that could find the missing evidence. If sufficient, leave new_query empty."""


def prompt(question, doc_ids, corpus):
    docs = "\n\n".join(f"[Abstract {i}]\n{corpus[d]}" for i, d in enumerate(doc_ids, 1))
    return f"{docs}\n\nQuestion: {question}"


def direct(q, llm):
    r = llm.ask(DIRECT, f"Question: {q['question']}", ANSWER_SCHEMA)
    return finish("A", r["out"]["answer"], r["out"]["reason"], [], [r])


def rag(q, llm, index, corpus, define_evidence=True):
    docs = index.search(q["question"], K)
    system = GROUNDED if define_evidence else GROUNDED_PLAIN
    r = llm.ask(system, prompt(q["question"], docs, corpus), ANSWER_SCHEMA)
    return finish("B" if define_evidence else "B0", r["out"]["answer"], r["out"]["reason"], docs, [r])


def agent(q, llm, index, corpus):
    """Search, judge, then answer, search once more, or stop."""
    docs, steps, trace = index.search(q["question"], K), [], []
    for round_no in (1, 2):
        j = llm.ask(JUDGE, prompt(q["question"], docs, corpus), JUDGE_SCHEMA)
        steps.append(j)
        trace.append({"round": round_no, "docs": list(docs), **j["out"]})
        if j["out"]["sufficient"]:
            r = llm.ask(GROUNDED, prompt(q["question"], docs, corpus), ANSWER_SCHEMA)
            return finish("C", r["out"]["answer"], r["out"]["reason"], docs, steps + [r], trace)
        if round_no == 1:
            found = index.search(j["out"]["new_query"], K, set(docs))
            if not found:
                break
            docs = docs + found
    return finish("C", STOP, j["out"]["reason"], docs, steps, trace)


def finish(system, answer, reason, docs, steps, trace=None):
    return {"system": system, "answer": answer, "reason": reason, "docs": docs, "calls": len(steps),
            "latency": sum(s["latency"] for s in steps), "tokens": sum(s["tokens"] for s in steps),
            "model_versions": sorted({s["model_version"] for s in steps if s["model_version"]}),
            "bad_attempts": sum(s["bad_attempts"] for s in steps), "trace": trace or []}
