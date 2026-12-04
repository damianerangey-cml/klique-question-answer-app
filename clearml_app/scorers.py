"""Ready-made scorers: an optional library, not part of the core.

`app.evaluate` has no default scorers and knows nothing about the app it scores. These are common ones, written
against the general contract only - the row, the entrypoint's output (any shape), the request's trace and an
optional judge (a declared component that answers OpenAI-style chat completions):

    from clearml_app.scorers import correctness, groundedness, retrieval_recall
    app.evaluate(fn, eval_set="golden", scorers=[correctness, groundedness, retrieval_recall], judge=llm)

Importing this module also registers them by name ("correctness", ...). Write your own with `@scorer`.
"""
from __future__ import annotations

import json
from typing import Any

from .evals import scorer


def as_text(value: Any) -> str:
    """An output or a step's result as text: strings as they are, anything else as JSON."""
    return value if isinstance(value, str) else json.dumps(value, default=str)


def ask_judge(judge, prompt: str, max_tokens: int = 4) -> str:
    """One chat completion from the judge component, lower-cased."""
    import requests
    r = requests.post(f"{judge.url}/v1/chat/completions", headers=judge.headers, timeout=120, json={
        "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_tokens})
    return r.json()["choices"][0]["message"]["content"].strip().lower()


def _step_outputs(trace: dict, kind: str) -> str:
    return " ".join(as_text(s.get("outputs")) for s in (trace or {}).get("spans") or [] if s.get("kind") == kind)


@scorer(name="correctness")
def correctness(row, output, trace, judge):
    """The judge compares the output with the row's `expected`. Not applicable without both."""
    if not row.get("expected") or judge is None or output is None:
        return None
    verdict = ask_judge(judge, (
        "Does the OUTPUT give the same essential information as the REFERENCE? Reply with one word, yes or no.\n\n"
        f"INPUT: {json.dumps(row['inputs'])}\nREFERENCE: {as_text(row['expected'])}\nOUTPUT: {as_text(output)}"))
    return verdict.startswith("yes")


@scorer(name="groundedness")
def groundedness(row, output, trace, judge):
    """The judge checks the output against what the request's retriever steps returned. Not applicable when the
    request had no retriever step."""
    context = _step_outputs(trace, "retriever")[:6000]
    if judge is None or output is None or not context:
        return None
    verdict = ask_judge(judge, (
        "Is every claim in the OUTPUT supported by the CONTEXT? Reply with one word, yes or no.\n\n"
        f"CONTEXT: {context}\nOUTPUT: {as_text(output)}"))
    return verdict.startswith("yes")


@scorer(name="retrieval_recall")
def retrieval_recall(row, output, trace, judge):
    """Whether any of the row's `expected_sources` appears in what the request's retriever steps returned. Not
    applicable without `expected_sources` or a retriever step."""
    want = row.get("expected_sources")
    got = _step_outputs(trace, "retriever").lower()
    if not want or not got:
        return None
    return any(str(w).lower() in got for w in want)
