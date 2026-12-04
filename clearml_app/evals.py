"""Eval sets and evaluation.

An eval set is a ClearML Dataset (in the app's project) holding `eval.jsonl`. Each row has `inputs` (the arguments
of the entrypoint) and any of `expected` (the right answer), `expected_sources`, `expected_tools`.

`run_eval` calls the app once per row (each call traced and tagged `eval`), scores every row, and reports on the
version: one scalar per scorer (title `eval`, series = scorer, the mean) and a per-row table.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from typing import Any, Callable

from clearml import Dataset


_SCORERS: dict[str, Callable] = {}


def scorer(fn: Callable | None = None, *, name: str | None = None):
    """Make a function `fn(row, output, trace, judge) -> float | bool | None` a scorer (None = not applicable)."""
    def deco(f):
        _SCORERS[name or f.__name__] = f
        f.scorer_name = name or f.__name__
        return f
    return deco(fn) if fn else deco


def _ask_judge(judge, prompt: str) -> str:
    import requests
    r = requests.post(f"{judge.url}/v1/chat/completions", headers=judge.headers, timeout=120, json={
        "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 4})
    return r.json()["choices"][0]["message"]["content"].strip().lower()


@scorer(name="correctness")
def _correctness(row, output, trace, judge):
    if not row.get("expected") or judge is None:
        return None
    answer = output.get("answer") if isinstance(output, dict) and "answer" in output else json.dumps(output, default=str)
    verdict = _ask_judge(judge, (
        "Does the ANSWER give the same essential information as the REFERENCE? Reply with one word, yes or no.\n\n"
        f"QUESTION: {json.dumps(row['inputs'])}\nREFERENCE: {row['expected']}\nANSWER: {answer}"))
    return verdict.startswith("yes")


@scorer(name="groundedness")
def _groundedness(row, output, trace, judge):
    if judge is None:
        return None
    context = " ".join(json.dumps(s.get("outputs"), default=str) for s in trace["spans"] if s["kind"] == "retriever")[:6000]
    if not context:
        return None
    answer = output.get("answer") if isinstance(output, dict) else str(output)
    verdict = _ask_judge(judge, (
        "Is every claim in the ANSWER supported by the CONTEXT? Reply with one word, yes or no.\n\n"
        f"CONTEXT: {context}\nANSWER: {answer}"))
    return verdict.startswith("yes")


@scorer(name="recall_at_k")
def _recall(row, output, trace, judge):
    want = row.get("expected_sources")
    if not want or not isinstance(output, dict):
        return None
    got = [str(s).lower() for s in output.get("sources") or []]
    return any(w.lower() in g or g in w.lower() for w in want for g in got)


def eval_set(app, name: str, rows: list[dict] | None) -> str:
    dataset_project = f"{app.project}/{app.name}"
    if rows is None:
        return Dataset.get(dataset_project=dataset_project, dataset_name=name, only_completed=True).id
    folder = tempfile.mkdtemp(prefix="eval-set-")
    with open(os.path.join(folder, "eval.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    try:
        parent = [Dataset.get(dataset_project=dataset_project, dataset_name=name, only_completed=True).id]
    except ValueError:
        parent = None
    ds = Dataset.create(dataset_name=name, dataset_project=dataset_project, parent_datasets=parent,
                        dataset_tags=["eval-set"], description=f"Eval set for {app.name}: {len(rows)} questions")
    ds.sync_folder(folder)
    ds.upload()
    ds.finalize()
    return ds.id


def run_eval(app, fn: Callable, name: str, scorers: list, judge) -> dict:
    ds = Dataset.get(dataset_project=f"{app.project}/{app.name}", dataset_name=name, only_completed=True)
    rows = [json.loads(line) for line in open(os.path.join(ds.get_local_copy(), "eval.jsonl")) if line.strip()]
    fns = [s if callable(s) else _SCORERS[s] for s in scorers]
    names = [getattr(s, "scorer_name", None) or (s if isinstance(s, str) else s.__name__) for s in scorers]
    results, latencies = [], []
    for i, row in enumerate(rows):
        t0 = time.perf_counter()
        error = None
        trace_id = None
        try:
            with app.tracer.request("eval", tags=("eval",), inputs=row["inputs"]) as trace_id:
                output = fn(**row["inputs"])
        except Exception as e:  # noqa: BLE001 - a failing question scores zero, the run goes on
            output, error = {"answer": "", "sources": []}, f"{type(e).__name__}: {e}"
        latencies.append((time.perf_counter() - t0) * 1000)
        trace = app.tracer.trace(trace_id) or {"spans": [], "tokens_in": 0, "tokens_out": 0}
        scores = {}
        for n, s in zip(names, fns):
            try:
                v = s(row, output, trace, judge)
            except Exception:  # noqa: BLE001
                v = None
            scores[n] = None if v is None else float(v)
        shown = output.get("answer") if isinstance(output, dict) and "answer" in output else output
        results.append({"input": json.dumps(row["inputs"])[:200],
                        "output": (shown if isinstance(shown, str) else json.dumps(shown, default=str))[:300],
            "error": error, "latency_ms": round(latencies[-1]), "tokens": trace["tokens_in"] + trace["tokens_out"],
            **scores})
        print(f"eval {i + 1}/{len(rows)}: " + ", ".join(f"{k}={v}" for k, v in scores.items()), flush=True)

    log = app.version_task.get_logger()
    summary = {}
    for n in names:
        vals = [r[n] for r in results if r[n] is not None]
        if vals:
            summary[n] = sum(vals) / len(vals)
            log.report_scalar("eval", n, value=summary[n], iteration=0)
    lat = sorted(latencies)
    summary["latency_p95_ms"] = lat[min(len(lat) - 1, int(len(lat) * 0.95))]
    summary["tokens_per_question"] = sum(r["tokens"] for r in results) / max(1, len(results))
    log.report_scalar("eval", "latency_p95_ms", value=summary["latency_p95_ms"], iteration=0)
    log.report_scalar("eval", "tokens_per_question", value=summary["tokens_per_question"], iteration=0)
    try:
        import pandas as pd
        log.report_table("eval", "results", iteration=0, table_plot=pd.DataFrame(results))
    except ImportError:
        pass
    app.use("dataset", name, version=getattr(ds, "version", None), id=ds.id, role="eval set")
    app.version_task.update_parameters({"App/eval_set": f"{name}@{ds.id}", "App/eval_questions": str(len(rows))})
    app.last_eval = summary
    app.tracer.flush(wait=True)
    print("eval summary: " + ", ".join(f"{k}={v:.3f}" for k, v in summary.items()), flush=True)
    return summary


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
