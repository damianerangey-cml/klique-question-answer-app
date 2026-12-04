"""Develop, evaluate and publish ticket-triage.

    python triage/run.py              # a new version: a few messages, then the eval set
    python triage/run.py --publish    # ...and publish it if the category is right often enough

Scored with two custom scorers (exact field matches): no LLM judge is needed for structured output.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

p = argparse.ArgumentParser()
p.add_argument("--publish", action="store_true", default=os.environ.get("APP_PUBLISH") == "1")
p.add_argument("--queue", default=os.environ.get("QUEUE", "cpu-4c-16gb"))
p.add_argument("--wait", action="store_true", default=os.environ.get("APP_WAIT") == "1",
               help="wait until the chat model answers (when started alongside it)")
args, _ = p.parse_known_args()

if args.wait:
    from clearml_app.wait import wait_for_routes
    wait_for_routes({"qa-chat-model": "/chat/v1/models"})

from clearml_app import prompts, scorer, templates  # noqa: E402

try:
    prompts.load("triage-instructions", alias="production")
except prompts.PromptError:
    with open(os.path.join(HERE, "prompts", "triage-instructions.txt")) as f:
        prompts.register("triage-instructions", f.read().strip(), alias="production", message="first version")

import triage  # noqa: E402

app = triage.app


@scorer(name="category_match")
def category_match(row, output, trace, judge):
    return output.get("category") == row["expected"]["category"]


@scorer(name="urgency_match")
def urgency_match(row, output, trace, judge):
    return output.get("urgency") == row["expected"]["urgency"]


rows = [json.loads(line) for line in open(os.path.join(HERE, "eval_set.jsonl")) if line.strip()]
try:
    app.eval_set("triage-golden")
except Exception:  # noqa: BLE001 - first run: write it
    app.eval_set("triage-golden", rows)

for m in ["My bill is wrong again", "No internet at all since last night"]:
    print(m, "->", triage.triage(m))

app.evaluate(triage.triage, eval_set="triage-golden", scorers=[category_match, urgency_match])

if args.publish:
    print(json.dumps(app.publish(
        triage.triage, files=[os.path.join(HERE, "triage.py")], requirements=["requests"], queue=args.queue,
        run_as=os.environ.get("APP_RUN_AS") or None, min_scores={"category_match": 0.5},
        strategy=os.environ.get("APP_STRATEGY", "rolling"), dashboard=templates.service_health(),
        columns=[templates.column("Category match", "eval", "category_match"),
                 templates.column("Urgency match", "eval", "urgency_match"),
                 templates.column("p95 latency (ms)", "requests", "latency_p95_ms"),
                 templates.column("Requests / min", "requests", "per_minute")]), indent=2))
app.close()
