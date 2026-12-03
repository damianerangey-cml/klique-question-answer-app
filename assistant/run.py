"""Develop, evaluate and publish support-assistant from a laptop.

    python assistant/run.py                 # a new version: try a few questions, then run the eval set
    python assistant/run.py --publish       # ...and publish it if it scores well enough
    python assistant/run.py --eval-set-only # write a new version of the eval set and stop

Credentials come from the usual clearml.conf (or CLEARML_CONFIG_FILE).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # clearml_app
sys.path.insert(0, HERE)                    # assistant

TRY = [
    "How do I reset my password?",
    "My router says offline, what should I do?",
    "Can I get my money back for the router?",
]

p = argparse.ArgumentParser()
p.add_argument("--publish", action="store_true")
p.add_argument("--eval-set-only", action="store_true")
p.add_argument("--queue", default=os.environ.get("QUEUE", "cpu-4c-16gb"))
args = p.parse_args()

import assistant  # noqa: E402  - registers the app and starts this run's version

app = assistant.app
rows = [json.loads(line) for line in open(os.path.join(HERE, "eval_set.jsonl")) if line.strip()]
if args.eval_set_only:
    print("eval set", app.eval_set("support-golden", rows))
    app.close()
    sys.exit(0)
try:
    app.eval_set("support-golden")
except Exception:  # noqa: BLE001 - first run: write it
    app.eval_set("support-golden", rows)

for q in TRY:
    out = assistant.answer(q)
    print(f"Q: {q}\nA: {out['answer']}\n   sources: {out['sources']}\n")

scores = app.evaluate(assistant.answer, eval_set="support-golden",
                      scorers=["correctness", "groundedness", "recall_at_k"], judge=assistant.llm)

if args.publish:
    result = app.publish(assistant.answer, files=[os.path.join(HERE, "assistant.py")], requirements=["requests"],
                         queue=args.queue, page=os.path.join(HERE, "chat.html"),
                         min_scores={"recall_at_k": 0.5})
    print(json.dumps(result, indent=2))
app.close()
