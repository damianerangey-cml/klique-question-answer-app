"""Develop, evaluate and publish support-assistant from a laptop.

    python assistant/run.py                 # a new version: try a few questions, then run the eval set
    python assistant/run.py --publish       # ...and publish it if it scores well enough
    python assistant/run.py --eval-set-only # write a new version of the eval set and stop
    python assistant/run.py --publish --wait  # first wait until the components answer and the docs are loaded

As a task (the question-answer-app lab starts one after the components pipeline), the same switches come from the
environment: APP_PUBLISH=1, APP_WAIT=1, QUEUE=<queue>. Credentials come from the usual clearml.conf (or
CLEARML_CONFIG_FILE), or from the agent when it runs as a task.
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
p.add_argument("--publish", action="store_true", default=os.environ.get("APP_PUBLISH") == "1")
p.add_argument("--wait", action="store_true", default=os.environ.get("APP_WAIT") == "1",
               help="wait (up to an hour) until the components answer and the docs are in the vector store")
p.add_argument("--eval-set-only", action="store_true")
p.add_argument("--queue", default=os.environ.get("QUEUE", "cpu-4c-16gb"))
args, _ = p.parse_known_args()

if args.wait:
    # the shared chat model, and the articles the components pipeline versions as a dataset
    from clearml_app.wait import wait_for_dataset, wait_for_routes
    wait_for_routes({"qa-chat-model": "/chat/v1/models"})
    wait_for_dataset("Question and Answer App", "Product docs")

from clearml_app import prompts, templates  # noqa: E402
from clearml_app.scorers import correctness, groundedness, retrieval_recall  # noqa: E402  - optional library


def ensure_prompt() -> None:
    """A fresh workspace gets the prompt as version 1, `production`. An existing prompt is left alone: its versions
    and aliases are managed in the registry, not by this script."""
    try:
        prompts.load("support-system", alias="production")
    except prompts.PromptError:
        with open(os.path.join(HERE, "prompts", "support-system.txt")) as f:
            p = prompts.register("support-system", f.read().strip(), alias="production", message="first version")
        print(f"registered prompt {p.name} v{p.version} (production)", flush=True)


ensure_prompt()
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
                      scorers=[correctness, groundedness, retrieval_recall], judge=assistant.llm)

if args.publish:
    # the run's own subtasks have done their job (the evaluation): free their capacity before the instance starts its own
    app.stop_subtasks("evaluation done")
    result = app.publish(
        assistant.answer, files=[os.path.join(HERE, "assistant.py"), os.path.join(HERE, "embed_server.py")], requirements=["requests"], queue=args.queue,
        run_as=os.environ.get("APP_RUN_AS") or None, page=os.path.join(HERE, "chat.html"),
        min_scores={"retrieval_recall": 0.5}, strategy=os.environ.get("APP_STRATEGY", "rolling"),
        dashboard=templates.service_health(),
        columns=[templates.column("Correctness", "eval", "correctness"),
                 templates.column("Retrieval recall", "eval", "retrieval_recall"),
                 templates.column("p95 latency (ms)", "requests", "latency_p95_ms"),
                 templates.column("Requests / min", "requests", "per_minute")])
    print(json.dumps(result, indent=2))
app.close()
