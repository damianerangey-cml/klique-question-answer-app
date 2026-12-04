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

ROUTES = {"qa-chat-model": "/chat/v1/models", "qa-embed-model": "/embed/v1/models",
          "qa-vector-store": "/collections/product-docs"}


def wait_for_components(limit_s: int = 3600) -> None:
    """Until each component's route answers and the articles are in the vector store (the pipeline loads them)."""
    import time
    import requests
    from clearml.backend_api import Session
    session = Session()
    call = lambda svc, act, body: session.send_request(svc, act, json=body).json().get("data") or {}  # noqa: E731
    deadline, last = time.time() + limit_s, ""
    while time.time() < deadline:
        routes = {r["name"]: r for r in call("routers", "get_routes", {}).get("routes") or [] if r["name"] in ROUTES}
        urls = {n: ((r.get("urls") or [""])[0]).rstrip("/") for n, r in routes.items()}
        if len(routes) == len(ROUTES) and all(urls.values()):
            token = call("auth", "generate_endpoint_router_token", {
                "label": "support-assistant: wait for components", "expiration_sec": 3600,
                "endpoints": [r["id"] for r in routes.values()]}).get("token")
            headers = {"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"}
            try:
                answers = {n: requests.get(urls[n] + path, headers=headers, timeout=20) for n, path in ROUTES.items()}
                points = answers["qa-vector-store"].json().get("result", {}).get("points_count", 0) \
                    if answers["qa-vector-store"].ok else 0
                if all(r.ok for r in answers.values()) and points:
                    print(f"components answer; {points} articles in the vector store", flush=True)
                    return
                now = ", ".join(f"{n} {r.status_code}" for n, r in answers.items()) + f", {points} articles"
            except requests.RequestException as e:
                now = f"not answering yet ({type(e).__name__})"
        else:
            now = f"routes with an address: {sorted(n for n, u in urls.items() if u)}"
        if now != last:
            print(f"waiting for the components: {now}", flush=True)
            last = now
        time.sleep(30)
    raise SystemExit("the components did not come up within the hour")


if args.wait:
    wait_for_components()

from clearml_app import prompts  # noqa: E402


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
                      scorers=["correctness", "groundedness", "recall_at_k"], judge=assistant.llm)

if args.publish:
    result = app.publish(assistant.answer, files=[os.path.join(HERE, "assistant.py")], requirements=["requests"],
                         queue=args.queue, page=os.path.join(HERE, "chat.html"),
                         min_scores={"recall_at_k": 0.5})
    print(json.dumps(result, indent=2))
app.close()
