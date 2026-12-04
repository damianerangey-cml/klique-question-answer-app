"""ticket-triage: turns an incoming customer message into structured fields.

Not a chatbot and no retrieval: one model call that extracts a category, an urgency and a one-line summary, then a
plain-Python step that checks the fields and picks the team to route to. The App lines are the same as for any app:
register, declare the model it calls, load its instructions from the prompt registry, trace the steps.
"""
import json
import re

import requests

from clearml_app import App, current_span

app = App.create(project="Operations", name="ticket-triage",
                 description="Turns a customer message into a category, an urgency and a one-line summary")

# the model runs in another project; the app finds it there by name
model = app.service("model", "chat-model", kind="llm", route="qa-chat-model", path="/chat",
                    project="Question and Answer App")

INSTRUCTIONS = app.prompt("triage-instructions")

CATEGORIES = ["billing", "connectivity", "account", "hardware", "moving", "cancellation", "other"]
URGENCY = ["low", "normal", "high"]
TEAMS = {"billing": "Billing", "cancellation": "Retention", "connectivity": "Network support",
         "hardware": "Network support", "account": "Customer care", "moving": "Customer care", "other": "Customer care"}


@app.trace(kind="llm")
def extract(message: str) -> dict:
    body = requests.post(f"{model.url}/v1/chat/completions", headers=model.headers, timeout=180, json={
        "model": "chat", "temperature": 0, "max_tokens": 150,
        "messages": [{"role": "system", "content": INSTRUCTIONS.format(categories=", ".join(CATEGORIES))},
                     {"role": "user", "content": message}]}).json()
    current_span().usage(body)
    text = body["choices"][0]["message"]["content"]
    found = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(found.group(0)) if found else {}
    except ValueError:
        return {}


@app.tool
def route(fields: dict) -> dict:
    """Checks the extracted fields against the allowed values and picks the team that handles the ticket."""
    category = str(fields.get("category", "")).lower().strip()
    category = category if category in CATEGORIES else "other"
    urgency = str(fields.get("urgency", "")).lower().strip()
    urgency = urgency if urgency in URGENCY else "normal"
    current_span().set(valid_fields=int(category != "other") + int(urgency in URGENCY))
    return {"category": category, "urgency": urgency, "summary": str(fields.get("summary", ""))[:160],
            "team": TEAMS[category]}


@app.trace(kind="chain")
def triage(message: str) -> dict:
    return route(extract(message))
