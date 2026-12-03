"""support-assistant: answers Northwind customers' questions from the support articles.

The team's logic is plain Python: embed the question, find the closest articles in the vector store, check the
service status when the question is about an outage, and ask the chat model. The ClearML lines around it register
the app, declare the three components it calls by name (the platform finds their addresses), record the prompt, and
trace each step.
"""
import re

import requests

from clearml_app import App, current_span

app = App.create(project="Question and Answer App", name="support-assistant",
                 description="Answers Northwind customers' questions from the support articles")

llm = app.service("llm", "chat-model", kind="llm", route="qa-chat-model", path="/chat")
embedder = app.service("embedder", "embed-model", kind="embed", route="qa-embed-model", path="/embed")
vectors = app.service("vectors", "vector-store", kind="vector", route="qa-vector-store")

SYSTEM_PROMPT = app.prompt("system", """You are Northwind's support assistant. Answer the customer's question using \
only the support articles and the network status below. If a network status is given, tell the customer about it \
first. Then give the steps in order, briefly, and stop. Only when the articles do not answer the question at all, say \
you do not know and suggest chatting with a person in the app.""")

COLLECTION = "product-docs"
# what the status tool knows; a real team would call their network status API here
OUTAGES = {"north": "Planned maintenance in the North region tonight from 1 to 3 a.m.", "east": None}


@app.trace(kind="retriever")
def retrieve(question: str, k: int = 3) -> list[dict]:
    vec = requests.post(f"{embedder.url}/v1/embeddings", headers=embedder.headers, timeout=60,
                        json={"model": "embed", "input": f"search_query: {question}"}).json()["data"][0]["embedding"]
    hits = requests.post(f"{vectors.url}/collections/{COLLECTION}/points/search", headers=vectors.headers, timeout=30,
                         json={"vector": vec, "limit": k, "with_payload": True}).json()["result"]
    current_span().set(hits=len(hits), top_score=round(hits[0]["score"], 3) if hits else None)
    return [{"title": h["payload"]["title"], "text": h["payload"]["text"], "score": round(h["score"], 3)} for h in hits]


@app.tool
def service_status(region: str) -> str:
    """Checks whether the customer's region has planned maintenance or an outage right now."""
    return OUTAGES.get(region.lower()) or f"No known problems in the {region} region."


@app.trace(kind="llm")
def generate(question: str, articles: list[dict], status: str | None) -> str:
    context = "\n\n".join(f"[{i + 1}] {a['text']}" for i, a in enumerate(articles))
    if status:
        context += f"\n\nNetwork status: {status}"
    body = requests.post(f"{llm.url}/v1/chat/completions", headers=llm.headers, timeout=180, json={
        "model": "chat", "temperature": 0.2, "max_tokens": 300,
        "messages": [{"role": "system", "content": f"{SYSTEM_PROMPT}\n\n{context}"},
                     {"role": "user", "content": question}]}).json()
    current_span().usage(body)
    return body["choices"][0]["message"]["content"].strip()


@app.trace(kind="chain")
def answer(question: str, region: str | None = None) -> dict:
    articles = retrieve(question)
    status = None
    if region or re.search(r"\b(offline|outage|down|not working|slow)\b", question, re.I):
        status = service_status(region or "north")
    return {"answer": generate(question, articles, status), "sources": [a["title"] for a in articles]}
