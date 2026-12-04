"""support-assistant: answers Northwind customers' questions from the support articles.

The team's logic is plain Python: embed the question, find the closest articles in the vector store, check the
service status when the question is about an outage, and ask the chat model.

The ClearML lines around it say what the app is made of:
  * the chat model is shared - a model deployment other apps use too - so it is found by its route
  * the vector store and the embedding model are the app's own: subtasks its main task starts, on the same network,
    with no endpoint of their own, stopped when the app stops
  * the articles come from a versioned dataset, and the system prompt from the prompt registry
"""
import glob
import os
import re
import time

import requests

from clearml_app import App, current_span

app = App.create(project="Question and Answer App", name="support-assistant",
                 description="Answers Northwind customers' questions from the support articles")

# shared: found by its route, used by other apps too
llm = app.service("llm", "chat-model", kind="llm", route="qa-chat-model", path="/chat")

# private to this app
vectors = app.subtask("vectors", image="qdrant/qdrant:v1.12.4", command="/qdrant/qdrant", working_dir="/qdrant",
                      port=6333)
# the stock llama.cpp server image; the model file is fetched with huggingface_hub first. PIP_IGNORE_INSTALLED lets the
# agent install itself next to the image's Debian-packaged Python modules
FETCH = ("from huggingface_hub import hf_hub_download as get; import os; "
         "os.symlink(get('nomic-ai/nomic-embed-text-v1.5-GGUF', 'nomic-embed-text-v1.5.Q4_K_M.gguf'), '/tmp/embed.gguf')")
embedder = app.subtask("embedder", image="ghcr.io/ggml-org/llama.cpp:server", port=8081,
                       requirements=["huggingface_hub"],
                       container_args="-e PIP_IGNORE_INSTALLED=1 -e PIP_BREAK_SYSTEM_PACKAGES=1",
                       command=f'sh -c "rm -f /tmp/embed.gguf; $SUBTASK_PYTHON -c \\"{FETCH}\\" && exec /app/llama-server '
                               '--embedding --host 0.0.0.0 --port 8081 --alias embed -c 2048 -m /tmp/embed.gguf"')
app.start_subtasks(queue=os.environ.get("QUEUE"))

# the system prompt comes from the prompt registry: whichever version `production` points at
SYSTEM_PROMPT = app.prompt("support-system")

COLLECTION = "product-docs"
# what the status tool knows; a real team would call their network status API here
OUTAGES = {"north": "Planned maintenance in the North region tonight from 1 to 3 a.m.", "east": None}


def embed(text: str) -> list[float]:
    return requests.post(f"{embedder.url}/v1/embeddings", headers=embedder.headers, timeout=60,
                         json={"model": "embed", "input": text}).json()["data"][0]["embedding"]


def load_docs() -> int:
    """Put the support articles (the newest version of the `Product docs` dataset) in this app's own vector store."""
    folder = app.dataset("Product docs")
    for _ in range(120):   # the embedding model answers its port before the model is loaded
        if requests.get(f"{embedder.url}/health", timeout=10).ok:
            break
        time.sleep(10)
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.md"), recursive=True)):
        text = open(path).read()
        docs.append({"title": text.splitlines()[0].lstrip("# ").strip(), "text": text})
    vecs = [embed(f"search_document: {d['text']}") for d in docs]
    requests.delete(f"{vectors.url}/collections/{COLLECTION}", timeout=30)
    requests.put(f"{vectors.url}/collections/{COLLECTION}", timeout=30,
                 json={"vectors": {"size": len(vecs[0]), "distance": "Cosine"}}).raise_for_status()
    requests.put(f"{vectors.url}/collections/{COLLECTION}/points?wait=true", timeout=60, json={
        "points": [{"id": i, "vector": v, "payload": d} for i, (v, d) in enumerate(zip(vecs, docs))]}).raise_for_status()
    print(f"support-assistant: {len(docs)} articles loaded", flush=True)
    return len(docs)


load_docs()


@app.trace(kind="retriever")
def retrieve(question: str, k: int = 3) -> list[dict]:
    vec = embed(f"search_query: {question}")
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
