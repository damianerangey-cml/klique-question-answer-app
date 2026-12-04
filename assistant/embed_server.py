"""support-assistant's embedding model: a small OpenAI-style /v1/embeddings server (fastembed, CPU).

It runs as one of the app's subtasks (see assistant.py): the app's main task starts it, it is reachable only from the
app, and it stops with it. The port answers once the model is loaded, which is when the subtask publishes its address.
"""
import os

import uvicorn
from fastapi import FastAPI
from fastembed import TextEmbedding

model = TextEmbedding(os.environ.get("EMBED_MODEL", "nomic-ai/nomic-embed-text-v1.5"))
api = FastAPI(title="embed")


@api.get("/health")
def health():
    return {"ok": True}


@api.post("/v1/embeddings")
def embeddings(body: dict):
    texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
    vectors = list(model.embed(texts))
    return {"object": "list", "model": body.get("model", "embed"),
            "data": [{"object": "embedding", "index": i, "embedding": v.tolist()} for i, v in enumerate(vectors)]}


if __name__ == "__main__":
    uvicorn.run(api, host="0.0.0.0", port=int(os.environ.get("PORT", "8081")))
