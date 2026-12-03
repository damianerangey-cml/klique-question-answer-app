# support-assistant: the app as a ClearML App

`assistant.py` is the team's logic in plain Python: embed the question, search the vector store, call the status
tool when the question is about an outage, ask the chat model. A few lines around it, from the prototype
`clearml_app` package (a stand-in for `from clearml import App`), make it an app on the platform:

| Line | What it does on the platform |
|---|---|
| `App.create(project=..., name=...)` | Registers the app (a project `<project>/<name>`, system tag `app`) and starts a **version**: this run's task, system tag `app-version` |
| `app.service(key, name, kind, route, path)` | Finds the running instance named `name` in the project and the address of its route. Records both on the version. |
| `app.prompt(key, text)` | Records the prompt on the version, so a prompt change shows as a diff between versions |
| `@app.trace(kind=...)`, `@app.tool` | Records each call as a span. Traces go to the run's task as the artifact `traces` |
| `app.evaluate(fn, eval_set, scorers, judge)` | Runs the eval set (a ClearML Dataset) through the app; scores are scalars on the version (title `eval`) |
| `app.publish(entrypoint, files, ...)` | Uploads the code as a tenant-owned app (`apps.upload_custom_app`), launches it, replaces the previous instance, marks the version live |

Components authenticate with one router token for exactly the routes the app calls, which the app asks for
itself (`auth.generate_endpoint_router_token`); no token is handed to it.

## Run it

The components come from `pipeline/application.py` (chat-model, embed-model, vector-store, and the docs loaded
into the vector store). Then, from a clone with a `clearml.conf` for the workspace:

    pip install clearml requests
    python assistant/run.py              # new version: a few questions, then the eval set
    python assistant/run.py --publish    # ...and publish it if recall@3 is at least 0.5

The published app answers `POST <endpoint>/invoke {"question": "..."}`, serves the chat page at `/`, and takes
feedback at `/feedback`. It appears in the next-gen UI under **AI Apps**.

## Eval set

`eval_set.jsonl`: twelve questions in customers' words, each with the expected answer and the article it should
come from. `run.py` writes it as the Dataset `support-golden` on the first run.
