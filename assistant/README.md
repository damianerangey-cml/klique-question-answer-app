# support-assistant: the app as a ClearML App

`assistant.py` is the team's logic in plain Python: embed the question, search the vector store, call the status
tool when the question is about an outage, ask the chat model. A few lines around it, from the prototype
`clearml_app` package (a stand-in for `from clearml import App`), make it an app on the platform:

| Line | What it does on the platform |
|---|---|
| `App.create(project=..., name=...)` | Registers the app (a project `<project>/<name>`, system tag `app`) and starts a **run** (a task tagged `app-run`). A run becomes a version only when you create or publish one |
| `app.service("llm", route="qa-chat-model")` | A **shared** service, found by its route (the route outlives any instance behind it). Recorded on the version by route id |
| `app.subtask("vectors", image=..., command=..., port=...)` | A service **only this app uses**: started by the app's main task as a subtask, on the same network, no endpoint, stopped with it. `script=` instead of `command` runs your own Python service (`embed_server.py`) |
| `app.start_subtasks()` | Starts them; `vectors.url` is the subtask's private address once it answers |
| `app.dataset("Product docs")` | The articles, as a recorded dataset reference (pinned when deployed) |
| `app.prompt("support-system")` | The system prompt from the prompt registry, by alias; a published version keeps the prompt version it recorded |
| `@app.trace(kind=...)`, `@app.tool` | Records each call as a span (OpenTelemetry; `clearml`, `export` or `off`) |
| `app.evaluate(fn, eval_set, scorers, judge)` | Runs the eval set (a ClearML Dataset) through the app; scores are recorded on the version |
| `app.publish(..., dashboard=templates.service_health(), columns=[...])` | `AppSpec.create()` (a version + the catalogue app `app-support-assistant`) then `.launch()`. The instance page and the instances table's columns come from the SDK |

## Run it

`pipeline/application.py` starts the shared chat model and versions `docs/` as the dataset `Product docs`. Then, as a
task in the workspace (subtask addresses are private to the cluster, so the run itself runs there):

    python assistant/run.py --wait            # a run: start the subtasks, a few questions, the eval set
    python assistant/run.py --wait --publish  # ...and publish it if recall@3 is at least 0.5

The published app answers `POST <endpoint>/invoke {"question": "..."}`, serves the chat page at `/`, and takes
feedback at `/feedback`. Its instance page shows the overview (version, identity, subtasks, services), the scores and
request metrics; the instances table shows the columns `run.py` gives.

## Eval set

`eval_set.jsonl`: twelve questions in customers' words, each with the expected answer and the article it should
come from. `run.py` writes it as the Dataset `support-golden` on the first run.
