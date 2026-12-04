"""App versions: a first-class object, separate from runs.

A run is any execution of the app's code (a task tagged `app-run`): development, evaluation, experiments. Runs are
cheap and many. A version is what you decide to keep: an immutable snapshot of one run - its code reference, what it
uses (`uses`), its entrypoint and inputs, and the scores it was evaluated with - registered with `app.create_version()`
(or by `app.publish()`).

Stored as a ClearML model (the platform's registry object) in the app's project:

  name        "<app> <number>"                      uri       app://<app>/<number>
  framework   clearml-app                           task      the run it came from (lineage)
  design      the snapshot (written once, never updated)
  metadata    eval/<scorer> -> score, run -> run id
  system tags app-version, app-number:<n>, app-state:<state>, and while deployed app-instance-id / app-application

The state moves (registered -> publishing -> live -> retired, or failed); the snapshot never does. Versions recorded
before this module existed were tasks tagged `app-version`; they still count for numbering and for retiring.
"""
from __future__ import annotations

from typing import Any

VERSION_TAG = "app-version"
RUN_TAG = "app-run"
FRAMEWORK = "clearml-app"
STATES = ("registered", "publishing", "live", "retired", "failed")


def _tag(tags: list[str] | None, key: str) -> str:
    return next((t.split(":", 1)[1] for t in tags or [] if t.startswith(key + ":")), "")


def _number_key(v: str) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in v.split("."))
    except ValueError:
        return (0,)


def all_versions(app) -> list[dict]:
    """Every version of the app, as {kind: model|task, id, number, state, tags}, newest number first."""
    from .app import call
    project = app.run_task.project
    models = call(app.session, "models", "get_all_ex", {
        "project": [project], "system_tags": [VERSION_TAG], "only_fields": ["id", "system_tags"]}).get("models") or []
    tasks = call(app.session, "tasks", "get_all_ex", {
        "project": [project], "system_tags": [VERSION_TAG], "search_hidden": True,
        "only_fields": ["id", "system_tags"]}).get("tasks") or []
    out = []
    for kind, rows in (("model", models), ("task", tasks)):
        for r in rows:
            tags = r.get("system_tags") or []
            if VERSION_TAG in tags:  # a system_tags filter matches any of the tags: check
                out.append({"kind": kind, "id": r["id"], "number": _tag(tags, "app-number"),
                            "state": _tag(tags, "app-state"), "tags": tags})
    return sorted(out, key=lambda v: _number_key(v["number"]), reverse=True)


def next_number(app) -> str:
    numbers = [_number_key(v["number"]) for v in all_versions(app) if v["number"].count(".") == 2]
    major, minor, patch = max(numbers, default=(1, 0, 0))
    return f"{major}.{minor}.{patch + 1}"


def create(app, comment: str = "") -> dict:
    """Register this run as the app's next version (state `registered`). Returns the version record."""
    from .app import call
    run = app.run_task
    number = next_number(app)
    script = run.data.script
    design = {
        **app.config(),
        "number": number,
        "run": run.id,
        "code": {"repository": getattr(script, "repository", None), "branch": getattr(script, "branch", None),
                 "commit": getattr(script, "version_num", None), "entry_point": getattr(script, "entry_point", None)},
        "scores": dict(app.last_eval),
    }
    metadata = {f"eval/{k}": {"key": f"eval/{k}", "type": "float", "value": str(v)} for k, v in app.last_eval.items()}
    metadata["run"] = {"key": "run", "type": "str", "value": run.id}
    model = call(app.session, "models", "create", {
        "name": f"{app.name} {number}", "uri": f"app://{app.name}/{number}", "framework": FRAMEWORK,
        "project": run.project, "task": run.id, "design": design, "metadata": metadata, "ready": True,
        "comment": comment or f"{app.name} {number}, from run {run.id}",
        "system_tags": [VERSION_TAG, f"app-number:{number}", "app-state:registered"], "tags": [f"v{number}"]})["id"]
    run.add_tags([f"v{number}"])
    print(f"clearml_app: {app.name} {number} registered as version {model} (from run {run.id})", flush=True)
    return {"kind": "model", "id": model, "number": number, "state": "registered", "design": design}


def load(session, version_id: str) -> dict:
    """A version's snapshot by its id; versions recorded as tasks (before this module) are read from the task."""
    from .app import call
    found = call(session, "models", "get_all_ex", {"id": [version_id], "only_fields": ["id", "design", "system_tags", "task"]})
    if found.get("models"):
        m = found["models"][0]
        task = m.get("task")
        return {"kind": "model", "id": m["id"], "number": _tag(m.get("system_tags"), "app-number"),
                "design": m.get("design") or {}, "run": (task or {}).get("id") if isinstance(task, dict) else task}
    import json
    t = call(session, "tasks", "get_all_ex", {"id": [version_id], "search_hidden": True,
                                              "only_fields": ["id", "system_tags", "configuration.App"]})["tasks"][0]
    cfg = json.loads(((t.get("configuration") or {}).get("App") or {}).get("value") or "{}")
    return {"kind": "task", "id": t["id"], "number": _tag(t.get("system_tags"), "app-number"), "design": cfg, "run": t["id"]}


def previous(app, number: str) -> dict | None:
    """The version before `number` (the highest lower number) as {number, scores, run}, for comparing quality at
    publish. None when there is none or it recorded no scores."""
    lower = [v for v in all_versions(app) if v["number"] and _number_key(v["number"]) < _number_key(number)]
    if not lower:
        return None
    v = lower[0]
    before = load(app.session, v["id"])
    scores = (before.get("design") or {}).get("scores") or {}
    return {"number": v["number"], "scores": scores,
            "run": (before.get("design") or {}).get("run") or before.get("run")} if scores else None


def set_state(session, version: dict, **values: Any) -> None:
    """Move a version's state (and its deployment tags). Only tags change; the snapshot is never touched."""
    from .app import call
    service = "models" if version["kind"] == "model" else "tasks"
    rows = call(session, service, "get_all_ex", {"id": [version["id"]], "only_fields": ["system_tags"],
                                                 **({"search_hidden": True} if service == "tasks" else {})})
    tags = (rows.get(service) or [{}])[0].get("system_tags") or []
    keys = {f"app-{k.replace('_', '-')}" for k in values}
    tags = [t for t in tags if t.split(":", 1)[0] not in keys]
    tags += [f"app-{k.replace('_', '-')}:{v}" for k, v in values.items() if v]
    body = {"model": version["id"], "system_tags": tags} if service == "models" else \
        {"task": version["id"], "system_tags": tags, "force": True}
    call(session, service, "update", body)
