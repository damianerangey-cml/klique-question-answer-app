"""Publish: package the app's files, upload them as a tenant-owned app, launch it, and record the result.

Only platform APIs that exist today: apps.upload_custom_app (the code travels as execution_files, no image build),
apps.launch_instance, apps.get_instance_info. The SDK does not serve: the code that serves requests comes from a
runtime (default `clearml_app_runtime`, see its docstring for the contract), shipped with the app; it never runs in the
developer's process.
"""
from __future__ import annotations

import base64
import importlib
import os
import time
from types import ModuleType
from typing import Callable

from .app import App, PlatformError, call

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUNTIME = "clearml_app_runtime"
RUNTIME_NAMES = ("ENTRY_POINT", "REQUIREMENTS", "PORT", "HEALTH_PATH", "files")


def load_runtime(runtime: str | ModuleType | None) -> ModuleType:
    """The runtime module (by name or as a module), checked against the runtime contract."""
    if isinstance(runtime, ModuleType):
        module = runtime
    else:
        try:
            module = importlib.import_module(runtime or DEFAULT_RUNTIME)
        except ImportError as e:
            raise PlatformError(f"runtime {runtime or DEFAULT_RUNTIME!r} is not installed: {e}") from e
    missing = [n for n in RUNTIME_NAMES if not hasattr(module, n)]
    if missing:
        raise PlatformError(f"runtime {module.__name__} does not provide {', '.join(missing)}")
    return module


def _conf(app: App, app_id: str, version: str, queue: str, requirements: list[str], runtime: ModuleType) -> str:
    port = int(runtime.PORT)
    pip = ", ".join(f'"{r}"' for r in ["clearml>=2.0", "opentelemetry-sdk>=1.25", *runtime.REQUIREMENTS, *requirements])
    desc = (app.version_task.comment or f"{app.name}, published from version {app.version_task.id}")
    desc = desc.encode("ascii", "replace").decode().replace('"', "'")[:300]
    # ASCII only: the manifest parser rejects anything else
    return f'''id: "{app_id}"
name: "{app.name}"
version: "{version}"
provider: "replaced-by-uploader"
description: "{desc}"
default_project: "{app.project}/{app.name}"
default_queue: "{queue}"

task {{
  container {{ image: "python:3.11-slim" }}
  script {{
    entry_point: "{runtime.ENTRY_POINT}"
    requirements {{ pip: [{pip}] }}
  }}
}}

controller {{
  max_idle_time_hour: 0
  endpoint {{ port: {port}, type: http, liveliness_url: "http://localhost:{port}{runtime.HEALTH_PATH}" }}
}}

wizard {{
  entries: [
    {{
      name: queue
      title: "Where it runs"
      type: dropdown
      autocomplete: true
      required: true
      choices {{ source: queue, value_field: name, display_field: [display_name, name] }}
    }}
    {{
      name: version
      title: "App version (task id)"
      type: string
      required: true
      default: "{app.version_task.id}"
      info: "The version of {app.name} this instance serves. Publishing a new version changes it."
      target {{ field: hyperparams, section: Args, name: version }}
    }}
  ]
}}

dashboard {{
  lines: [
    {{ contents: [ {{ type: html, title: "Open", text: """<a href="${{hyperparams.dashboard.browser_endpoint.value}}">${{hyperparams.dashboard.browser_endpoint.value}}</a>""" }} ] }}
    {{ contents: [ {{ type: log, title: "Log" }} ] }}
  ]
}}
'''


def _files(paths: list[str], page: str | None, entry_module: str, entry_name: str, runtime: ModuleType) -> list[dict]:
    out = []
    for p in paths:
        with open(p, "rb") as f:
            out.append({"file_name": os.path.basename(p), "contents": base64.b64encode(f.read()).decode()})
    for n in sorted(os.listdir(PACKAGE_DIR)):
        if n.endswith(".py"):
            with open(os.path.join(PACKAGE_DIR, n), "rb") as f:
                out.append({"file_name": f"clearml_app/{n}", "contents": base64.b64encode(f.read()).decode()})
    for name, data in runtime.files():
        out.append({"file_name": name, "contents": base64.b64encode(data).decode()})
    settings = f"ENTRY_MODULE={entry_module}\nENTRY_NAME={entry_name}\nPAGE={os.path.basename(page) if page else ''}\n"
    out.append({"file_name": "clearml_app.env", "contents": base64.b64encode(settings.encode()).decode()})
    if page:
        with open(page, "rb") as f:
            out.append({"file_name": os.path.basename(page), "contents": base64.b64encode(f.read()).decode()})
    return out


STATE_KEYS = ("app-state", "app-number", "app-instance-id", "app-application")


def set_state(app: App, task_id: str, **values: str) -> None:
    """A version's state lives in system tags (`app-state:live`, `app-number:1.0.1`, `app-instance-id:<id>`,
    `app-application:<id>`): the server refuses parameter edits on a completed task, and a version's state changes
    after its run has ended (it is retired when a newer one goes live)."""
    tags = call(app.session, "tasks", "get_all_ex", {"id": [task_id], "search_hidden": True,
                                                     "only_fields": ["system_tags"]})["tasks"][0].get("system_tags") or []
    keys = {f"app-{k.replace('_', '-')}" for k in values}
    keep = [t for t in tags if t.split(":", 1)[0] not in keys]
    new = [f"app-{k.replace('_', '-')}:{v}" for k, v in values.items() if v]
    call(app.session, "tasks", "update", {"task": task_id, "system_tags": keep + new, "force": True})


def _next_version(app: App) -> str:
    found = call(app.session, "tasks", "get_all_ex", {
        "project": [app.version_task.project], "system_tags": ["app-version"], "search_hidden": True,
        "only_fields": ["id", "system_tags"]}).get("tasks") or []
    numbers = []
    for t in found:
        for tag in t.get("system_tags") or []:
            v = tag.split(":", 1)[1] if tag.startswith("app-number:") else ""
            if v.count(".") == 2 and v.split(".")[2].isdigit():
                numbers.append(int(v.split(".")[2]))
    return f"1.0.{max(numbers, default=0) + 1}"


def publish(app: App, entrypoint: Callable, files: list[str], requirements: list[str], queue: str,
            page: str | None, min_scores: dict[str, float] | None, runtime: str | ModuleType | None = None) -> dict:
    if app.deployed:
        raise PlatformError("publish runs from a development run, not from a published app")
    rt = load_runtime(runtime)
    if min_scores:
        # this run's scores (reported scalars reach the server asynchronously, so do not read them back)
        scores = dict(app.last_eval) or {k: v.get("last") for k, v in
                                         (app.version_task.get_last_scalar_metrics().get("eval") or {}).items()}
        low = {k: scores.get(k) for k, bar in min_scores.items() if scores.get(k) is None or scores[k] < bar}
        if low:
            raise PlatformError(f"not published: eval scores below the bar: {low}")

    app_id = f"app-{app.name}"
    version = _next_version(app)
    module = entrypoint.__module__  # the decorated function keeps its own module name (functools.wraps)
    if module == "__main__":
        raise PlatformError("call publish with the entrypoint imported from its module")
    app.tracer.flush(wait=True)
    set_state(app, app.version_task.id, state="publishing", number=version)
    print(f"clearml_app: publishing {app.name} {version} as app {app_id}", flush=True)

    up = call(app.session, "apps", "upload_custom_app", {
        "config": base64.b64encode(_conf(app, app_id, version, queue, requirements, rt).encode()).decode(),
        "execution_files": _files(files, page, module, entrypoint.__name__, rt),
        "update_existing": True, "make_latest": True})
    application = (up.get("app_ids") or [app_id])[0]

    # the versions live now: their instances are replaced once the new one answers
    # (a system_tags filter matches ANY of the tags, so the live ones are picked out here)
    older = [t for t in call(app.session, "tasks", "get_all_ex", {
        "project": [app.version_task.project], "system_tags": ["app-state:live"],
        "search_hidden": True, "only_fields": ["id", "system_tags"]}).get("tasks") or []
        if t["id"] != app.version_task.id and "app-state:live" in (t.get("system_tags") or [])]
    instance = call(app.session, "apps", "launch_instance", {
        "app": application, "launch_params": {"queue": queue, "version": app.version_task.id,
                                              "task_name": f"{app.name} {version}"}})["instance"]
    print(f"clearml_app: launched instance {instance}; waiting for it to answer", flush=True)

    url, deadline = "", time.time() + 20 * 60
    while time.time() < deadline:
        info = call(app.session, "apps", "get_instance_info", {"instance": instance}).get("info") or {}
        status = info.get("status")
        if status in ("failed", "stopped", "closed", "completed"):
            set_state(app, app.version_task.id, state="failed", instance_id=instance)
            raise PlatformError(f"instance {instance} is {status}: {info.get('status_message')}")
        task = call(app.session, "tasks", "get_all_ex", {"id": [instance], "search_hidden": True,
                                                         "only_fields": ["hyperparams.dashboard"]})["tasks"][0]
        dash = (task.get("hyperparams") or {}).get("dashboard") or {}
        url = ((dash.get("endpoint") or {}).get("value") or (dash.get("browser_endpoint") or {}).get("value") or "")
        if status == "in_progress" and url:
            break
        time.sleep(10)
    else:
        raise PlatformError(f"instance {instance} did not come up in 20 minutes")

    for t in older:
        old_instance = next((x.split(":", 1)[1] for x in t.get("system_tags") or [] if x.startswith("app-instance-id:")), "")
        if old_instance:
            call(app.session, "tasks", "stop", {"task": old_instance, "force": True,
                                                "status_reason": f"replaced by {app.name} {version}"})
        set_state(app, t["id"], state="retired")
    set_state(app, app.version_task.id, state="live", number=version, instance_id=instance, application=application)
    app.version_task.add_tags([f"v{version}"])
    print(f"clearml_app: {app.name} {version} is live at {url}", flush=True)
    return {"version": version, "application": application, "instance": instance, "url": url}
