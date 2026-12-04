"""Publish: package the app's files, upload them as a tenant-owned app, launch it, and record the result.

Only platform APIs that exist today: apps.upload_custom_app (the code travels as execution_files, no image build),
apps.launch_instance, apps.get_instance_info. The SDK does not serve: the code that serves requests comes from a
runtime (default `clearml_app_runtime`, see its docstring for the contract), shipped with the app; it never runs in the
developer's process.
"""
from __future__ import annotations

import base64
import importlib
import json
import os
import re
import time
from types import ModuleType
from typing import Callable

from . import templates, versions
from .app import App, PlatformError, call

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUNTIME = "clearml_app_runtime"
RUNTIME_NAMES = ("ENTRY_POINT", "REQUIREMENTS", "PORT", "HEALTH_PATH", "files")
# OpenTelemetry 1.46.0 (2026-12-04) breaks FastAPI 0.165's built-in telemetry: every request answers 500
# ("get_logger() takes 1 positional argument"). Kept below it until FastAPI follows.
OTEL_PINS = ["opentelemetry-api>=1.25,<1.46", "opentelemetry-sdk>=1.25,<1.46"]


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


def _conf(app: App, app_id: str, version: str, queue: str, requirements: list[str], runtime: ModuleType,
          version_id: str, dashboard: list[dict] | None = None) -> str:
    port = int(runtime.PORT)
    # JSON is HOCON: the template's lines go in as they are (ASCII only - the manifest parser rejects anything else)
    lines = json.dumps(dashboard if dashboard is not None else templates.minimal()(app), ensure_ascii=True)
    pip = ", ".join(f'"{r}"' for r in ["clearml>=2.0", *OTEL_PINS, *runtime.REQUIREMENTS, *requirements])
    desc = (app.run_task.comment or f"{app.name} {version}, from run {app.run_task.id}")
    desc = desc.encode("ascii", "replace").decode().replace('"', "'")[:300]
    subtask_entry = "" if not app.subtasks else f'''
    {{
      name: subtask_queue
      title: "Where its subtasks run"
      type: dropdown
      autocomplete: true
      required: true
      default: "{queue}"
      info: "{len(app.subtasks)} internal service(s): {", ".join(sorted(app.subtasks))}. Same queue as the app unless changed."
      choices {{ source: queue, value_field: name, display_field: [display_name, name] }}
      target {{ field: hyperparams, section: Args, name: subtask_queue }}
    }}'''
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
      title: "App version (id)"
      type: string
      required: true
      default: "{version_id}"
      info: "The version of {app.name} this instance serves. Publishing a new version changes it."
      target {{ field: hyperparams, section: Args, name: version }}
    }}{subtask_entry}
  ]
}}

dashboard {{ lines: {lines} }}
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


STRATEGIES = ("rolling", "recreate")


def _wait_until_up(app, instance: str, queue: str = "", limit_s: int = 20 * 60) -> str:
    start = time.time()
    deadline, said = start + limit_s, 0.0
    while time.time() < deadline:
        info = call(app.session, "apps", "get_instance_info", {"instance": instance}).get("info") or {}
        status = info.get("status")
        if status == "queued" and time.time() - said > 60 and time.time() - start > 60:
            said = time.time()
            print(f"clearml_app: instance {instance} still queued on {queue or 'its queue'} after "
                  f"{int(time.time() - start)} s - waiting for capacity (a full pool: publish with strategy='recreate' "
                  "to stop the live instance first)", flush=True)
        if status in ("failed", "stopped", "closed", "completed"):
            raise PlatformError(f"instance {instance} is {status}: {info.get('status_message')}")
        task = call(app.session, "tasks", "get_all_ex", {"id": [instance], "search_hidden": True,
                                                         "only_fields": ["hyperparams.dashboard"]})["tasks"][0]
        dash = (task.get("hyperparams") or {}).get("dashboard") or {}
        url = ((dash.get("endpoint") or {}).get("value") or (dash.get("browser_endpoint") or {}).get("value") or "")
        if status == "in_progress" and url:
            return url
        time.sleep(10)
    raise PlatformError(f"instance {instance} did not come up in 20 minutes")


def _service_user(app, run_as: str) -> str:
    """A service user's id, from its name or id."""
    users = call(app.session, "users", "get_service_users", {}).get("users") or []
    match = next((u for u in users if run_as in (u.get("id"), u.get("name"))), None)
    if not match:
        raise PlatformError(f"run_as: no service user {run_as!r} (create one with auth.create_service_user)")
    return match["id"]


def access_needed(app: App, version: dict, application: str) -> list[tuple[str, str, str, str]]:
    """What a published version needs to read or write, from what it recorded:
    (entity type, entity id, permission, why). Nothing else is granted."""
    needed = [("project", app.run_task.project, "read_write", "its project: traces, instances, scalars"),
              ("app", application, "read", "its catalogue app"),
              ("model", version["id"], "read", "its version")]
    # routes are not granted: route access rules break permissions.get_access_rules on this server version
    # ("module 'database.model' has no attribute 'route'"), taking the tenant's rule listing down with them
    for ref in (version.get("design") or {}).get("uses") or []:
        if ref.get("type") == "prompt" and ref.get("id"):
            needed.append(("model", ref["id"], "read", f"prompt {ref['name']} v{ref.get('version')}"))
    return needed


def check_can_run(app: App, user_id: str, queue: str) -> None:
    """Before anything is created: can the identity use the queue? Who may use compute is the queue's resource policy's
    decision (its access rule names the groups allowed), so the SDK never grants it - it says what is missing."""
    r = app.session.send_request("queues", "get_all", json={"name": f"^{re.escape(queue)}$", "only_fields": ["id"]},
                                 headers={"X-ClearML-Impersonate-As": user_id})
    if r.status_code == 200 and (r.json().get("data") or {}).get("queues"):
        return
    groups = []
    try:
        q = call(app.session, "queues", "get_all", {"name": f"^{re.escape(queue)}$", "only_fields": ["id"]})["queues"][0]["id"]
        rules = call(app.session, "permissions", "get_access_rules", {}).get("rules") or []
        groups = sorted({g.get("name") for r_ in rules if r_.get("entity_type") == "queue" and r_.get("entity_id") == q
                         for g in r_.get("groups") or []})
    except (PlatformError, IndexError, KeyError):
        pass
    raise PlatformError(f"run_as: the service user cannot use queue {queue!r}. Who may use a queue is set by its access "
                        f"rules / resource policy{' (groups: ' + ', '.join(groups) + ')' if groups else ''}: add the "
                        "service user to one of those groups, or publish to a queue it may use. Nothing was created.")


def grant(app: App, user_id: str, needed: list[tuple[str, str, str, str]]) -> list[str]:
    """One access rule per entity for the identity (updated in place when publishing again)."""
    import hashlib
    ids = []
    for entity_type, entity_id, permission, why in needed:
        rule = hashlib.md5(f"{user_id}:{entity_type}:{entity_id}".encode()).hexdigest()
        call(app.session, "permissions", "add_or_update_access_rule", {
            "id": rule, "name": f"{app.name}: {why}"[:100], "description": f"granted by clearml_app publish to {user_id}",
            "entity_type": entity_type, "entity_id": entity_id, "access_permission": permission,
            "users": [user_id], "groups": []})
        ids.append(rule)
    return ids


class AppSpec:
    """What an app is, apart from any one instance of it: its code, its entrypoint, what serves it, its instance page
    and its instance-table columns. `create()` registers it (the version, and the catalogue app it is uploaded as);
    `launch()` starts an instance of it. `App.publish()` does both.

        spec = AppSpec(app, assistant.answer, files=[...], requirements=["requests"],
                       dashboard=templates.service_health(), columns=[templates.column("p95 ms", "requests", "latency_p95_ms")])
        spec.create()
        spec.launch(queue="cpu")
    """

    def __init__(self, app: App, entrypoint: Callable, files: list[str], requirements: list[str] | None = None,
                 page: str | None = None, runtime: str | ModuleType | None = None, dashboard=None,
                 columns: list[dict] | None = None):
        if app.deployed:
            raise PlatformError("an app is created from a development run, not from a published app")
        self.app, self.entrypoint, self.files = app, entrypoint, list(files)
        self.requirements, self.page = list(requirements or []), page
        self.runtime = load_runtime(runtime)
        self.dashboard = dashboard or templates.service_health()
        if columns is not None:
            app.columns = list(columns)
        self.version: dict | None = None
        self.application: str | None = None

    def create(self, queue: str = "", comment: str = "") -> dict:
        """Register this run as the app's next version and upload it as the catalogue app `app-<name>`. Nothing runs."""
        app, fn = self.app, self.entrypoint
        module = fn.__module__  # the decorated function keeps its own module name (functools.wraps)
        if module == "__main__":
            raise PlatformError("create the app with the entrypoint imported from its module")
        app.set_entrypoint(fn)
        self.version = app.version or app.create_version(comment=comment)
        number, app_id = self.version["number"], f"app-{app.name}"
        up = call(app.session, "apps", "upload_custom_app", {
            "config": base64.b64encode(_conf(app, app_id, number, queue, self.requirements, self.runtime,
                                             self.version["id"], self.dashboard(app)).encode()).decode(),
            "execution_files": _files(self.files, self.page, module, fn.__name__, self.runtime),
            "update_existing": True, "make_latest": True})
        self.application = (up.get("app_ids") or [app_id])[0]
        versions.set_state(app.session, self.version, application=self.application)
        print(f"clearml_app: {app.name} {number} created as app {self.application}", flush=True)
        return {"version": number, "version_id": self.version["id"], "application": self.application}

    def launch(self, queue: str, run_as: str | None = None, strategy: str = "rolling",
               run_as_id: str | None = None) -> dict:
        """Start an instance of the created version. `rolling`: the live instance stops once the new one answers;
        `recreate`: it stops first. `run_as`: a service user the instance runs as."""
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}")
        if not self.version or not self.application:
            raise PlatformError("launch: create() the app first")
        app, version, application = self.app, self.version, self.application
        number = version["number"]
        if run_as and not run_as_id:
            run_as_id = _service_user(app, run_as)
            check_can_run(app, run_as_id, queue)
        versions.set_state(app.session, version, state="publishing")
        older = [v for v in versions.all_versions(app) if v["state"] == "live" and v["id"] != version["id"]]
        if run_as_id:
            rules = grant(app, run_as_id, access_needed(app, version, application))
            print(f"clearml_app: {len(rules)} access rules for {run_as}: what {app.name} {number} uses, nothing else", flush=True)

        def retire(vs: list[dict]) -> None:
            for v in vs:
                old_instance = next((x.split(":", 1)[1] for x in v["tags"] if x.startswith("app-instance-id:")), "")
                if old_instance:
                    call(app.session, "tasks", "stop", {"task": old_instance, "force": True,
                                                        "status_reason": f"replaced by {app.name} {number}"})
                versions.set_state(app.session, v, state="retired")

        if strategy == "recreate":  # a full pool: free the live instance's capacity first (the app is down meanwhile)
            retire(older)
            older = []
        params = {"queue": queue, "version": version["id"], "task_name": f"{app.name} {number}"}
        if app.subtasks:
            params["subtask_queue"] = queue
        launch = {"app": application, "launch_params": params}
        # the instance belongs to whoever launches it: a service user when run_as is given
        headers = {"X-ClearML-Impersonate-As": run_as_id} if run_as_id else None
        r = app.session.send_request("apps", "launch_instance", json=launch, headers=headers)
        if r.status_code != 200:
            versions.set_state(app.session, version, state="failed")
            raise PlatformError(f"apps.launch_instance: {r.json().get('meta', {}).get('result_msg') or r.status_code}")
        instance = r.json()["data"]["instance"]
        print(f"clearml_app: launched instance {instance}; waiting for it to answer", flush=True)
        try:
            url = _wait_until_up(app, instance, queue)
        except PlatformError:
            versions.set_state(app.session, version, state="failed", instance_id=instance)
            raise
        retire(older)  # rolling: the new instance answers before the live one stops
        versions.set_state(app.session, version, state="live", instance_id=instance, application=application,
                           run_as=run_as_id or "")
        print(f"clearml_app: {app.name} {number} is live at {url}", flush=True)
        return {"version": number, "version_id": version["id"], "application": application, "instance": instance,
                "url": url, "run_as": run_as_id}


def publish(app: App, entrypoint: Callable, files: list[str], requirements: list[str], queue: str,
            page: str | None, min_scores: dict[str, float] | None, runtime: str | ModuleType | None = None,
            run_as: str | None = None, strategy: str = "rolling", dashboard=None,
            columns: list[dict] | None = None) -> dict:
    """create() then launch(), after the checks that must pass before anything is created."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {', '.join(STRATEGIES)}")
    if app.deployed:
        raise PlatformError("publish runs from a development run, not from a published app")
    spec = AppSpec(app, entrypoint, files, requirements, page, runtime, dashboard, columns)
    if entrypoint.__module__ == "__main__":
        raise PlatformError("call publish with the entrypoint imported from its module")
    if min_scores:
        # this run's scores (reported scalars reach the server asynchronously, so do not read them back)
        scores = dict(app.last_eval)
        low = {k: scores.get(k) for k, bar in min_scores.items() if scores.get(k) is None or scores[k] < bar}
        if low:
            raise PlatformError(f"not published: eval scores below the bar: {low}")
    run_as_id = _service_user(app, run_as) if run_as else None
    if run_as_id:
        check_can_run(app, run_as_id, queue)  # before a version exists: a refused launch leaves nothing behind
    created = spec.create(queue)
    print(f"clearml_app: publishing {app.name} {created['version']} as app {created['application']}", flush=True)
    return spec.launch(queue, run_as=run_as, strategy=strategy, run_as_id=run_as_id)
