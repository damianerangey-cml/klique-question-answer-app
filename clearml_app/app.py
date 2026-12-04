"""The App object: register, declare what it uses, trace, evaluate, version, publish.

Two modes, one code path:
  * development - `python my_app.py` on a laptop or as a task. `App.create` starts a run (a task tagged `app-run`).
                  A run becomes a version only when you say so: `app.create_version()` or `app.publish()`.
  * deployed    - the runtime sets CLEARML_APP_VERSION (a version id). `App.create` loads that version's snapshot
                  instead of starting a run, and records traces on the running instance's own task.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any, Callable

from clearml import Task
from clearml.backend_api import Session

from . import versions
from .trace import Tracer, mark_use, ref_key, tagged

APP_TAG = "app"
RUN_TAG = versions.RUN_TAG
INSTANCE_TAG = "app-instance"
TOKEN_SECONDS = 2 * 24 * 3600


class PlatformError(RuntimeError):
    pass


def call(session: Session, service: str, action: str, body: dict) -> dict:
    r = session.send_request(service, action, json=body)
    data = r.json()
    if r.status_code != 200:
        raise PlatformError(f"{service}.{action}: {data.get('meta', {}).get('result_msg') or r.status_code}")
    return data.get("data") or {}


def _signature(fn: Callable) -> list[dict]:
    """The entrypoint's parameters (name, type, default, required), so a UI can build a form for /invoke."""
    import inspect
    out = []
    for p in inspect.signature(inspect.unwrap(fn)).parameters.values():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        ann = p.annotation
        typ = getattr(ann, "__name__", None) if ann is not inspect.Parameter.empty else None
        out.append({"name": p.name, "type": typ or (str(ann) if ann is not inspect.Parameter.empty else None),
                    "required": p.default is inspect.Parameter.empty,
                    "default": None if p.default is inspect.Parameter.empty else p.default})
    return out


class Component:
    """A declared component: where it is, how to authenticate, and the instance behind it.

    The developer passes `url`, `token` and `headers` to whichever client they already use. The SDK ships no client.
    """

    def __init__(self, app: "App", key: str, kind: str, name: str, route: str | None, path: str):
        self.app, self.key, self.kind, self.name, self.route, self.path = app, key, kind, name, route, path
        self.route_id: str | None = None  # the stable identity of a service: its route outlives any instance
        self.instance_id: str | None = None
        self.instance_status: str | None = None
        self.app_id: str | None = None
        self.base: str = ""

    @property
    def ref(self) -> str:
        return ref_key("external" if self.kind == "external" else "service", self.name)

    @property
    def url(self) -> str:
        mark_use(self.ref)  # inside a traced function, the span records the component it called
        return self.base + self.path

    @property
    def token(self) -> str:
        return self.app._router_token()

    @property
    def headers(self) -> dict[str, str]:
        mark_use(self.ref)
        # ask for plain responses: one hop through the router labels a body gzip without compressing it
        return {"Authorization": f"Bearer {self.token}", "Accept-Encoding": "identity"}

    def record(self) -> dict:
        return {"kind": self.kind, "name": self.name, "project": getattr(self, "project", None),
                "route": self.route, "path": self.path,
                "instance_id": self.instance_id, "app_id": self.app_id, "url": self.url}

    def __repr__(self) -> str:
        return f"<{self.kind} {self.name} {self.url or '(no address)'}>"


class App:
    """An AI app on ClearML. Create one per script with `App.create(project=..., name=...)`."""

    def __init__(self, project: str, name: str, task: Task, deployed: bool, tracing: str | None = None,
                 version: dict | None = None):
        self.project, self.name = project, name
        self.task = task            # where traces go: this run, or the running instance
        self.run_task = task        # the run (deployed: the instance)
        self.version = version      # the version this code is: None for a run until create_version()
        self.deployed = deployed
        self.session: Session = task.session
        self.components: dict[str, Component] = {}
        self.prompts: dict[str, dict] = {}  # name -> the registry version this run loaded
        self.uses: dict[str, dict] = {}     # "<type>:<name>" -> the reference, as the version records it
        self._version_cfg: dict = (version or {}).get("design") or {}  # the version's snapshot
        self.tools: dict[str, dict] = {}
        self.steps: dict[str, str] = {}     # traced function -> its kind: what a request's spans can be
        self.previous_version: dict | None = None  # deployed: the version before this one, {number, scores}
        self.subtasks: dict[str, "Subtask"] = {}
        self.columns: list[dict] = list(self._version_cfg.get("columns") or [])  # the instance table's columns
        self.entrypoint: str | None = None
        self.last_eval: dict[str, float] = {}  # the scores of this run's last evaluate()
        self.tracer = Tracer(task, name, tracing)
        self._token: tuple[str, float] | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ register
    @classmethod
    def create(cls, project: str, name: str, description: str = "", tracing: str | None = None) -> "App":
        """Register the app (once) and start a run - or, inside a published app, load the version it serves.

        `tracing` - where spans go: `clearml` (default: kept on the version), `export` (OpenTelemetry only, nothing
        written to ClearML) or `off`. Default: CLEARML_APP_TRACING, else `clearml`. See clearml_app.trace."""
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,40}", name):
            raise ValueError("an app name is lowercase letters, digits and dashes, e.g. support-assistant")
        version_id = os.environ.get("CLEARML_APP_VERSION") or os.environ.get("ARGS_VERSION")
        if version_id:
            return cls._load(project, name, version_id, tracing)
        app_project = f"{project}/{name}"  # a normal, visible project: cost, GPU hours and tokens add up here
        task = Task.current_task() or Task.init(
            project_name=app_project, task_name=f"{name} run", task_type=Task.TaskTypes.custom,
            auto_connect_frameworks=False, auto_resource_monitoring=False, auto_connect_arg_parser=False,
            reuse_last_task_id=False)
        session = task.session
        cls._tag_project(session, task.project, description)
        task.set_system_tags(sorted(set(task.get_system_tags() or []) | {RUN_TAG}))
        task.update_parameters({"App/name": name, "App/project": project})
        app = cls(project, name, task, deployed=False, tracing=tracing)
        print(f"clearml_app: {name} - run {task.id} (a version only when you create or publish one)", flush=True)
        return app

    @classmethod
    def _load(cls, project: str, name: str, version_id: str, tracing: str | None = None) -> "App":
        instance = Task.current_task() or Task.init()
        version = versions.load(instance.session, version_id)
        instance.set_system_tags(sorted(set(instance.get_system_tags() or []) | {INSTANCE_TAG}))
        app = cls(project, name, instance, deployed=True, tracing=tracing, version=version)
        who = app.identity
        instance.update_parameters({"App/name": name, "App/project": project, "App/version": version_id,
                                    "App/version_number": version["number"], "App/identity": who.get("name", ""),
                                    "App/columns": json.dumps(app.columns)})
        # the scores this version was published with, as scalars on the instance: the instance table's columns and
        # the instance page read them like any other metric
        scores = (version.get("design") or {}).get("scores") or {}
        if scores:
            log = instance.get_logger()
            for k, v in scores.items():
                log.report_scalar(title="eval", series=k, value=float(v), iteration=0)
        print(f"clearml_app: {name} - serving version {version['number']} ({version_id}) as {who.get('name')}", flush=True)
        try:
            app.previous_version = versions.previous(app, version["number"])
        except Exception as e:  # noqa: BLE001 - the comparison is a convenience; serving goes on
            print(f"clearml_app: could not read the previous version: {e}", flush=True)
        app.overview()
        return app

    @staticmethod
    def _tag_project(session: Session, project_id: str, description: str) -> None:
        proj = call(session, "projects", "get_all_ex", {"id": [project_id], "search_hidden": True,
                                                         "only_fields": ["system_tags", "description"]})["projects"][0]
        tags = set(proj.get("system_tags") or [])
        if APP_TAG not in tags or "hidden" in tags or (description and description != proj.get("description")):
            call(session, "projects", "update", {"project": project_id, "system_tags": sorted((tags | {APP_TAG}) - {"hidden"}),
                                                 **({"description": description} if description else {})})

    @property
    def version_number(self) -> str:
        return (self.version or {}).get("number", "")

    @property
    def identity(self) -> dict:
        """Who this process acts as on the platform (the user or service user behind its credentials)."""
        if getattr(self, "_identity", None) is None:
            try:
                user = call(self.session, "users", "get_current_user", {}).get("user") or {}
                self._identity = {"id": user.get("id"), "name": user.get("name"), "role": user.get("role")}
            except PlatformError:
                return {}
        return self._identity

    # ------------------------------------------------------------------ components
    def service(self, key: str, name: str | None = None, kind: str = "service", route: str | None = None,
                path: str = "", project: str | None = None, route_id: str | None = None) -> Component:
        """A service the app calls: a model deployment, a vector store, any running app instance.

        Identified by its route (`route` name or `route_id`): the route is what stays the same when the instance
        behind it is relaunched or replaced, so the version records the route's id and the platform says which
        instance serves it now. `name` is a label (default: the route's name). Without a route, the instance is
        found by its task name in `project` - a fallback, not a stable identity."""
        c = Component(self, key, kind, name or route or "", route, path)
        c.project = project or self.project
        if route or route_id:
            body = {"id": [route_id]} if route_id else {"name": f"^{re.escape(route)}$"}
            found = call(self.session, "routers", "get_routes", body).get("routes") or []
            if not found:
                raise PlatformError(f"service {key!r}: no route {route_id or route!r}")
            r = found[0]
            c.route, c.route_id, c.name = r["name"], r["id"], name or r["name"]
            serving = r.get("tasks") or []
            if serving:
                c.instance_id, c.app_id = serving[0].get("id"), serving[0].get("app_id")
            c.base = ((r.get("urls") or [""])[0]).rstrip("/")
            if not c.base:
                raise PlatformError(f"service {key!r}: route {c.route!r} has no instance serving it yet")
        else:
            found = call(self.session, "tasks", "get_all_ex", {
                "project": [self._project_id(c.project)], "name": f"^{re.escape(c.name)}$", "search_hidden": True,
                "status": ["in_progress", "queued", "created"], "order_by": ["-last_update"],
                "only_fields": ["id", "status", "application.app_id"]}).get("tasks") or []
            if not found:
                raise PlatformError(f"service {key!r}: no running instance named {c.name!r} in project {c.project!r}")
            c.instance_id, c.app_id = found[0]["id"], (found[0].get("application") or {}).get("app_id")
            info = call(self.session, "apps", "get_instance_info", {"instance": c.instance_id}).get("info") or {}
            c.base = (next(iter(info.get("routes") or []), {}).get("url") or "").rstrip("/")
            if not c.base:
                raise PlatformError(f"service {key!r}: {c.name} has no address yet")
        self.components[key] = c
        self.use("service", c.name, id=c.route_id or c.instance_id, kind=kind, route=c.route, route_id=c.route_id,
                 instance_id=c.instance_id, app_id=c.app_id, project=None if c.route_id else c.project)
        return c

    # ------------------------------------------------------------------ subtasks
    def subtask(self, name: str, port: int, image: str = "python:3.11-slim", command: str = "",
                script: str | None = None, env: dict[str, str] | None = None, working_dir: str | None = None,
                queue: str | None = None, requirements: list[str] | None = None, container_args: str = "",
                files: list[str] | None = None) -> "Subtask":
        """Declare a service only this app uses: started by the app's main task as a subtask, on the same network, with
        no external endpoint (see clearml_app.subtasks). `command` runs in `image` and listens on `port`.
        Either a `command` in an `image` (any service), or a Python `script` of your own (shipped with the subtask and
        run with its `requirements` installed). `queue` defaults to the app's queue. `container_args`: docker-style
        arguments for the subtask's container (`-e NAME=value`). `files`: more local files shipped with it."""
        from .subtasks import Subtask
        if not command and not script:
            raise ValueError(f"subtask {name!r}: give a command (in an image) or a Python script")
        files = list(files or [])
        if script:
            files.insert(0, script)
            command = command or f"python {os.path.basename(script)}"
        s = Subtask(self, name, image, command, port, env, working_dir, queue, requirements, container_args, files)
        self.subtasks[name] = s
        self.use("subtask", name, image=image, port=int(port))
        return s

    def start_subtasks(self, queue: str | None = None) -> dict[str, "Subtask"]:
        """Start every declared subtask under this app's main task (after it, on its queue unless given). Stopping or
        aborting the main task stops them."""
        from .subtasks import default_queue, install_cascade
        queue = queue or default_queue(self)
        if not queue and any(not s.queue for s in self.subtasks.values()):
            raise PlatformError("start_subtasks: no queue (the main task was not enqueued; pass queue=...)")
        install_cascade(self)
        for s in self.subtasks.values():
            s.start(queue)
        if self.deployed:
            self.task.update_parameters({"App/subtasks": json.dumps({n: s.task_id for n, s in self.subtasks.items()})})
        return self.subtasks

    def stop_subtasks(self, reason: str = "") -> list[str]:
        """Stop this main task's subtasks now (they also stop when it ends)."""
        from .subtasks import stop_all
        out = stop_all(self, reason or f"stopped by {self.name}")
        for s in self.subtasks.values():
            s.task_id, s._address = None, None
        return out

    # ------------------------------------------------------------------ data
    def dataset(self, name: str, project: str | None = None, version: str | None = None) -> str:
        """A ClearML Dataset the app reads (by name, newest version unless given), as a local folder. Recorded as a
        reference; a published version reads the dataset version it recorded."""
        from clearml import Dataset
        pinned = self._recorded("dataset", name) if self.deployed else None
        ds = Dataset.get(dataset_id=pinned["id"]) if pinned and pinned.get("id") else \
            Dataset.get(dataset_project=project or self.project, dataset_name=name, dataset_version=version)
        self.use("dataset", name, version=ds.version, id=ds.id)
        return ds.get_local_copy()

    # ------------------------------------------------------------------ the instance page
    def statuses(self) -> dict[str, str]:
        """The platform's status of each task this app depends on (its subtasks, the instances behind its services),
        by task id. Empty when it cannot be read."""
        ids = [s.task_id for s in self.subtasks.values() if s.task_id]
        ids += [c.instance_id for c in self.components.values() if c.instance_id]
        if not ids:
            return {}
        try:
            rows = call(self.session, "tasks", "get_all_ex", {"id": ids, "search_hidden": True,
                                                              "only_fields": ["id", "status"]}).get("tasks") or []
        except PlatformError:
            return {}
        return {r["id"]: r.get("status") or "" for r in rows}

    def overview(self) -> None:
        """Deployed: what the instance page shows at the top - the version, who it runs as, its subtasks and the
        services it calls. Written to the instance's `App/overview` (the dashboard template reads it)."""
        if not self.deployed:
            return
        from .templates import overview_html
        try:
            self.task.update_parameters({"App/overview": overview_html(self, self.statuses())})
        except Exception as e:  # noqa: BLE001 - the page is a convenience; serving goes on
            print(f"clearml_app: could not update the overview: {e}", flush=True)

    def external(self, key: str, url: str, kind: str = "external") -> Component:
        """An API outside the platform that the app calls (shown on the app's page; nothing is looked up)."""
        c = Component(self, key, kind, url, None, "")
        c.base = url.rstrip("/")
        self.components[key] = c
        self.use("external", url, kind=kind, url=c.base)
        return c

    # ------------------------------------------------------------------ references
    def use(self, type: str, name: str, version: Any = None, id: str | None = None, **fields: Any) -> dict:
        """Record that this version uses something with a life of its own: a model, a dataset, a prompt, a service,
        an external API, or anything else (`type` is free text). The version's Uses list shows every reference;
        `id` (a platform object's id) or `url` lets a UI link to it. Services, prompts and eval sets record
        themselves; call this for anything else the app depends on."""
        ref = {"type": type, "name": name, "version": None if version is None else str(version), "id": id,
               **{k: v for k, v in fields.items() if v is not None}}
        self.uses[ref_key(type, name)] = ref
        self._save_config()
        return ref

    def _recorded(self, type: str, name: str) -> dict | None:
        """Deployed: the reference the published version recorded."""
        return next((u for u in self._version_cfg.get("uses") or []
                     if u.get("type") == type and u.get("name") == name), None)

    def _project_id(self, name: str) -> str:
        found = call(self.session, "projects", "get_all_ex", {"name": f"^{re.escape(name)}$", "search_hidden": True,
                                                              "only_fields": ["id"]}).get("projects") or []
        if not found:
            raise PlatformError(f"project {name!r} not found")
        return found[0]["id"]

    def _router_token(self) -> str:
        """One router token for exactly the routes this app's components are on, renewed before it expires."""
        with self._lock:
            if self._token and self._token[1] > time.time() + 3600:
                return self._token[0]
            ids = sorted({c.route_id for c in self.components.values() if c.route_id})
            names = sorted({c.route for c in self.components.values() if c.route and not c.route_id})
            if names:
                routes = call(self.session, "routers", "get_routes", {}).get("routes") or []
                ids += [r["id"] for r in routes if r["name"] in names]
            token = call(self.session, "auth", "generate_endpoint_router_token", {
                "label": f"{self.name} components", "expiration_sec": TOKEN_SECONDS, "endpoints": ids})["token"]
            self._token = (token, time.time() + TOKEN_SECONDS)
            return token

    # ------------------------------------------------------------------ prompts, tools, tracing
    def prompt(self, name: str, alias: str | None = "production", version: int | None = None):
        """A prompt from the prompt registry (clearml_app.prompts), by alias (default `production`) or version number.
        The version it resolved to is recorded on this version. A published app runs the prompt version its version
        recorded, whatever the alias points at now: moving an alias changes the next version, not a scored one."""
        from . import prompts
        pinned = self._recorded("prompt", name) if self.deployed else None
        if pinned and pinned.get("version"):
            p = prompts.load(name, version=int(pinned["version"]))
        else:
            p = prompts.load(name, alias=alias, version=version)
        self.prompts[name] = {**p.ref(), "alias": alias if version is None else None}
        self.use("prompt", name, version=p.version, id=p.id, alias=alias if version is None else None)
        return p

    def trace(self, fn: Callable | None = None, *, kind: str = "chain", name: str | None = None):
        """Decorator: record each call of this function as a span (retriever, llm, tool, embed, chain...)."""
        def deco(f: Callable) -> Callable:
            self.steps[name or f.__name__] = kind
            return self.tracer.wrap(f, name, kind)
        return deco(fn) if fn else deco

    def tool(self, fn: Callable | None = None, *, name: str | None = None):
        """Decorator for a tool: traced as kind `tool` and listed on the version."""
        def deco(f: Callable) -> Callable:
            self.tools[name or f.__name__] = {"doc": (f.__doc__ or "").strip().split("\n")[0]}
            self.steps[name or f.__name__] = "tool"
            self._save_config()
            return self.tracer.wrap(f, name, "tool")
        return deco(fn) if fn else deco

    def tagged(self, *tags: str) -> tagged:
        return tagged(*tags)

    def config(self) -> dict:
        """What this run recorded: the snapshot a version keeps."""
        return {"name": self.name, "project": self.project, "entrypoint": self.entrypoint,
                "inputs": getattr(self, "entrypoint_inputs", None), "uses": list(self.uses.values()), "tools": self.tools,
                "subtasks": [s.spec() for s in self.subtasks.values()], "columns": self.columns}

    def _save_config(self) -> None:
        if self.deployed:
            return
        self.run_task.set_configuration_object("App", config_text=json.dumps(self.config(), indent=2, default=str),
                                               description="What this run uses, its entrypoint and tools")

    # ------------------------------------------------------------------ evaluate and publish
    def evaluate(self, fn: Callable, eval_set: str, scorers: list, judge: Component | None = None) -> dict:
        from .evals import run_eval
        return run_eval(self, fn, eval_set, scorers, judge)

    def eval_set(self, name: str, rows: list[dict] | None = None) -> str:
        """The id of the eval set `name` (a ClearML Dataset in the app's project); with `rows`, a new version of it."""
        from .evals import eval_set
        return eval_set(self, name, rows)

    def set_entrypoint(self, entrypoint: Callable) -> None:
        """The function a published version serves; its parameters are recorded as the version's inputs."""
        self.entrypoint = f"{entrypoint.__module__}:{entrypoint.__name__}"
        self.entrypoint_inputs = _signature(entrypoint)
        self._save_config()

    def create_version(self, entrypoint: Callable | None = None, comment: str = "") -> dict:
        """Register this run as the app's next version: an immutable snapshot (code reference, what it uses,
        entrypoint and inputs, its eval scores), state `registered`. Nothing is deployed."""
        if self.deployed:
            raise PlatformError("a version is created from a run, not from a published app")
        if entrypoint is not None:
            self.set_entrypoint(entrypoint)
        self.tracer.flush(wait=True)
        self.version = versions.create(self, comment)
        self._version_cfg = self.version["design"]
        return self.version

    def publish(self, entrypoint: Callable, files: list[str], requirements: list[str], queue: str,
                page: str | None = None, min_scores: dict[str, float] | None = None, runtime=None,
                run_as: str | None = None, strategy: str = "rolling", dashboard=None,
                columns: list[dict] | None = None) -> dict:
        """Deploy a version of this app: this run's version (created now if there is none) is uploaded as the
        app's next catalogue version and started; the live one is replaced once it answers.

        `runtime` - what serves it (default `clearml_app_runtime`; any module meeting the runtime contract).
        `run_as`  - a service user (name or id) the instance runs as, instead of the caller.
        `strategy` - `rolling` (default: the new instance answers before the live one stops; needs room for both)
                     or `recreate` (the live one stops first: for a pool with no room to spare).
        `dashboard` - the instance page (a clearml_app.templates template; default `service_health()`).
        `columns` - the instance table's columns (`templates.column(title, metric, variant)`).
        Same as `AppSpec(...).create()` then `.launch(queue)`."""
        from .publish import publish
        return publish(self, entrypoint, files, requirements, queue, page, min_scores, runtime, run_as, strategy,
                       dashboard, columns)

    def close(self) -> None:
        self.tracer.close()
