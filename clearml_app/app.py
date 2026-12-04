"""The App object: register, declare components, trace, evaluate, publish.

Two modes, one code path:
  * development - `python my_app.py` on a laptop or as a task. `App.create` makes a new version (a task) for the run.
  * deployed    - the published app's runner sets CLEARML_APP_VERSION. `App.create` then loads that version instead
                  of making one, and records traces on the running instance's own task.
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

from .trace import Tracer, mark_use, ref_key, tagged

APP_TAG = "app"
VERSION_TAG = "app-version"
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

    def __init__(self, project: str, name: str, task: Task, version_task: Task, deployed: bool,
                 tracing: str | None = None):
        self.project, self.name = project, name
        self.task = task                  # where traces go: the version's run, or the running instance
        self.version_task = version_task  # the version this code is
        self.deployed = deployed
        self.session: Session = task.session
        self.components: dict[str, Component] = {}
        self.prompts: dict[str, dict] = {}  # name -> the registry version this run loaded
        self.uses: dict[str, dict] = {}     # "<type>:<name>" -> the reference, as the version records it
        self._version_cfg: dict = {}        # deployed: the published version's recorded config
        self.tools: dict[str, dict] = {}
        self.entrypoint: str | None = None
        self.last_eval: dict[str, float] = {}  # the scores of this run's last evaluate()
        self.tracer = Tracer(task, name, tracing)
        self._token: tuple[str, float] | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ register
    @classmethod
    def create(cls, project: str, name: str, description: str = "", tracing: str | None = None) -> "App":
        """Register the app (once) and start a new version for this run - or, inside a published app, load the
        version that was published.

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
        task.set_system_tags(sorted(set(task.get_system_tags() or []) | {VERSION_TAG}))
        task.update_parameters({"App/name": name, "App/project": project})
        # state, number, instance: system tags (see publish.set_state); a new version starts as a draft
        task.set_system_tags(sorted(set(task.get_system_tags() or []) | {"app-state:draft"}))
        app = cls(project, name, task, task, deployed=False, tracing=tracing)
        print(f"clearml_app: {name} - new version {task.id}", flush=True)
        return app

    @classmethod
    def _load(cls, project: str, name: str, version_id: str, tracing: str | None = None) -> "App":
        instance = Task.current_task() or Task.init()
        version = Task.get_task(task_id=version_id)
        instance.set_system_tags(sorted(set(instance.get_system_tags() or []) | {INSTANCE_TAG}))
        instance.update_parameters({"App/name": name, "App/project": project, "App/version_task": version_id})
        app = cls(project, name, instance, version, deployed=True, tracing=tracing)
        cfg = json.loads(version.get_configuration_object("App") or "{}")
        app._version_cfg = cfg
        print(f"clearml_app: {name} - serving version {version_id} ({app.version_number or 'draft'})", flush=True)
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
        tags = self.version_task.get_system_tags() or []
        return next((t.split(":", 1)[1] for t in tags if t.startswith("app-number:")), "")

    # ------------------------------------------------------------------ components
    def service(self, key: str, name: str, kind: str, route: str | None = None, path: str = "",
                project: str | None = None) -> Component:
        """A component that runs as an app instance: a model deployment, a vector store, any service. Found by its
        instance name in `project` (default: the app's own project); its address is its route (stable across
        relaunches)."""
        c = Component(self, key, kind, name, route, path)
        c.project = project or self.project
        project_id = self._project_id(c.project)
        found = call(self.session, "tasks", "get_all_ex", {
            "project": [project_id], "name": f"^{re.escape(name)}$", "search_hidden": True,
            "status": ["in_progress", "queued", "created"], "order_by": ["-last_update"],
            "only_fields": ["id", "status", "application.app_id"]}).get("tasks") or []
        if found:
            c.instance_id, c.instance_status = found[0]["id"], found[0]["status"]
            c.app_id = (found[0].get("application") or {}).get("app_id")
        if route:
            routes = call(self.session, "routers", "get_routes", {"name": f"^{re.escape(route)}$"}).get("routes") or []
            urls = (routes[0].get("urls") or []) if routes else []
            c.base = (urls[0] if urls else "").rstrip("/")
        if not c.instance_id:
            raise PlatformError(f"component {key!r}: no running instance named {name!r} in project {c.project!r}")
        if not c.base:
            raise PlatformError(f"component {key!r}: {name} has no address yet (route {route!r})")
        self.components[key] = c
        self.use("service", name, id=c.instance_id, kind=kind, project=c.project, app_id=c.app_id, route=route)
        return c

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
            names = sorted({c.route for c in self.components.values() if c.route})
            routes = call(self.session, "routers", "get_routes", {}).get("routes") or []
            ids = [r["id"] for r in routes if r["name"] in names]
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
            return self.tracer.wrap(f, name, kind)
        return deco(fn) if fn else deco

    def tool(self, fn: Callable | None = None, *, name: str | None = None):
        """Decorator for a tool: traced as kind `tool` and listed on the version."""
        def deco(f: Callable) -> Callable:
            self.tools[name or f.__name__] = {"doc": (f.__doc__ or "").strip().split("\n")[0]}
            self._save_config()
            return self.tracer.wrap(f, name, "tool")
        return deco(fn) if fn else deco

    def tagged(self, *tags: str) -> tagged:
        return tagged(*tags)

    def _save_config(self) -> None:
        if self.deployed:
            return
        cfg = {"name": self.name, "project": self.project, "entrypoint": self.entrypoint,
               "inputs": getattr(self, "entrypoint_inputs", None),
               "components": {k: c.record() for k, c in self.components.items()},
               "uses": list(self.uses.values()), "prompts": self.prompts, "tools": self.tools}
        self.version_task.set_configuration_object("App", config_text=json.dumps(cfg, indent=2, default=str),
                                                   description="What the app version uses, its entrypoint and tools")

    # ------------------------------------------------------------------ evaluate and publish
    def evaluate(self, fn: Callable, eval_set: str, scorers: list, judge: Component | None = None) -> dict:
        from .evals import run_eval
        return run_eval(self, fn, eval_set, scorers, judge)

    def eval_set(self, name: str, rows: list[dict] | None = None) -> str:
        """The id of the eval set `name` (a ClearML Dataset in the app's project); with `rows`, a new version of it."""
        from .evals import eval_set
        return eval_set(self, name, rows)

    def publish(self, entrypoint: Callable, files: list[str], requirements: list[str], queue: str,
                page: str | None = None, min_scores: dict[str, float] | None = None, runtime=None) -> dict:
        """Upload this version's code as the app's next version and start it. `runtime` is what serves it on the
        platform (default `clearml_app_runtime`; any module meeting the runtime contract)."""
        from .publish import publish
        self.entrypoint = f"{entrypoint.__module__}:{entrypoint.__name__}"
        self.entrypoint_inputs = _signature(entrypoint)
        self._save_config()
        return publish(self, entrypoint, files, requirements, queue, page, min_scores, runtime)

    def close(self) -> None:
        self.tracer.close()
