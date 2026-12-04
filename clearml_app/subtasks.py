"""Subtasks: the services an app needs that nobody else should reach.

An app's main task (a run while developing, the running instance once published) starts its subtasks as tasks of its
own, each linked to the main task (`Subtask/main_task`, system tag `app-subtask-of:<main task id>`). A subtask is not an app: it has no external endpoint and no router route.
It runs on the same cluster network as the main task, publishes its private address on its own task, and the main
task reads it from there. Nothing authenticates between them; the network keeps everyone else out.

    vectors = app.subtask("vectors", image="qdrant/qdrant:v1.12.4", command="/qdrant/qdrant", port=6333)
    app.start_subtasks()
    requests.get(f"{vectors.url}/collections")      # http://<private ip>:6333, waits until it is published

Lifetime: a subtask lives and dies with its main task. Stopping or aborting the main task stops every subtask (an
abort callback, and an exit hook for a run that simply ends); a subtask also stops itself when its parent is no
longer running, so nothing is left behind if the main task is killed outright.

Why not `parent`: today's apiserver treats any running child of an app instance as the instance's workload and reads
the instance's status and endpoint from it (bll/apps/instance_monitor.py, _get_monitored_task), so an instance with a
subtask as child never shows as active. Until the monitor can tell a subtask from a workload (as it does for replicas),
the link is explicit.

What runs inside a subtask is `subtask_main.py` (shipped as the subtask's script): it starts the command, waits until
the port answers, writes the address to the task's runtime properties, and watches the parent.
"""
from __future__ import annotations

import atexit
import json
import os
import time
from typing import TYPE_CHECKING

from .trace import mark_use, ref_key

if TYPE_CHECKING:
    from .app import App

SUBTASK_TAG = "app-subtask"
ADDRESS = "subtask_address"   # runtime properties a subtask publishes
PORT = "subtask_port"
SHIM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "subtask_main.py")
RUNNING = ("created", "queued", "in_progress")


class Subtask:
    """A declared subtask. `url` and `headers` work like a service's, so the code that calls it does not care."""

    def __init__(self, app: "App", name: str, image: str, command: str, port: int, env: dict[str, str] | None,
                 working_dir: str | None, queue: str | None, requirements: list[str] | None,
                 container_args: str = "", files: list[str] | None = None):
        self.app, self.name, self.image, self.command, self.port = app, name, image, command, int(port)
        self.env, self.working_dir, self.queue = dict(env or {}), working_dir, queue
        self.requirements = list(requirements or [])
        self.container_args = container_args
        self.files = list(files or [])   # local files shipped with the subtask, written next to it before it starts
        self.task_id: str | None = None
        self._address: str | None = None

    @property
    def ref(self) -> str:
        return ref_key("subtask", self.name)

    def spec(self) -> dict:
        """What the version records: how to start it (not which task served it, which changes per instance)."""
        return {"name": self.name, "image": self.image, "command": self.command, "port": self.port,
                "working_dir": self.working_dir, "env": sorted(self.env)}

    def start(self, queue: str) -> str:
        """Create the subtask under the main task and enqueue it. Returns its task id."""
        from .app import call
        if self.task_id:
            return self.task_id
        parent = self.app.task
        with open(SHIM) as f:
            shim = f.read()
        if self.files:
            import base64
            shipped = {}
            for path in self.files:
                with open(path, "rb") as f:
                    shipped[os.path.basename(path)] = base64.b64encode(f.read()).decode()
            shim = f"_SUBTASK_FILES = {json.dumps(shipped)}\n" + shim
        params = {"command": self.command, "port": str(self.port), "working_dir": self.working_dir or "",
                  "env": json.dumps(self.env), "main_task": parent.id}
        created = call(self.app.session, "tasks", "create", {
            "name": f"{owner_label(self.app)} / {self.name}", "project": parent.project, "type": "service",
            "system_tags": [SUBTASK_TAG, f"app-subtask-of:{parent.id}"],
            "comment": f"Subtask {self.name!r} of {self.app.name} (main task {parent.id}). "
                       "Internal: no external endpoint. Stops when its main task stops.",
            "script": {"diff": shim, "entry_point": "subtask_main.py", "working_dir": ".", "binary": "python3",
                       "requirements": {"pip": "\n".join(["clearml>=2.0", *self.requirements])}},
            "container": {"image": self.image, "arguments": self.container_args},
            "hyperparams": {"Subtask": {k: {"section": "Subtask", "name": k, "value": v} for k, v in params.items()}},
        })["id"]
        call(self.app.session, "tasks", "enqueue", {"task": created, "queue_name": self.queue or queue,
                                                    "status_reason": f"subtask of {parent.id}"})
        self.task_id = created
        print(f"clearml_app: subtask {self.name} started as task {created} on {self.queue or queue}", flush=True)
        return created

    def address(self, timeout_s: int = 30 * 60) -> str:
        """`<private ip>:<port>`, once the subtask has published it (it does so when its port answers)."""
        from .app import PlatformError, call
        if self._address:
            return self._address
        if not self.task_id:
            raise PlatformError(f"subtask {self.name!r} is not started: call app.start_subtasks()")
        deadline, said = time.time() + timeout_s, 0.0
        while time.time() < deadline:
            t = call(self.app.session, "tasks", "get_all_ex", {
                "id": [self.task_id], "search_hidden": True, "only_fields": ["status", "status_message", "runtime"]
            })["tasks"][0]
            runtime = t.get("runtime") or {}
            if runtime.get(ADDRESS):
                self._address = f"{runtime[ADDRESS]}:{runtime.get(PORT) or self.port}"
                print(f"clearml_app: subtask {self.name} answers at {self._address}", flush=True)
                self.app.overview()
                return self._address
            if t.get("status") not in RUNNING:
                raise PlatformError(f"subtask {self.name!r} ({self.task_id}) is {t.get('status')}: "
                                    f"{t.get('status_message') or 'see its log'}")
            if time.time() - said > 60:
                said = time.time()
                print(f"clearml_app: waiting for subtask {self.name} ({t.get('status')})", flush=True)
            time.sleep(5)
        raise PlatformError(f"subtask {self.name!r} did not publish its address in {timeout_s // 60} minutes")

    @property
    def url(self) -> str:
        mark_use(self.ref)
        return f"http://{self.address()}"

    @property
    def headers(self) -> dict[str, str]:
        mark_use(self.ref)
        return {}   # internal: nothing to authenticate

    def record(self) -> dict:
        return {"kind": "subtask", "name": self.name, "task_id": self.task_id, "image": self.image,
                "address": self._address}

    def __repr__(self) -> str:
        return f"<subtask {self.name} {self._address or self.task_id or '(not started)'}>"


def owner_label(app: "App") -> str:
    """Whose subtask this is, as the task list shows it: the instance's version (`support-assistant 1.0.4`), or the
    run and its task id (`support-assistant run 097b873f`) while developing - so two runs' subtasks never look alike."""
    if app.deployed and app.version_number:
        return f"{app.name} {app.version_number}"
    return f"{app.name} run {app.task.id[:8]}"


def default_queue(app: "App") -> str | None:
    """Where subtasks run unless told otherwise: the instance's `Args/subtask_queue` (the launch form's "Where its
    subtasks run", which defaults to the app's own queue), else CLEARML_APP_SUBTASK_QUEUE. Not the main task's
    execution queue: under a resource policy that is an internal queue, and enqueuing there would skip the policy."""
    try:
        q = ((app.task.get_parameters_as_dict().get("Args") or {}).get("subtask_queue") or "").strip()
    except Exception:  # noqa: BLE001
        q = ""
    return q or os.environ.get("CLEARML_APP_SUBTASK_QUEUE") or None


def stop_all(app: "App", reason: str) -> list[str]:
    """Stop every subtask of this main task that is still running. Returns the ids it stopped."""
    from .app import PlatformError, call
    ids = [s.task_id for s in app.subtasks.values() if s.task_id]
    stopped = []
    for tid in ids:
        try:
            call(app.session, "tasks", "stop", {"task": tid, "force": True, "status_reason": reason})
            stopped.append(tid)
        except PlatformError:
            pass   # already stopped
    if stopped:
        print(f"clearml_app: stopped {len(stopped)} subtask(s): {reason}", flush=True)
    return stopped


def install_cascade(app: "App") -> None:
    """Abort the main task -> its subtasks stop. Also when a run just ends."""
    if getattr(app, "_cascade", False):
        return
    app._cascade = True
    try:
        app.task.register_abort_callback(lambda: stop_all(app, f"main task {app.task.id} aborted"),
                                         callback_execution_timeout=60)
    except Exception:  # noqa: BLE001 - a task not run by an agent still gets the exit hook
        pass
    atexit.register(lambda: stop_all(app, f"main task {app.task.id} ended"))
