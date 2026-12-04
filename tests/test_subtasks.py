"""Subtasks, create/launch and the instance page, against a fake platform."""
from __future__ import annotations

import base64
import json
from unittest import mock

import pytest

from clearml_app import templates
from clearml_app.app import PlatformError
from clearml_app.publish import AppSpec
from test_objects import FakePlatform, make_app


class Platform(FakePlatform):
    def __init__(self):
        super().__init__()
        self.tasks: dict[str, dict] = {}

    def answer(self, service, action, body):
        if (service, action) == ("tasks", "create"):
            tid = f"sub-{len(self.tasks) + 1}"
            self.tasks[tid] = {"id": tid, "status": "created", "runtime": {}, **body}
            return {"id": tid}
        if (service, action) == ("tasks", "enqueue"):
            self.tasks[body["task"]]["status"] = "queued"
            return {}
        if (service, action) == ("tasks", "stop"):
            if body["task"] in self.tasks:
                self.tasks[body["task"]]["status"] = "stopped"
            return {}
        if (service, action) == ("tasks", "get_all_ex") and body.get("id") and body["id"][0] in self.tasks:
            return {"tasks": [self.tasks[i] for i in body["id"]]}
        if (service, action) == ("apps", "upload_custom_app"):
            return {"app_ids": ["app-triage"]}
        if (service, action) == ("apps", "launch_instance"):
            return {"instance": "inst-new"}
        return super().answer(service, action, body)


def app_with_vectors(platform):
    app = make_app(platform)
    v = app.subtask("vectors", image="qdrant/qdrant:v1.12.4", command="/qdrant/qdrant", port=6333,
                    working_dir="/qdrant")
    return app, v


def test_a_subtask_runs_under_the_main_task_with_no_endpoint():
    platform = Platform()
    app, v = app_with_vectors(platform)
    app.start_subtasks(queue="cpu")
    t = platform.tasks[v.task_id]
    assert t["project"] == "proj-1" and t["status"] == "queued"
    assert t["name"] == f"{app.name} run {app.task.id[:8]} / vectors"       # whose it is, in the task list
    # linked to its main task explicitly, not as `parent`: the apiserver reads an app instance's status from any
    # running child, so a child subtask would hide the app's own status and endpoint
    assert "parent" not in t and "app-subtask-of:run-1" in t["system_tags"]
    assert t["hyperparams"]["Subtask"]["main_task"]["value"] == "run-1"
    assert t["container"]["image"] == "qdrant/qdrant:v1.12.4"
    assert t["script"]["entry_point"] == "subtask_main.py" and "subtask_address" in t["script"]["diff"]
    assert {k: p["value"] for k, p in t["hyperparams"]["Subtask"].items()}["command"] == "/qdrant/qdrant"
    assert "external_service" not in t["system_tags"]          # no router endpoint is ever requested
    enq = next(c[2] for c in platform.calls if c[:2] == ("tasks", "enqueue"))
    assert enq["queue_name"] == "cpu"


def test_starting_twice_starts_once():
    platform = Platform()
    app, v = app_with_vectors(platform)
    app.start_subtasks(queue="cpu")
    app.start_subtasks(queue="cpu")
    assert len(platform.tasks) == 1


def test_the_version_records_how_to_start_a_subtask_not_which_task_served_it():
    platform = Platform()
    app, v = app_with_vectors(platform)
    app.start_subtasks(queue="cpu")
    design = platform.models[app.create_version()["id"]]["design"]
    assert design["subtasks"] == [{"name": "vectors", "image": "qdrant/qdrant:v1.12.4", "command": "/qdrant/qdrant",
                                   "port": 6333, "working_dir": "/qdrant", "env": []}]
    assert v.task_id not in json.dumps(design)


def test_the_main_task_reads_the_address_the_subtask_published():
    platform = Platform()
    app, v = app_with_vectors(platform)
    app.start_subtasks(queue="cpu")
    platform.tasks[v.task_id].update(status="in_progress", runtime={"subtask_address": "10.0.3.17", "subtask_port": "6333"})
    assert v.address() == "10.0.3.17:6333"
    assert v.url == "http://10.0.3.17:6333" and v.headers == {}


def test_a_subtask_that_ended_before_answering_is_an_error():
    platform = Platform()
    app, v = app_with_vectors(platform)
    app.start_subtasks(queue="cpu")
    platform.tasks[v.task_id].update(status="failed", status_message="image pull failed")
    with pytest.raises(PlatformError, match="failed: image pull failed"):
        v.address()


def test_stopping_the_main_task_stops_its_subtasks():
    from clearml_app.subtasks import stop_all
    platform = Platform()
    app, v = app_with_vectors(platform)
    app.subtask("embedder", image="llama", port=8081, command="/app/llama-server")
    app.start_subtasks(queue="cpu")
    callback = app.task.register_abort_callback.call_args.args[0]   # what the platform calls on abort
    callback()
    assert {t["status"] for t in platform.tasks.values()} == {"stopped"}
    assert stop_all(app, "again") == list(platform.tasks)          # idempotent


def test_subtasks_default_to_the_queue_the_launch_form_set():
    platform = Platform()
    app, v = app_with_vectors(platform)
    app.task.get_parameters_as_dict.return_value = {"Args": {"subtask_queue": "cpu-small"}}
    app.start_subtasks()
    assert next(c[2] for c in platform.calls if c[:2] == ("tasks", "enqueue"))["queue_name"] == "cpu-small"


def test_no_queue_anywhere_is_an_error():
    platform = Platform()
    app, v = app_with_vectors(platform)
    app.task.get_parameters_as_dict.return_value = {}
    with pytest.raises(PlatformError, match="no queue"):
        app.start_subtasks()


def _spec(platform, **kw):
    app, _ = app_with_vectors(platform)
    fn = mock.MagicMock(__module__="triage", __name__="triage")
    with mock.patch("clearml_app.publish._files", return_value=[]), mock.patch("clearml_app.app._signature", return_value=[]):
        spec = AppSpec(app, fn, files=[], **kw)
        created = spec.create("cpu")
    return app, spec, created


def manifest(platform) -> str:
    up = next(c[2] for c in platform.calls if c[:2] == ("apps", "upload_custom_app"))
    return base64.b64decode(up["config"]).decode()


def test_create_registers_and_uploads_without_launching():
    platform = Platform()
    app, spec, created = _spec(platform)
    assert created["application"] == "app-triage" and created["version"] == "1.0.1"
    assert not any(c[:2] == ("apps", "launch_instance") for c in platform.calls)
    assert "app-state:registered" in platform.models[created["version_id"]]["system_tags"]


def test_the_instance_page_and_columns_come_from_the_spec():
    platform = Platform()
    cols = [templates.column("p95 ms", "requests", "latency_p95_ms"), templates.column("Recall", "eval", "recall")]
    app, spec, created = _spec(platform, dashboard=templates.service_health(), columns=cols)
    conf = manifest(platform)
    lines = json.loads(conf[conf.index("dashboard { lines: ") + len("dashboard { lines: "):conf.rindex("}")].strip())
    kinds = [c["type"] for line in lines for c in line["contents"]]
    assert kinds[0] == "html" and "${hyperparams.App.overview.value}" in lines[0]["contents"][0]["text"]
    assert [c["variant"] for line in lines for c in line["contents"] if c["type"] == "scalar"] == \
        ["latency_p95_ms", "recall"]
    app.columns = [templates.column(str(i), "m", str(i)) for i in range(4)]
    four = templates.service_health()(app)
    assert [len(line["contents"]) for line in four if line["contents"][0]["type"] == "scalar"] == [4]  # one strip
    assert [len(line["contents"]) for line in four if line["contents"][0]["type"] == "scalar-histogram"] == [2]
    # the overview is sized to its lines: the heading, then one per subtask
    assert lines[0]["style"]["height"] == f"{48 + 24 * 2}px"   # heading + one subtask
    assert "log" in kinds
    assert platform.models[created["version_id"]]["design"]["columns"] == cols
    assert "name: subtask_queue" in conf
    conf.encode("ascii")   # the manifest parser takes ASCII only


def test_launch_starts_the_created_version_and_passes_the_subtask_queue():
    platform = Platform()
    app, spec, created = _spec(platform)
    with mock.patch("clearml_app.publish._wait_until_up", return_value="https://router/x/"):
        out = spec.launch("cpu")
    launch = next(c[2] for c in platform.calls if c[:2] == ("apps", "launch_instance"))
    assert launch["launch_params"]["version"] == created["version_id"]
    assert launch["launch_params"]["subtask_queue"] == "cpu"
    assert out["instance"] == "inst-new" and "app-state:live" in platform.models[created["version_id"]]["system_tags"]


def test_launch_before_create_is_refused():
    platform = Platform()
    app, _ = app_with_vectors(platform)
    spec = AppSpec(app, mock.MagicMock(__module__="triage", __name__="triage"), files=[])
    with pytest.raises(PlatformError, match="create"):
        spec.launch("cpu")


def test_the_overview_escapes_what_it_shows():
    platform = Platform()
    app, v = app_with_vectors(platform)
    app.name = "<script>x</script>"
    html = templates.overview_html(app)
    assert "<script>" not in html and "&lt;script&gt;" in html and "vectors" in html


def test_a_subtask_can_be_your_own_python_service(tmp_path):
    import base64 as b64
    server = tmp_path / "embed_server.py"
    server.write_text("print('serving')\n")
    platform = Platform()
    app = make_app(platform)
    s = app.subtask("embedder", script=str(server), port=8081, requirements=["fastapi"])
    app.start_subtasks(queue="cpu")
    t = platform.tasks[s.task_id]
    assert t["container"]["image"] == "python:3.11-slim"
    assert {k: p["value"] for k, p in t["hyperparams"]["Subtask"].items()}["command"] == "python embed_server.py"
    first = t["script"]["diff"].splitlines()[0]
    shipped = json.loads(first.split("=", 1)[1])
    assert b64.b64decode(shipped["embed_server.py"]).decode() == "print('serving')\n"
    assert "fastapi" in t["script"]["requirements"]["pip"]


def test_a_subtask_needs_a_command_or_a_script():
    with pytest.raises(ValueError):
        make_app(Platform()).subtask("x", port=1)


def test_an_instance_names_its_subtasks_after_its_version():
    platform = Platform()
    app, v = app_with_vectors(platform)
    app.deployed, app.version = True, {"number": "1.0.4", "id": "ver-4"}
    app.start_subtasks(queue="cpu")
    assert platform.tasks[v.task_id]["name"] == f"{app.name} 1.0.4 / vectors"
