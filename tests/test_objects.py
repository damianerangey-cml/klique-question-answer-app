"""The SDK's first-class objects, against a fake platform: runs vs versions, services by stable id, identity."""
from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest

from clearml_app import versions
from clearml_app.app import App, PlatformError


class FakePlatform:
    """Answers the API calls the SDK makes, and records them."""

    def __init__(self):
        self.calls: list[tuple[str, str, dict, dict | None]] = []
        self.models: dict[str, dict] = {}
        self.routes = [{"id": "route-1", "name": "chat", "urls": ["https://router/service/inst-1/"],
                        "tasks": [{"id": "inst-1", "app_id": "llm-app"}]}]

    def send_request(self, service, action, json=None, headers=None, **_):
        self.calls.append((service, action, json or {}, headers))
        data = self.answer(service, action, json or {})
        return SimpleNamespace(status_code=200, json=lambda: {"data": data, "meta": {}})

    def answer(self, service, action, body):
        if (service, action) == ("routers", "get_routes"):
            if "id" in body:
                return {"routes": [r for r in self.routes if r["id"] in body["id"]]}
            return {"routes": [r for r in self.routes if body.get("name", "").strip("^$") == r["name"]]}
        if (service, action) == ("models", "create"):
            mid = f"model-{len(self.models) + 1}"
            self.models[mid] = {"id": mid, **body}
            return {"id": mid}
        if (service, action) == ("models", "get_all_ex"):
            rows = list(self.models.values())
            if "id" in body:
                rows = [m for m in rows if m["id"] in body["id"]]
            return {"models": rows}
        if (service, action) == ("models", "update"):
            self.models[body["model"]].update({k: v for k, v in body.items() if k != "model"})
            return {}
        if (service, action) == ("tasks", "get_all_ex"):
            return {"tasks": []}
        if (service, action) == ("users", "get_current_user"):
            return {"user": {"id": "svc-1", "name": "app-triage", "role": "user"}}
        return {}


def make_app(platform: FakePlatform) -> App:
    run = mock.MagicMock()
    run.id, run.project, run.session = "run-1", "proj-1", platform
    run.data.script = SimpleNamespace(repository="https://git/repo", branch="main", version_num="abc123",
                                      entry_point="run.py")
    with mock.patch("clearml_app.app.Tracer"):
        app = App("Ops", "triage", run, deployed=False, tracing="off")
    app.last_eval = {"category_match": 0.8}
    return app


def test_a_run_is_not_a_version():
    app = make_app(FakePlatform())
    assert app.version is None
    assert app.version_number == ""


def test_create_version_registers_an_immutable_snapshot_linked_to_its_run():
    platform = FakePlatform()
    app = make_app(platform)
    app.use("dataset", "golden", version="3", id="ds-1")
    v = app.create_version(comment="first")
    m = platform.models[v["id"]]
    assert v["number"] == "1.0.1" and v["state"] == "registered"
    assert m["task"] == "run-1" and m["ready"] is True and m["framework"] == "clearml-app"
    assert m["design"]["uses"] == [{"type": "dataset", "name": "golden", "version": "3", "id": "ds-1"}]
    assert m["design"]["code"]["commit"] == "abc123"
    assert m["design"]["scores"] == {"category_match": 0.8}
    assert m["metadata"]["eval/category_match"]["value"] == "0.8"
    assert set(m["system_tags"]) == {"app-version", "app-number:1.0.1", "app-state:registered"}


def test_versions_are_numbered_after_the_newest():
    platform = FakePlatform()
    app = make_app(platform)
    assert [app.create_version()["number"] for _ in range(3)] == ["1.0.1", "1.0.2", "1.0.3"]


def test_a_state_change_touches_only_tags():
    platform = FakePlatform()
    app = make_app(platform)
    v = app.create_version()
    design = dict(platform.models[v["id"]]["design"])
    versions.set_state(platform, v, state="live", instance_id="inst-9")
    updates = [c[2] for c in platform.calls if c[:2] == ("models", "update")]
    assert updates and all(set(u) == {"model", "system_tags"} for u in updates)
    tags = set(platform.models[v["id"]]["system_tags"])
    assert {"app-state:live", "app-instance-id:inst-9"} <= tags and "app-state:registered" not in tags
    assert platform.models[v["id"]]["design"] == design


def test_a_service_is_recorded_by_its_route_id():
    platform = FakePlatform()
    app = make_app(platform)
    llm = app.service("llm", kind="llm", route="chat", path="/v1")
    assert llm.route_id == "route-1" and llm.instance_id == "inst-1"
    assert llm.url == "https://router/service/inst-1/v1"
    ref = app.uses["service:chat"]
    assert ref["id"] == "route-1" and ref["route_id"] == "route-1" and ref["instance_id"] == "inst-1"


def test_a_service_survives_its_instance_being_replaced():
    platform = FakePlatform()
    app = make_app(platform)
    app.service("llm", route_id="route-1")
    platform.routes[0].update(urls=["https://router/service/inst-2/"], tasks=[{"id": "inst-2", "app_id": "llm-app"}])
    again = app.service("llm", route_id=app.uses["service:chat"]["route_id"])
    assert again.instance_id == "inst-2" and app.uses["service:chat"]["id"] == "route-1"


def test_a_route_with_nothing_serving_it_is_refused():
    platform = FakePlatform()
    platform.routes[0].update(urls=[], tasks=[])
    with pytest.raises(PlatformError, match="no instance serving"):
        make_app(platform).service("llm", route="chat")


def test_publish_launches_as_the_service_user_when_asked():
    from clearml_app import publish as P
    platform = FakePlatform()
    app = make_app(platform)
    platform.answer = (lambda orig: lambda s, a, b: (
        {"queues": [{"id": "q1"}]} if (s, a) == ("queues", "get_all")
        else {"users": [{"id": "svc-1", "name": "app-triage"}]} if (s, a) == ("users", "get_service_users")
        else {"app_ids": ["app-triage"]} if (s, a) == ("apps", "upload_custom_app")
        else {"instance": "inst-7"} if (s, a) == ("apps", "launch_instance")
        else orig(s, a, b)))(platform.answer)
    fn = mock.MagicMock(__module__="triage", __name__="triage")
    with mock.patch.object(P, "_wait_until_up", return_value="https://router/service/inst-7/"), \
            mock.patch.object(P, "_files", return_value=[]), mock.patch("clearml_app.app._signature", return_value=[]):
        out = P.publish(app, fn, [], [], "cpu", None, None, run_as="app-triage")
    launch = next(c for c in platform.calls if c[:2] == ("apps", "launch_instance"))
    assert launch[3] == {"X-ClearML-Impersonate-As": "svc-1"}
    assert launch[2]["launch_params"]["version"] == out["version_id"]
    assert "app-state:live" in platform.models[out["version_id"]]["system_tags"]
    assert "app-run-as:svc-1" in platform.models[out["version_id"]]["system_tags"]


def test_a_deployed_app_runs_the_prompt_its_version_recorded():
    platform = FakePlatform()
    app = make_app(platform)
    app.deployed = True
    app._version_cfg = {"uses": [{"type": "prompt", "name": "instructions", "version": "2"}]}
    with mock.patch("clearml_app.prompts.load") as load:
        load.return_value = SimpleNamespace(version=2, id="p2", ref=lambda: {"name": "instructions", "version": 2})
        app.prompt("instructions")
    load.assert_called_once_with("instructions", version=2)


def _publish_with(platform, app, **kw):
    from clearml_app import publish as P
    platform.answer = (lambda orig: lambda s, a, b: (
        {"app_ids": ["app-triage"]} if (s, a) == ("apps", "upload_custom_app")
        else {"instance": "inst-new"} if (s, a) == ("apps", "launch_instance")
        else orig(s, a, b)))(platform.answer)
    fn = mock.MagicMock(__module__="triage", __name__="triage")
    order = []
    real_call = P.call

    def spy(session, service, action, body):
        if (service, action) == ("tasks", "stop"):
            order.append("stop old")
        return real_call(session, service, action, body)

    def up(*_a, **_k):
        order.append("new answers")
        return "https://router/x/"

    with mock.patch.object(P, "_wait_until_up", side_effect=up), mock.patch.object(P, "call", side_effect=spy), \
            mock.patch.object(P, "_files", return_value=[]), mock.patch("clearml_app.app._signature", return_value=[]):
        P.publish(app, fn, [], [], "cpu", None, None, **kw)
    return order


def _with_a_live_version(platform):
    app = make_app(platform)
    old = app.create_version()
    versions.set_state(platform, old, state="live", instance_id="inst-old")
    app.version = None
    return app


def test_rolling_publish_stops_the_live_instance_only_after_the_new_one_answers():
    platform = FakePlatform()
    assert _publish_with(platform, _with_a_live_version(platform)) == ["new answers", "stop old"]


def test_recreate_publish_frees_the_live_instance_first():
    platform = FakePlatform()
    assert _publish_with(platform, _with_a_live_version(platform), strategy="recreate") == ["stop old", "new answers"]


def test_an_unknown_strategy_is_refused():
    platform = FakePlatform()
    with pytest.raises(ValueError):
        _publish_with(platform, make_app(platform), strategy="yolo")


def test_run_as_is_granted_exactly_what_the_version_uses():
    from clearml_app import publish as P
    platform = FakePlatform()
    app = make_app(platform)
    app.service("llm", route="chat")
    app.use("prompt", "instructions", version=2, id="prompt-model-2")
    app.use("dataset", "golden", id="ds-1")   # used to evaluate, not to serve: no access needed
    v = app.create_version()
    needed = P.access_needed(app, v, "app-triage")
    assert needed == [("project", "proj-1", "read_write", "its project: traces, instances, scalars"),
                      ("app", "app-triage", "read", "its catalogue app"),
                      ("model", v["id"], "read", "its version"),
                      ("model", "prompt-model-2", "read", "prompt instructions v2")]
    P.grant(app, "svc-1", needed)
    rules = [c[2] for c in platform.calls if c[:2] == ("permissions", "add_or_update_access_rule")]
    assert [r["users"] for r in rules] == [["svc-1"]] * 4
    assert len({r["id"] for r in rules}) == 4   # one rule per entity, stable across publishes
    assert all(r["entity_type"] != "route" for r in rules)
    assert P.grant(app, "svc-1", needed) == [r["id"] for r in rules]


def test_run_as_on_a_queue_it_may_not_use_stops_before_anything_is_created():
    from clearml_app import publish as P
    platform = FakePlatform()
    app = make_app(platform)
    platform.answer = (lambda orig: lambda s, a, b: (
        {"users": [{"id": "svc-1", "name": "app-triage"}]} if (s, a) == ("users", "get_service_users")
        else {"queues": []} if (s, a) == ("queues", "get_all")
        else orig(s, a, b)))(platform.answer)
    fn = mock.MagicMock(__module__="triage", __name__="triage")
    with pytest.raises(PlatformError, match="cannot use queue 'cpu'.*Nothing was created"):
        P.publish(app, fn, [], [], "cpu", None, None, run_as="app-triage")
    assert platform.models == {}
    assert not any(c[:2] in (("apps", "upload_custom_app"), ("apps", "launch_instance")) for c in platform.calls)
