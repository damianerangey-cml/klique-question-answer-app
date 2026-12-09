"""The instance page's overview and step breakdown: built only from what the app declared and its traces recorded."""
from __future__ import annotations

from clearml_app import templates
from test_objects import FakePlatform, make_app


def span(sid, name, parent, start, ms, kind="chain", uses=(), status="ok"):
    return {"span_id": sid, "parent_id": parent, "name": name, "kind": kind, "start": start, "duration_ms": ms,
            "uses": list(uses), "status": status}


def trace(t0, lookup_ms, model_ms, status="ok", feedback=None, extra=()):
    spans = [span("r", "invoke", None, t0, lookup_ms + model_ms + 5, kind="request"),
             span("h", "handle", "r", t0 + .001, lookup_ms + model_ms),
             # siblings recorded out of order: the summary orders them by when they ran
             span("m", "call_model", "h", t0 + .002 + lookup_ms / 1000, model_ms, kind="llm",
                  uses=["service:model-a", "prompt:system@3"], status=status),
             span("l", "lookup", "h", t0 + .002, lookup_ms, kind="retriever", uses=["subtask:index"]), *extra]
    return {"root": "r", "spans": spans, "status": status, "feedback": feedback, "start": t0}


def test_steps_follow_the_recorded_span_tree_not_a_guess():
    s = templates.step_summary([trace(0, 40, 9000), trace(10, 50, 8000), trace(20, 60, 7000)])
    assert [x["path"] for x in s["steps"]] == [["handle"], ["handle", "lookup"], ["handle", "call_model"]]
    by = {x["path"][-1]: x for x in s["steps"]}
    assert by["lookup"]["median_ms"] == 50 and by["call_model"]["median_ms"] == 8000
    assert by["lookup"]["uses"] == ["subtask:index"]                 # only what the span recorded using
    assert by["call_model"]["uses"] == ["service:model-a", "prompt:system@3"]
    assert by["handle"]["uses"] == []                                 # nothing is attributed upwards
    assert s["requests"] == 3 and s["rated"] == 0


def test_errors_and_ratings_are_counted_from_the_traces():
    s = templates.step_summary([trace(0, 40, 900, status="error", feedback={"score": -1}),
                                trace(1, 40, 900, feedback={"score": 1}), trace(2, 40, 900)])
    assert s["errors"] == 1 and s["rated"] == 2 and s["up"] == 1
    assert {x["path"][-1]: x["errors"] for x in s["steps"]}["call_model"] == 1


def test_depth_is_capped():
    deep = [span("d1", "a", "l", 0.003, 1), span("d2", "b", "d1", 0.004, 1)]
    s = templates.step_summary([trace(0, 40, 900, extra=deep)])
    assert max(len(x["path"]) for x in s["steps"]) == templates.STEP_DEPTH


def test_steps_html_says_what_it_has_and_escapes():
    assert "No requests yet" in templates.steps_html([])
    assert "Tracing is off" in templates.steps_html([], tracing="off")
    t = trace(0, 40, 900)
    t["spans"][1]["name"] = "<script>x</script>"
    out = templates.steps_html([t])
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert "used index" in out and "used model-a, prompt system v3" in out
    assert "Median of the last 1 request &middot; 0 failed &middot; none rated yet" in out


def test_a_trace_without_a_request_frame_starts_at_its_outermost_span():
    t = trace(0, 40, 900)
    t["spans"] = t["spans"][1:]
    t["spans"][0]["parent_id"] = None
    t["root"] = "h"
    assert templates.step_summary([t])["steps"][0]["path"] == ["handle"]


def test_the_details_show_pinned_references_and_each_dependency_with_its_platform_status():
    app = make_app(FakePlatform())
    s = app.subtask("index", image="search:1", command="/bin/search", port=9000)
    s.task_id, s._address = "t-index", "10.0.0.5:9000"
    app.subtask("cache", image="kv:2", command="/bin/kv", port=6379)          # not started: no status, no address
    app.use("prompt", "system", version=3, id="p1")
    app.use("dataset", "golden", version="1.0.0", id="d1", role="eval set")
    out = templates.overview_html(app, {"t-index": "in_progress"})
    assert "<th" not in out and "<table" not in out
    assert "prompt v3" in out and "dataset v1.0.0 &middot; eval set" in out
    assert 'title="10.0.0.5:9000"' in out and 'title="no address yet"' in out     # where it answers, on hover
    for icon in (templates.ICONS["subtask"], templates.ICONS["prompt"], templates.ICONS["dataset"]):
        assert icon in out
    assert out.count(templates.STATUS_COLOURS["in_progress"]) == 2 and templates.UNKNOWN_COLOUR in out   # dot and word
    assert 'title="running"' in out and 'title="status unknown"' in out


def test_a_stopped_dependency_shows_as_stopped():
    app = make_app(FakePlatform())
    s = app.subtask("index", image="search:1", command="/bin/search", port=9000)
    s.task_id = "t-index"
    out = templates.overview_html(app, {"t-index": "failed"})
    assert templates.STOPPED_COLOUR in out and 'title="failed"' in out


def test_the_summary_compares_scores_with_the_version_before():
    app = make_app(FakePlatform())
    app._version_cfg = {"scores": {"correctness": 0.9, "latency_p95_ms": 15795.0, "recall": 1.0}}
    app.previous_version = {"number": "1.0.4", "scores": {"correctness": 0.8, "latency_p95_ms": 15627.0}}
    out = templates.summary_html(app, [trace(0, 40, 900), trace(1, 40, 900, status="error", feedback={"score": 1})])
    assert "Quality at publish, vs 1.0.4" in out
    assert "0.90" in out and "+0.10" in out and "+168" in out          # recall has nothing to compare with
    assert ">2<" in out and "50% failed" in out and "1 of 1 rated up" in out


def test_the_summary_says_when_there_is_nothing_yet():
    app = make_app(FakePlatform())
    out = templates.summary_html(app, [])
    assert "none yet" in out and "none recorded" in out and "vs" not in out


def test_recent_requests_are_newest_first_escaped_and_tagged():
    a = trace(100, 40, 900)
    a["input"], a["tags"] = {"question": "first"}, ["production"]
    b = trace(200, 40, 900, status="error")
    b["input"], b["tags"] = {"question": "<b>second</b>"}, ["playground"]
    out = templates.requests_html([a, b])
    assert out.index("second") < out.index("first")
    assert "<b>second" not in out and "&lt;b&gt;second" in out
    assert "playground" in out and "production" not in out and "failed" in out
    assert "No requests yet" in templates.requests_html([])


def test_page_has_every_value_the_template_reads():
    app = make_app(FakePlatform())
    app.tracer.traces.return_value, app.tracer.mode = [], "clearml"
    keys = set(templates.page(app))
    read = {c["text"].split(".")[2] for line in templates.service_health()(app) for c in line["contents"]
            if c["type"] == "html"}
    assert keys == {f"App/{k}" for k in read}


def test_the_html_panels_fit_their_content_and_the_details_come_first():
    app = make_app(FakePlatform())

    @app.trace(kind="retriever")
    def lookup(q):
        return q

    @app.tool
    def status(region: str) -> str:
        """Region status."""
        return region

    assert app.steps == {"lookup": "retriever", "status": "tool"}
    lines = templates.service_health()(app)
    first = lines[0]["contents"]
    assert len(first) == 1 and first[0]["type"] == "html" and not first[0]["title"]     # the details line
    html_lines = [line for line in lines if all(c["type"] == "html" for c in line["contents"])]
    assert len(html_lines) == 3 and all("style" not in line for line in html_lines)    # no set height
    assert [len(line["contents"]) for line in html_lines] == [1, 1, 2]     # steps next to the latest requests
    assert "App.steps" not in str(templates.service_health(steps=False)(app))


def test_bars_are_coloured_by_the_spans_recorded_kind():
    out = templates.steps_html([trace(0, 40, 900)])
    assert templates.KIND_COLOURS["retriever"] in out and templates.KIND_COLOURS["llm"] in out


def test_the_details_link_to_the_pages_that_hold_what_they_show():
    app = make_app(FakePlatform())
    app.version = {"kind": "model", "id": "ver-6", "number": "1.0.6"}
    app._version_cfg = {"run": "run-6", "code": {"commit": "1eea98fc"}}
    s = app.subtask("index", image="search:1", command="/bin/search", port=9000)
    s.task_id = "t-index"
    app.use("prompt", "system", version=3, id="p1")
    app.use("dataset", "docs", version="1.0.0", id="d1")
    app.use("dataset", "notes", version="2")                          # no id: nothing to link to
    out = templates.overview_html(app)
    assert 'href="/projects/proj-1/tasks"' in out                     # the app: its project
    assert 'href="/projects/*/models/ver-6"' in out                   # the version
    assert 'href="/projects/*/tasks/run-6/execution"' in out          # the code it was built from: its run
    assert 'href="/projects/*/tasks/run-1"' in out                    # the main task
    assert 'href="/projects/*/models/p1"' in out and 'href="/datasets/simple/*/tasks/d1"' in out
    assert 'href="/projects/*/tasks/t-index/log"' in out
    assert out.count("<a ") == 7 and 'target="_top"' in out


def test_a_service_links_to_its_own_instance_page():
    ref = {"type": "service", "name": "chat-model", "instance_id": "i-1", "app_id": "llama-cpp"}
    assert templates.ref_url(ref) == "/applications/llama-cpp/instances/i-1"
    assert templates.ref_url({"type": "service", "name": "x", "url": "https://elsewhere"}) is None


def test_the_summary_links_live_numbers_to_the_instance_and_scores_to_the_eval():
    app = make_app(FakePlatform())
    app._version_cfg = {"run": "run-6", "scores": {"correctness": 0.9}}
    app.previous_version = {"number": "1.0.5", "scores": {"correctness": 0.9}, "run": "run-5"}
    out = templates.summary_html(app, [trace(0, 40, 900)])
    assert 'href="/projects/*/tasks/run-1/artifacts/other/traces/output"' in out
    assert 'href="/projects/*/tasks/run-1/scalars"' in out
    assert 'href="/projects/*/tasks/run-6/plots"' in out
    assert 'href="/projects/*/compare-tasks;ids=run-6,run-5/scalars/values"' in out
    app.previous_version.pop("run")                                   # nothing to compare with: plain text
    assert "compare-tasks" not in templates.summary_html(app, [])


def test_links_escape_ids():
    assert templates.task_url('x"><script>') == "/projects/*/tasks/x%22%3E%3Cscript%3E"


def test_each_card_names_the_steps_that_recorded_using_it():
    app = make_app(FakePlatform())
    s = app.subtask("index", image="search:1", command="/bin/search", port=9000)
    s.task_id = "t-index"
    app.subtask("cache", image="kv:2", command="/bin/kv", port=6379)
    app.use("prompt", "system", version=3, id="p1")
    app.use("dataset", "golden", version="1.0.0", id="d1")
    out = templates.overview_html(app, {"t-index": "in_progress"}, [trace(0, 40, 900), trace(1, 40, 900)])
    assert "used by lookup" in out                  # subtask:index, recorded on the lookup span
    assert "used by call_model" in out               # prompt:system@3: the version is not part of the match
    assert out.count("used by") == 2                 # cache and golden: no span used them, so nothing is claimed


def test_used_by_skips_the_request_frame_and_lists_each_step_once():
    t = trace(0, 40, 900)
    t["spans"][0]["uses"] = ["subtask:index"]        # the request frame is not a step
    used = templates.used_by([t, trace(1, 40, 900)])
    assert used["subtask:index"] == ["lookup"] and used["prompt:system"] == ["call_model"]
    assert templates.used_by(None) == {}


def test_panel_titles_name_what_they_show():
    app = make_app(FakePlatform())
    titles = [c.get("title") for line in templates.service_health()(app) for c in line["contents"] if c.get("title")]
    assert "Span latency" in titles and "Recent requests" in titles
