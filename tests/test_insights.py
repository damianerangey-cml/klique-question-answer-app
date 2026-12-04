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
    assert "prompt system v3" in out and "dataset golden v1.0.0 &middot; eval set" in out
    assert "subtask &middot; search:1 &middot; 10.0.0.5:9000" in out and "no address yet" in out
    assert out.count(templates.STATUS_COLOURS["in_progress"]) == 1 and templates.UNKNOWN_COLOUR in out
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
