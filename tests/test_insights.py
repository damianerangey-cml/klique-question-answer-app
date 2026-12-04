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


def test_the_overview_reads_as_sentences_with_no_header_row():
    app = make_app(FakePlatform())
    app.subtask("index", image="search:1", command="/bin/search", port=9000)
    app.use("prompt", "system", version=3, id="p1")
    out = templates.overview_html(app)
    assert "<th" not in out and "<table" not in out
    assert "prompt system v3" in out and "<div>index<span" in out and "runs search:1 and is starting" in out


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
    assert len(html_lines) == 2 and all("style" not in line for line in html_lines)    # no set height
    assert "App.steps" not in str(templates.service_health(steps=False)(app))


def test_bars_are_coloured_by_the_spans_recorded_kind():
    out = templates.steps_html([trace(0, 40, 900)])
    assert templates.KIND_COLOURS["retriever"] in out and templates.KIND_COLOURS["llm"] in out
