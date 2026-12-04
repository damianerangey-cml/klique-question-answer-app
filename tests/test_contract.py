"""The SDK's contract with the process it runs in and the apps built on it - tested without a ClearML server.

  1. every part works on its own (the core imports no runtime, no scorers, no web framework)
  2. it adds to the host process, never takes it over (no global tracer provider; coexists with any OpenTelemetry
     setup, before or after; a trace completes under any parent)
  3. where spans go is a setting: clearml, export, off
  4. data shapes are open (references of any type; scorers are plain functions; no default scorers)
  5. no app shape in the core (publish serves through a runtime that meets a contract)
"""
from __future__ import annotations

import subprocess
import sys
import types
from unittest import mock

import pytest
from opentelemetry import trace as otel
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.util._once import Once

from clearml_app import trace as T


@pytest.fixture(autouse=True)
def fresh_otel(monkeypatch):
    """Each test starts in a process with no tracer provider set."""
    monkeypatch.setattr(otel, "_TRACER_PROVIDER_SET_ONCE", Once())
    monkeypatch.setattr(otel, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(T, "_private", None)
    monkeypatch.delenv("CLEARML_APP_TRACING", raising=False)
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    yield


def host_provider() -> tuple[TracerProvider, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def tracer(mode: str | None = None) -> T.Tracer:
    return T.Tracer(mock.MagicMock(), "demo", mode)


def run_request(t: T.Tracer) -> str:
    step = t.wrap(lambda x: x * 2, "step", "tool")
    with t.request("r", tags=("dev",), inputs={"x": 1}) as trace_id:
        step(2)
    return trace_id


# --- 2. adds to the host, never takes it over ------------------------------------------------------------------

def test_never_sets_the_global_provider():
    tracer()
    assert not isinstance(otel.get_tracer_provider(), TracerProvider)


def test_a_host_provider_set_later_still_becomes_global():
    t = tracer()
    provider, exporter = host_provider()
    otel.set_tracer_provider(provider)
    assert otel.get_tracer_provider() is provider
    assert t.trace(run_request(t))  # the app still records its own traces


def test_joins_a_host_provider_set_before():
    provider, exporter = host_provider()
    otel.set_tracer_provider(provider)
    t = tracer()
    trace_id = run_request(t)
    assert t.joined
    assert {s.name for s in exporter.get_finished_spans()} == {"r", "step"}  # the host's exporter sees the app
    assert [s["name"] for s in t.trace(trace_id)["spans"]] == ["r", "step"]


def test_a_trace_completes_under_a_parent_from_another_provider():
    other, _ = host_provider()  # not global: e.g. a web framework's own provider
    t = tracer()
    with other.get_tracer("host").start_as_current_span("POST /invoke"):
        trace_id = run_request(t)
        assert t.trace(trace_id) is not None  # complete before the foreign parent ends


def test_host_spans_in_the_same_request_land_in_the_same_trace():
    provider, _ = host_provider()
    otel.set_tracer_provider(provider)
    t = tracer()
    with provider.get_tracer("host").start_as_current_span("POST /invoke"):
        trace_id = run_request(t)
        assert t.trace(trace_id) is None  # not complete while the host's span is open
    names = [s["name"] for s in t.trace(trace_id)["spans"]]
    assert names == ["POST /invoke", "r", "step"]


def test_traces_without_the_apps_own_spans_are_not_kept():
    provider, _ = host_provider()
    otel.set_tracer_provider(provider)
    t = tracer()
    with provider.get_tracer("host").start_as_current_span("GET /health"):
        pass
    assert t.traces() == []


# --- 3. where spans go is a setting -----------------------------------------------------------------------------

def test_off_returns_the_function_unchanged_and_records_nothing():
    t = tracer("off")

    def f(x):
        return x

    assert t.wrap(f, None, "chain") is f
    with t.request("r") as trace_id:
        assert trace_id is None
    t.flush(wait=True)
    t.task.upload_artifact.assert_not_called()


def test_export_keeps_traces_in_memory_and_writes_nothing_to_clearml():
    t = tracer("export")
    assert t.trace(run_request(t))
    t.flush(wait=True)
    t.task.upload_artifact.assert_not_called()


def test_clearml_writes_traces_to_the_task():
    t = tracer("clearml")
    run_request(t)
    t.flush(wait=True)
    t.task.upload_artifact.assert_called_once()


def test_mode_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("CLEARML_APP_TRACING", "off")
    assert tracer().otel is None


def test_an_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        tracer("sometimes")


# --- 4. open data shapes ----------------------------------------------------------------------------------------

def test_a_step_records_any_type_of_reference():
    t = tracer()
    step = t.wrap(lambda: T.mark_use(T.ref_key("feature-store", "customers", 7)), "step", "custom")
    with t.request("r") as trace_id:
        step()
    spans = {s["name"]: s for s in t.trace(trace_id)["spans"]}
    assert spans["step"]["uses"] == ["feature-store:customers@7"]


def test_app_use_records_any_type():
    from clearml_app.app import App
    app = App.__new__(App)
    app.uses, app.deployed = {}, True
    ref = app.use("feature-store", "customers", version=7, id="fs1", owner="data team")
    assert ref == {"type": "feature-store", "name": "customers", "version": "7", "id": "fs1", "owner": "data team"}
    assert list(app.uses) == ["feature-store:customers"]


def test_unknown_scorer_names_are_refused():
    from clearml_app.evals import run_eval
    app = mock.MagicMock()
    with mock.patch("clearml_app.evals.Dataset"), mock.patch("builtins.open", mock.mock_open(read_data="")):
        with pytest.raises(ValueError, match="unknown scorer"):
            run_eval(app, lambda: None, "golden", ["no-such-scorer"], None)


# --- 1 and 5. independent parts; no app shape in the core -------------------------------------------------------

def _fresh_import(code: str) -> str:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()


def test_the_core_imports_no_runtime_no_web_framework_and_no_scorers():
    out = _fresh_import(
        "import sys, clearml_app\n"
        "from clearml_app.evals import _SCORERS\n"
        "print(sorted(m for m in ('fastapi', 'uvicorn', 'clearml_app_runtime', 'clearml_app.scorers') if m in sys.modules),"
        " sorted(_SCORERS))")
    assert out == "[] []"


def test_ready_made_scorers_register_only_when_imported():
    out = _fresh_import("import clearml_app.scorers\nfrom clearml_app.evals import _SCORERS\nprint(sorted(_SCORERS))")
    assert out == "['correctness', 'groundedness', 'retrieval_recall']"


def test_ready_made_scorers_accept_any_output_shape():
    from clearml_app.scorers import retrieval_recall
    trace = {"spans": [{"kind": "retriever", "outputs": [{"title": "Reset your password"}]}]}
    row = {"expected_sources": ["reset your password"]}
    for output in ("text", {"any": "dict"}, [1, 2], None):
        assert retrieval_recall(row, output, trace, None) is True
    assert retrieval_recall({}, "x", trace, None) is None


def test_publish_uses_any_module_that_meets_the_runtime_contract():
    from clearml_app.publish import PlatformError, load_runtime
    assert load_runtime(None).__name__ == "clearml_app_runtime"
    custom = types.ModuleType("my_runtime")
    custom.ENTRY_POINT, custom.REQUIREMENTS, custom.PORT, custom.HEALTH_PATH = "serve.py", [], 9000, "/ok"
    custom.files = lambda: [("serve.py", b"")]
    assert load_runtime(custom) is custom
    with pytest.raises(PlatformError, match="does not provide"):
        load_runtime(types.ModuleType("half_a_runtime"))


def test_a_request_output_comes_from_the_entrypoint_step_when_the_request_span_has_none():
    t = tracer()
    entry = t.wrap(lambda q: {"answer": q.upper()}, "answer", "chain")
    with t.request("eval", inputs={"q": "hi"}) as trace_id:
        entry("hi")
    assert t.trace(trace_id)["output"] == {"answer": "HI"}
