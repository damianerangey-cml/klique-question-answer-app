"""Request tracing on OpenTelemetry.

Every decorated function is an OpenTelemetry span; nothing else is patched. Spans follow the OpenTelemetry GenAI
semantic conventions where they apply (`gen_ai.operation.name`, `gen_ai.usage.input_tokens` / `output_tokens`,
`gen_ai.response.model`, `gen_ai.tool.name`); the app's own fields use the `clearml.app.*` namespace.

The SDK adds to the host process and never takes it over:

  * it never sets the process-wide tracer provider. If the process already has an OpenTelemetry SDK provider, the
    app's span processor joins it (spans from other instrumentation in the same request land in the same trace, and
    the host's own exporters see the app's spans). Otherwise the app uses a private provider, so a provider the host
    sets up later still becomes the global one.
  * a trace is complete when its last open span ends, whatever its parent is (a span from another provider, a remote
    parent, or none).

Where spans go is a setting (`App.create(tracing=...)` or CLEARML_APP_TRACING):

  * `clearml` (default) - each trace is kept as one record on the run's own task (artifact `traces`, JSON lines,
    newest last, capped) with latency and token scalars, and served by a published app at /traces
  * `export`  - spans are produced and kept in memory for this process (evaluate and /traces still work) but nothing
    is written to ClearML; send them anywhere with OpenTelemetry (the host's provider, or OTEL_EXPORTER_OTLP_ENDPOINT)
  * `off`     - no spans: the decorators return the function unchanged

With a private provider, OTEL_EXPORTER_OTLP_ENDPOINT sends every span to that collector (needs
opentelemetry-exporter-otlp-proto-http); a joined provider exports with whatever the host configured. Writing happens
on a background thread; if it fails, the app is unaffected.
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import json
import os
import tempfile
import threading
import time
from typing import Any, Callable, Iterator

from opentelemetry import trace as otel
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.trace import Status, StatusCode

MAX_BYTES = 4096        # inputs and outputs are truncated to this many characters each
KEEP_TRACES = 500       # the artifact keeps the newest traces
FLUSH_SECONDS = 20
MODES = ("clearml", "export", "off")

# app attributes (OpenTelemetry custom namespace)
KIND = "clearml.app.kind"            # chain | retriever | llm | embed | tool | custom
INPUT = "clearml.app.input"
OUTPUT = "clearml.app.output"
TAGS = "clearml.app.tags"            # on the root span: where the request came from (production, playground, eval...)
APP = "clearml.app.name"
USES = "clearml.app.uses"            # what a span touched: "<type>:<name>[@<version>]", resolved on the version's uses
# OpenTelemetry GenAI semantic conventions
OPERATION = "gen_ai.operation.name"
TOKENS_IN = "gen_ai.usage.input_tokens"
TOKENS_OUT = "gen_ai.usage.output_tokens"
MODEL = "gen_ai.response.model"
TOOL_NAME = "gen_ai.tool.name"
GEN_AI_OPERATION = {"llm": "chat", "embed": "embeddings", "tool": "execute_tool"}
KIND_OF_OPERATION = {"chat": "llm", "text_completion": "llm", "embeddings": "embed", "execute_tool": "tool"}

_tags: contextvars.ContextVar[tuple] = contextvars.ContextVar("clearml_app_tags", default=())


def _short(value: Any) -> str:
    try:
        text = value if isinstance(value, str) else json.dumps(value, default=str)
    except Exception:  # noqa: BLE001
        text = repr(value)
    return text if len(text) <= MAX_BYTES else text[:MAX_BYTES] + "…"


class SpanHandle:
    """What `current_span()` returns: add attributes to the span of the decorated function that is running."""

    def __init__(self, span: otel.Span):
        self.span = span

    def set(self, **attributes: Any) -> None:
        """Attributes, e.g. hits=3. Numbers show up on the app's page as custom measures."""
        for k, v in attributes.items():
            if v is not None:
                self.span.set_attribute(k, v if isinstance(v, (str, bool, int, float)) else _short(v))

    def usage(self, response: dict) -> None:
        """Token use from an OpenAI-style response body (its `usage` and `model`), as GenAI attributes."""
        u = (response or {}).get("usage") or {}
        self.set(**{TOKENS_IN: u.get("prompt_tokens"), TOKENS_OUT: u.get("completion_tokens"),
                    MODEL: (response or {}).get("model")})


def current_span() -> SpanHandle:
    return SpanHandle(otel.get_current_span())


def ref_key(type_: str, name: str, version: Any = None) -> str:
    return f"{type_}:{name}" + (f"@{version}" if version not in (None, "") else "")


def mark_use(ref: str) -> None:
    """Note on the running span that it used `ref` (a prompt formatted, a service's address taken...). Outside a
    recording span it does nothing."""
    span = otel.get_current_span()
    if not span.is_recording():
        return
    seen = tuple((getattr(span, "attributes", None) or {}).get(USES) or ())
    if ref not in seen:
        span.set_attribute(USES, seen + (ref,))


def _record(span: ReadableSpan) -> dict:
    """An OpenTelemetry span as the app's trace record keeps it."""
    a = dict(span.attributes or {})
    kind = a.pop(KIND, None) or KIND_OF_OPERATION.get(str(a.get(OPERATION, "")), "custom")
    error = None
    if span.status.status_code == StatusCode.ERROR:
        error = span.status.description or next(
            (f"{e.attributes.get('exception.type')}: {e.attributes.get('exception.message')}" for e in span.events
             if e.name == "exception"), "error")

    def load(v):
        try:
            return json.loads(v) if isinstance(v, str) else v
        except ValueError:
            return v

    return {
        "trace_id": format(span.context.trace_id, "032x"), "span_id": format(span.context.span_id, "016x"),
        "parent_id": format(span.parent.span_id, "016x") if span.parent else None, "name": span.name, "kind": kind,
        "start": span.start_time / 1e9, "duration_ms": round((span.end_time - span.start_time) / 1e6, 1),
        "status": "error" if error else "ok", "error": error,
        "inputs": load(a.pop(INPUT, None)), "outputs": load(a.pop(OUTPUT, None)), "uses": list(a.pop(USES, None) or []),
        "attributes": {k: v for k, v in a.items() if k not in (TAGS, APP)},
    }


class _Collector(SpanProcessor):
    """Gathers finished spans by trace; when a request's root span ends, hands the whole trace to the Tracer."""

    def __init__(self, on_trace: Callable[[list[ReadableSpan]], None]):
        self.on_trace = on_trace
        self.done: dict[int, list[ReadableSpan]] = {}   # trace id -> its ended spans
        self.running: dict[int, int] = {}               # trace id -> spans started and not yet ended
        self.lock = threading.Lock()

    def on_start(self, span, parent_context=None) -> None:
        # the request's tags go on the first span that starts inside them: the root, or the app's request span
        # under another instrumentation's server span
        if _tags.get() and (span.parent is None or (span.attributes or {}).get(KIND) == "request"):
            span.set_attribute(TAGS, list(_tags.get()))
        with self.lock:
            tid = span.context.trace_id
            self.running[tid] = self.running.get(tid, 0) + 1

    def on_end(self, span: ReadableSpan) -> None:
        # complete when the last span this processor saw start has ended - whatever the outermost span's parent is
        with self.lock:
            tid = span.context.trace_id
            self.done.setdefault(tid, []).append(span)
            self.running[tid] = self.running.get(tid, 1) - 1
            if self.running[tid] > 0:
                return
            del self.running[tid]
            spans = self.done.pop(tid)
        self.on_trace(spans)

    def shutdown(self) -> None:
        pass

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


_private: TracerProvider | None = None


def _provider() -> tuple[TracerProvider, bool]:
    """(the provider to use, whether it is the host's). The host's OpenTelemetry SDK provider if the process has
    one; otherwise one private provider, shared by the process's apps and never made global."""
    global _private
    current = otel.get_tracer_provider()
    if isinstance(current, TracerProvider):
        return current, True
    if _private is None:
        _private = TracerProvider()
        if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
                from opentelemetry.sdk.trace.export import BatchSpanProcessor
                _private.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
            except ImportError:
                print("clearml_app: OTEL_EXPORTER_OTLP_ENDPOINT is set but opentelemetry-exporter-otlp-proto-http "
                      "is not installed; spans are not exported", flush=True)
    return _private, False


def tracing_mode(value: str | None = None) -> str:
    mode = (value or os.environ.get("CLEARML_APP_TRACING") or "clearml").strip().lower()
    if mode not in MODES:
        raise ValueError(f"tracing must be one of {', '.join(MODES)} (got {mode!r})")
    return mode


class Tracer:
    """Turns OpenTelemetry spans into the app's trace records and writes them to a task."""

    def __init__(self, task: Any, app_name: str, mode: str | None = None):
        self.task, self.app_name = task, app_name
        self.mode = tracing_mode(mode)
        self._done: list[dict] = []
        self._new = 0
        self._lock = threading.Lock()
        self._iteration = 0
        self._stop = threading.Event()
        self.otel = None
        if self.mode == "off":
            return
        provider, self.joined = _provider()
        self.otel = provider.get_tracer("clearml_app")
        provider.add_span_processor(_Collector(self._keep))
        if self.mode == "clearml":
            self._path = os.path.join(tempfile.mkdtemp(prefix="clearml-app-traces-"), "traces.jsonl")
            threading.Thread(target=self._loop, daemon=True).start()

    # --- recording -----------------------------------------------------------------------------------------------
    def wrap(self, fn: Callable, name: str | None, kind: str) -> Callable:
        if self.otel is None:
            return fn
        label = name or fn.__name__

        @functools.wraps(fn)
        def run(*args, **kwargs):
            attributes = {KIND: kind, APP: self.app_name}
            if kind in GEN_AI_OPERATION:
                attributes[OPERATION] = GEN_AI_OPERATION[kind]
            if kind == "tool":
                attributes[TOOL_NAME] = label
            with self.otel.start_as_current_span(label, attributes=attributes, record_exception=True,
                                                 set_status_on_exception=True) as span:
                try:
                    bound = inspect.signature(fn).bind_partial(*args, **kwargs).arguments
                    span.set_attribute(INPUT, _short({k: v for k, v in bound.items() if k != "self"}))
                except (TypeError, ValueError):
                    span.set_attribute(INPUT, _short({"args": args, "kwargs": kwargs}))
                out = fn(*args, **kwargs)
                span.set_attribute(OUTPUT, _short(out))
                return out

        return run

    @contextlib.contextmanager
    def request(self, name: str, tags: tuple[str, ...] = (), inputs: Any = None) -> Iterator[str]:
        """A request's root span (the runner and evaluate open one per call); yields its trace id (None when
        tracing is off)."""
        if self.otel is None:
            yield None
            return
        token = _tags.set(tuple(_tags.get()) + tuple(tags))
        try:
            with self.otel.start_as_current_span(name, attributes={KIND: "request", APP: self.app_name},
                                                 record_exception=True, set_status_on_exception=True) as span:
                if inputs is not None:
                    span.set_attribute(INPUT, _short(inputs))
                yield format(span.get_span_context().trace_id, "032x")
        finally:
            _tags.reset(token)

    def _keep(self, spans: list[ReadableSpan]) -> None:
        # Another instrumentation may wrap the app's work (a web framework's server span, e.g. `POST /invoke`): the
        # trace is kept only when it holds the app's own spans, and its tags, input and output come from the app's
        # outermost span - the runner's or evaluate's `request` span, else the outermost decorated call.
        own = [s for s in spans if (s.attributes or {}).get(APP) == self.app_name]
        if not own:
            return  # health checks, page loads, other routes: not requests to the app
        by_id = {s.context.span_id: s for s in spans}

        def depth(s: ReadableSpan) -> int:
            d = 0
            while s.parent is not None and s.parent.span_id in by_id:
                s, d = by_id[s.parent.span_id], d + 1
            return d

        root = min(own, key=lambda s: ((s.attributes or {}).get(KIND) != "request", depth(s)))
        records = sorted((_record(s) for s in spans), key=lambda r: r["start"])
        top = next(r for r in records if r["span_id"] == format(root.context.span_id, "016x"))
        tokens_in = sum(int(r["attributes"].get(TOKENS_IN) or 0) for r in records)
        tokens_out = sum(int(r["attributes"].get(TOKENS_OUT) or 0) for r in records)
        trace = {
            "trace_id": top["trace_id"], "root": top["span_id"], "app": self.app_name, "start": top["start"],
            "duration_ms": top["duration_ms"], "status": "error" if any(r["status"] != "ok" for r in records) else "ok",
            "tags": list((root.attributes or {}).get(TAGS) or []), "tokens_in": tokens_in, "tokens_out": tokens_out,
            "input": top["inputs"], "output": self._output(top, records), "feedback": None, "spans": records,
        }
        with self._lock:
            self._done = (self._done + [trace])[-KEEP_TRACES:]
            self._new += 1

    @staticmethod
    def _output(top: dict, records: list[dict]) -> Any:
        """The request's output: the root's own, else that of the outermost step under it that recorded one (a
        request span wraps the entrypoint; the entrypoint's step holds what it returned)."""
        if top["outputs"] is not None:
            return top["outputs"]
        children = {}
        for r in records:
            children.setdefault(r["parent_id"], []).append(r)
        level = children.get(top["span_id"], [])
        while level:
            found = next((r["outputs"] for r in level if r["outputs"] is not None), None)
            if found is not None:
                return found
            level = [c for r in level for c in children.get(r["span_id"], [])]
        return None

    def trace(self, trace_id: str) -> dict | None:
        with self._lock:
            return next((t for t in reversed(self._done) if t["trace_id"] == trace_id), None)

    def feedback(self, trace_id: str, score: int, comment: str | None = None) -> bool:
        with self._lock:
            for t in reversed(self._done):
                if t["trace_id"] == trace_id:
                    t["feedback"] = {"score": score, "comment": comment, "at": time.time()}
                    self._new += 1
                    return True
        return False

    def traces(self) -> list[dict]:
        with self._lock:
            return list(self._done)

    # --- writing -------------------------------------------------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop.wait(FLUSH_SECONDS):
            self.flush()

    def flush(self, wait: bool = False) -> None:
        if self.mode != "clearml":
            return
        with self._lock:
            if not self._new:
                return
            batch, fresh = list(self._done), self._done[-self._new:]
            self._new = 0
        try:
            with open(self._path, "w") as f:
                for t in batch:
                    f.write(json.dumps(t, default=str) + "\n")
            self.task.upload_artifact("traces", artifact_object=self._path, wait_on_upload=wait,
                                      metadata={"traces": len(batch), "format": "jsonl", "app": self.app_name,
                                                "source": "opentelemetry"})
            log = self.task.get_logger()
            lat = sorted(t["duration_ms"] for t in fresh)
            self._iteration += 1
            log.report_scalar("requests", "count", value=len(fresh), iteration=self._iteration)
            log.report_scalar("latency_ms", "p50", value=lat[len(lat) // 2], iteration=self._iteration)
            log.report_scalar("latency_ms", "p95", value=lat[min(len(lat) - 1, int(len(lat) * 0.95))],
                              iteration=self._iteration)
            log.report_scalar("tokens", "per_request",
                              value=sum(t["tokens_in"] + t["tokens_out"] for t in fresh) / len(fresh),
                              iteration=self._iteration)
            log.report_scalar("errors", "rate", value=sum(t["status"] != "ok" for t in fresh) / len(fresh),
                              iteration=self._iteration)
        except Exception as e:  # noqa: BLE001 - tracing must never break the app
            print(f"clearml_app: could not write traces: {e}", flush=True)

    def close(self) -> None:
        self._stop.set()
        self.flush(wait=True)


class tagged:
    """`with tagged("my-tag"):` adds a tag to the requests started inside the block (production, playground, eval
    and any of the app's own); it lands on the request's root span as `clearml.app.tags`."""

    def __init__(self, *tags: str):
        self.tags = tags

    def __enter__(self):
        self._token = _tags.set(tuple(_tags.get()) + self.tags)

    def __exit__(self, *exc):
        _tags.reset(self._token)
