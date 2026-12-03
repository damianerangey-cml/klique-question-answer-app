"""Request tracing for decorated functions only.

A trace is one request: a root span (the outermost decorated call) and the spans nested under it. Spans are kept in
memory and written to the run's own task as the artifact `traces` (JSON lines, newest last, capped), plus latency and
token scalars. Writing happens on a background thread; if it fails, the decorated function is unaffected.
"""
from __future__ import annotations

import contextvars
import functools
import inspect
import json
import os
import tempfile
import threading
import time
import uuid
from typing import Any, Callable

_current: contextvars.ContextVar["Span | None"] = contextvars.ContextVar("clearml_app_span", default=None)
_tags: contextvars.ContextVar[tuple] = contextvars.ContextVar("clearml_app_tags", default=())

MAX_BYTES = 4096        # inputs and outputs are truncated to this many characters each
KEEP_TRACES = 500       # the artifact keeps the newest traces
FLUSH_SECONDS = 20


def _short(value: Any) -> Any:
    try:
        text = value if isinstance(value, str) else json.dumps(value, default=str)
    except Exception:  # noqa: BLE001
        text = repr(value)
    return text if len(text) <= MAX_BYTES else text[:MAX_BYTES] + "…"


class Span:
    def __init__(self, name: str, kind: str, trace_id: str, parent: "Span | None"):
        self.name, self.kind = name, kind
        self.trace_id, self.span_id = trace_id, uuid.uuid4().hex[:16]
        self.parent_id = parent.span_id if parent else None
        self.start = time.time()
        self.duration_ms = 0.0
        self.status, self.error = "ok", None
        self.inputs: Any = None
        self.outputs: Any = None
        self.attributes: dict[str, Any] = {}

    def set(self, **attributes: Any) -> None:
        """Add attributes to the span, e.g. tokens_in=, tokens_out=, model=, hits="""
        self.attributes.update(attributes)

    def usage(self, response: dict) -> None:
        """Record token use from an OpenAI-style response body (its `usage` and `model`)."""
        u = (response or {}).get("usage") or {}
        self.set(tokens_in=u.get("prompt_tokens"), tokens_out=u.get("completion_tokens"),
                 model=(response or {}).get("model"))

    def as_dict(self) -> dict:
        return {"trace_id": self.trace_id, "span_id": self.span_id, "parent_id": self.parent_id, "name": self.name,
                "kind": self.kind, "start": self.start, "duration_ms": round(self.duration_ms, 1),
                "status": self.status, "error": self.error, "inputs": self.inputs, "outputs": self.outputs,
                "attributes": self.attributes}


def current_span() -> Span | None:
    """The span of the decorated function that is running, to add attributes to it."""
    return _current.get()


class Tracer:
    """Collects finished traces and writes them to a task."""

    def __init__(self, task: Any, app_name: str):
        self.task, self.app_name = task, app_name
        self._open: dict[str, list[Span]] = {}
        self._done: list[dict] = []
        self._new = 0
        self._lock = threading.Lock()
        self._path = os.path.join(tempfile.mkdtemp(prefix="clearml-app-traces-"), "traces.jsonl")
        self._iteration = 0
        self._stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    # --- recording -----------------------------------------------------------------------------------------------
    def wrap(self, fn: Callable, name: str | None, kind: str) -> Callable:
        label = name or fn.__name__

        @functools.wraps(fn)
        def run(*args, **kwargs):
            parent = _current.get()
            span = Span(label, kind, parent.trace_id if parent else uuid.uuid4().hex, parent)
            try:
                bound = inspect.signature(fn).bind_partial(*args, **kwargs).arguments
                span.inputs = {k: _short(v) for k, v in bound.items() if k != "self"}
            except (TypeError, ValueError):
                span.inputs = {"args": _short(args), "kwargs": _short(kwargs)}
            token = _current.set(span)
            t0 = time.perf_counter()
            try:
                out = fn(*args, **kwargs)
                span.outputs = _short(out)
                return out
            except Exception as e:
                span.status, span.error = "error", f"{type(e).__name__}: {e}"
                raise
            finally:
                span.duration_ms = (time.perf_counter() - t0) * 1000
                _current.reset(token)
                self._finish(span, root=parent is None)

        return run

    def _finish(self, span: Span, root: bool) -> None:
        with self._lock:
            self._open.setdefault(span.trace_id, []).append(span)
            if not root:
                return
            spans = self._open.pop(span.trace_id)
            tokens_in = sum(s.attributes.get("tokens_in") or 0 for s in spans)
            tokens_out = sum(s.attributes.get("tokens_out") or 0 for s in spans)
            self._done.append({
                "trace_id": span.trace_id, "app": self.app_name, "start": span.start,
                "duration_ms": round(span.duration_ms, 1), "status": span.status if all(
                    s.status == "ok" for s in spans) else "error",
                "tags": list(_tags.get()), "tokens_in": tokens_in, "tokens_out": tokens_out,
                "input": span.inputs, "output": span.outputs, "feedback": None,
                "spans": [s.as_dict() for s in sorted(spans, key=lambda s: s.start)],
            })
            self._done = self._done[-KEEP_TRACES:]
            self._new += 1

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
                                      metadata={"traces": len(batch), "format": "jsonl", "app": self.app_name})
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
    """`with tagged("eval"):` marks the traces started inside the block (production, playground, eval)."""

    def __init__(self, *tags: str):
        self.tags = tags

    def __enter__(self):
        self._token = _tags.set(tuple(_tags.get()) + self.tags)

    def __exit__(self, *exc):
        _tags.reset(self._token)
