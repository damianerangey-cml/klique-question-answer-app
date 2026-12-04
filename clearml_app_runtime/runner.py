"""The default runtime's server (clearml_app_runtime). Shipped with the app by `App.publish`; runs on the platform,
never in the developer's process.

Imports the app's module (whose `App.create` loads the published version, because CLEARML_APP_VERSION is set) and
serves its entrypoint:

  POST /invoke     the entrypoint's keyword arguments as JSON -> its result, plus `trace_id`
                   (header X-App-Tag: playground marks the trace as a playground run)
  POST /feedback   {"trace_id", "score": 1 | -1, "comment"} -> attached to the trace
  GET  /traces     the newest traces this instance recorded
  GET  /health     200 once the app is loaded
  GET  /           the app's page, if it published one
"""
import importlib
import os
import sys

from clearml import Task

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
settings = dict(line.split("=", 1) for line in open(os.path.join(HERE, "clearml_app.env")).read().splitlines() if "=" in line)

task = Task.init()  # the instance the platform launched
os.environ["CLEARML_APP_VERSION"] = (task.get_parameters_as_dict().get("Args") or {}).get("version") \
    or os.environ.get("ARGS_VERSION", "")
module = importlib.import_module(settings["ENTRY_MODULE"])
entry = getattr(module, settings["ENTRY_NAME"])
app = next(v for v in vars(module).values() if type(v).__name__ == "App")
app.overview()  # now that the module has declared what it uses (services, prompts, data)


def _write_steps():
    """`App/steps`: where a request's time goes, from the traces this instance recorded (templates.steps_html)."""
    from clearml_app.templates import steps_html
    try:
        task.update_parameters({"App/steps": steps_html(app.tracer.traces(), app.tracer.mode)})
    except Exception as e:  # noqa: BLE001 - the page is a convenience; serving goes on
        print(f"clearml_app: could not update the steps: {e}", flush=True)


_write_steps()

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402

api = FastAPI(title=app.name)

# Request metrics as scalars on the instance (`requests`: latency_p50_ms, latency_p95_ms, per_minute, errors), once a
# minute. A stand-in: the platform's plan is a proxy in the agent that reports these for any task serving HTTP; once it
# exists the runtime stops doing this, and the dashboard and the instance table read the same metrics from there.
import threading  # noqa: E402
import time  # noqa: E402

_window: list = []
_window_lock = threading.Lock()
_rated = threading.Event()   # feedback arrived: the steps' rated count changed


def _report_requests():
    logger, minute = task.get_logger(), 0
    while True:
        time.sleep(60)
        with _window_lock:
            done, _window[:] = list(_window), []
        if done or _rated.is_set():
            _rated.clear()
            _write_steps()   # new traces, or new ratings on them
        lat = sorted(ms for ms, _ in done)
        pick = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))]  # noqa: E731
        values = [("per_minute", float(len(done))), ("errors", float(sum(1 for _, err in done if err)))]
        if lat:   # a quiet minute has no latency: report nothing rather than 0, so the latest value stays real
            values += [("latency_p50_ms", pick(0.5)), ("latency_p95_ms", pick(0.95))]
        for series, value in values:
            logger.report_scalar(title="requests", series=series, value=value, iteration=minute)
        minute += 1


threading.Thread(target=_report_requests, daemon=True, name="request-metrics").start()


@api.middleware("http")
async def _measure(request, call_next):
    if request.url.path != "/invoke":
        return await call_next(request)
    start = time.perf_counter()
    response = await call_next(request)
    with _window_lock:
        _window.append(((time.perf_counter() - start) * 1000.0, response.status_code >= 400))
    return response


@api.get("/health")
def health():
    return {"ok": True, "app": app.name, "version": app.version_number, "version_id": (app.version or {}).get("id"), "identity": app.identity.get("name")}


@api.post("/invoke")
async def invoke(request: Request):  # noqa: C901
    body = await request.json()
    tag = request.headers.get("x-app-tag") or "production"
    trace_id = None
    try:
        # one OpenTelemetry root span per request; the app's own spans nest under it
        with app.tracer.request("invoke", tags=(tag,), inputs=body) as trace_id:
            out = entry(**body)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"{type(e).__name__}: {e}", "trace_id": trace_id}, 500)
    result = out if isinstance(out, dict) else {"result": out}
    return {**result, "trace_id": trace_id}


@api.post("/feedback")
async def feedback(request: Request):
    body = await request.json()
    ok = app.tracer.feedback(body.get("trace_id", ""), int(body.get("score", 0)), body.get("comment"))
    if ok:
        _rated.set()
    return JSONResponse({"ok": ok}, 200 if ok else 404)


@api.get("/traces")
def traces(limit: int = 50):
    return {"traces": app.tracer.traces()[-limit:]}


@api.get("/", response_class=HTMLResponse)
def page():
    name = settings.get("PAGE")
    if name and os.path.exists(os.path.join(HERE, name)):
        return open(os.path.join(HERE, name)).read()
    return f"<h1>{app.name}</h1><p>POST /invoke</p>"


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(api, host="0.0.0.0", port=8080)
