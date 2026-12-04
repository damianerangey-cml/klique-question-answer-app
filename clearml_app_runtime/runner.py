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

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402

api = FastAPI(title=app.name)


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
