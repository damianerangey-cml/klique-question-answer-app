"""The default runtime for published apps: serves an app's entrypoint over HTTP (FastAPI) on the platform.

Kept apart from the SDK on purpose: `clearml_app` registers, traces, evaluates and publishes; it never serves. A
runtime is any module with these names, chosen at publish time (`app.publish(..., runtime="my_runtime")`):

  ENTRY_POINT    the file the platform runs (one of `files()`)
  REQUIREMENTS   pip packages the runtime needs, on top of the SDK's and the app's
  PORT           the port it listens on
  HEALTH_PATH    a path that answers 2xx once the app is loaded
  files()        [(file name, bytes)] to ship with the app

The runtime reads `clearml_app.env` (ENTRY_MODULE, ENTRY_NAME, PAGE), written by publish, and is started with
CLEARML_APP_VERSION / Args.version set, so the app's `App.create` loads the published version.
"""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))

ENTRY_POINT = "clearml_app_runner.py"
REQUIREMENTS = ["fastapi", "uvicorn"]
PORT = 8080
HEALTH_PATH = "/health"


def files() -> list[tuple[str, bytes]]:
    with open(os.path.join(HERE, "runner.py"), "rb") as f:
        return [(ENTRY_POINT, f.read())]
