"""A prototype of the proposed ClearML `App` layer.

This package is a stand-in for what would be `from clearml import App` in the SDK. It is deliberately thin and only
uses APIs the platform already has:

  * an app is a normal project `<project>/<name>` with system tag `app`: its versions, eval sets and running
    instance all live there, so the project's cost, GPU hours and tokens are the app's
  * every run of the app's script is a version: a task in that project with system tag `app-version`
  * shared services are found by their route; their addresses and a router token are looked up on the platform
  * services only this app uses are subtasks: started by the app's main task, internal, stopped with it
  * `@app.trace` records the decorated functions only; traces go to the run's own task as an artifact
  * prompts live in a registry (clearml_app.prompts): named, numbered versions with aliases; `app.prompt` loads one
  * `app.evaluate` runs an eval set (a ClearML Dataset) through the app with scorers you pass (plain functions) and
    reports scores on the version; `clearml_app.scorers` is an optional library of ready-made ones
  * `app.publish` uploads the code as a tenant-owned app (apps.upload_custom_app) and launches it; what serves it is
    a separate runtime (default `clearml_app_runtime`), never the SDK

The contract (tests/test_contract.py): every part works on its own; the SDK adds to the host process and never takes
it over (no global tracer provider, coexists with any OpenTelemetry setup); where spans go is a setting (clearml,
export, off); data shapes are open; no app shape is built into the core.

Nothing here patches a library or runs at import time. See docs/plans/ai-apps-on-clearml/ in ClearML-HOL for the
design this follows.
"""
from . import prompts, templates
from .app import App, Component
from .evals import scorer
from .subtasks import Subtask
from .trace import current_span


def __getattr__(name):  # AppSpec lives with publish; imported on first use so the core stays light
    if name == "AppSpec":
        from .publish import AppSpec
        return AppSpec
    raise AttributeError(name)


__all__ = ["App", "AppSpec", "Component", "Subtask", "scorer", "current_span", "prompts", "templates"]
