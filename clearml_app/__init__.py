"""A prototype of the proposed ClearML `App` layer.

This package is a stand-in for what would be `from clearml import App` in the SDK. It is deliberately thin and only
uses APIs the platform already has:

  * an app is a normal project `<project>/<name>` with system tag `app`: its versions, eval sets and running
    instance all live there, so the project's cost, GPU hours and tokens are the app's
  * every run of the app's script is a version: a task in that project with system tag `app-version`
  * components are declared by name; their addresses and a router token are looked up on the platform
  * `@app.trace` records the decorated functions only; traces go to the run's own task as an artifact
  * prompts live in a registry (clearml_app.prompts): named, numbered versions with aliases; `app.prompt` loads one
  * `app.evaluate` runs an eval set (a ClearML Dataset) through the app and reports scores on the version
  * `app.publish` uploads the code as a tenant-owned app (apps.upload_custom_app) and launches it

Nothing here patches a library or runs at import time. See docs/plans/ai-apps-on-clearml/ in ClearML-HOL for the
design this follows.
"""
from . import prompts
from .app import App, Component
from .evals import scorer
from .trace import current_span

__all__ = ["App", "Component", "scorer", "current_span", "prompts"]
