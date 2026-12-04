"""Runs inside a subtask's container (see clearml_app.subtasks). Never imported by the SDK.

Starts the subtask's command, waits until its port answers, publishes the pod's private address on this task's runtime
properties (the main task reads it there), and keeps running while the command runs and the parent task is alive.
"""
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time

from clearml import Task
from clearml.utilities.networking import get_private_ip

task = Task.init()   # the subtask the agent is running
params = (task.get_parameters_as_dict().get("Subtask") or {})
command = shlex.split(params.get("command") or "")
port = int(params.get("port") or 0)
cwd = params.get("working_dir") or None
# SUBTASK_PYTHON: this task's Python (with clearml and the subtask's requirements), for a command that prepares
# something in Python first, e.g. sh -c "$SUBTASK_PYTHON fetch.py && exec my-server"
env = {**os.environ, "SUBTASK_PYTHON": sys.executable, **json.loads(params.get("env") or "{}")}
if not command or not port:
    sys.exit("subtask: command and port are required")
# files the app shipped with this subtask (its own service code), written next to this script
import base64  # noqa: E402
for name, data in (globals().get("_SUBTASK_FILES") or {}).items():
    with open(name, "wb") as f:
        f.write(base64.b64decode(data))
    print(f"subtask: wrote {name}", flush=True)
if command[0] == "python":   # this task's Python, with the subtask's requirements installed
    command[0] = sys.executable

print(f"subtask: starting {command} in {cwd or os.getcwd()}", flush=True)
proc = subprocess.Popen(command, cwd=cwd, env=env)


def stop(*_):
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
    sys.exit(0)


signal.signal(signal.SIGTERM, stop)


def answers() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            return True
    except OSError:
        return False


published = False
session = task.session
parent = params.get("main_task") or task.parent   # the app's main task: this subtask stops with it
while True:
    code = proc.poll()
    if code is not None:
        sys.exit(f"subtask: the command exited with {code}") if code else sys.exit(0)
    if not published and answers():
        ip = get_private_ip()
        task._set_runtime_properties({"subtask_address": ip, "subtask_port": str(port)})
        print(f"subtask: answering on {ip}:{port}", flush=True)
        published = True
    if parent:
        r = session.send_request("tasks", "get_all_ex", json={"id": [parent], "search_hidden": True,
                                                               "only_fields": ["status"]})
        rows = (r.json().get("data") or {}).get("tasks") or [] if r.ok else [{"status": "in_progress"}]
        if not rows or rows[0].get("status") not in ("created", "queued", "in_progress"):
            print(f"subtask: parent {parent} is {rows[0].get('status') if rows else 'gone'}; stopping", flush=True)
            stop()
    time.sleep(10)
