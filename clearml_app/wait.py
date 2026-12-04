"""Wait until the services an app calls answer: for a run that starts at the same time as its components."""
from __future__ import annotations

import time
from typing import Callable

import requests
from clearml.backend_api import Session


def wait_for_routes(routes: dict[str, str], limit_s: int = 3600,
                    ready: Callable[[dict[str, requests.Response]], bool] | None = None) -> None:
    """Until each route (name -> a path to GET on it) has an address and answers 2xx, and `ready` (given the
    responses) agrees. Uses a router token for exactly those routes."""
    session = Session()
    call = lambda svc, act, body: session.send_request(svc, act, json=body).json().get("data") or {}  # noqa: E731
    deadline, last = time.time() + limit_s, ""
    while time.time() < deadline:
        found = {r["name"]: r for r in call("routers", "get_routes", {}).get("routes") or [] if r["name"] in routes}
        urls = {n: ((r.get("urls") or [""])[0]).rstrip("/") for n, r in found.items()}
        if len(found) == len(routes) and all(urls.values()):
            token = call("auth", "generate_endpoint_router_token", {
                "label": "wait for components", "expiration_sec": 3600, "endpoints": [r["id"] for r in found.values()]}).get("token")
            headers = {"Authorization": f"Bearer {token}", "Accept-Encoding": "identity"}
            try:
                answers = {n: requests.get(urls[n] + path, headers=headers, timeout=20) for n, path in routes.items()}
                if all(r.ok for r in answers.values()) and (ready is None or ready(answers)):
                    print("components answer", flush=True)
                    return
                now = ", ".join(f"{n} {r.status_code}" for n, r in answers.items())
            except requests.RequestException as e:
                now = f"not answering yet ({type(e).__name__})"
        else:
            now = f"routes with an address: {sorted(n for n, u in urls.items() if u)}"
        if now != last:
            print(f"waiting for the components: {now}", flush=True)
            last = now
        time.sleep(30)
    raise SystemExit("the components did not come up in time")


def wait_for_dataset(project: str, name: str, limit_s: int = 3600) -> str:
    """Until a finalized version of the dataset exists. Returns its id."""
    from clearml import Dataset
    deadline, said = time.time() + limit_s, False
    while time.time() < deadline:
        try:
            ds = Dataset.get(dataset_project=project, dataset_name=name, only_completed=True)
            print(f"dataset {name} v{ds.version} is there", flush=True)
            return ds.id
        except ValueError:
            if not said:
                print(f"waiting for the dataset {name!r} in {project!r}", flush=True)
                said = True
            time.sleep(30)
    raise SystemExit(f"the dataset {name!r} did not appear in time")
