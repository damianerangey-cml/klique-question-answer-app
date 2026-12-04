"""Instance-page templates: the dashboard an app's instance shows, built by the SDK, never copied by hand.

The platform already renders an app's dashboard from its manifest (`dashboard.lines`: html, scalar, scalar graphs, log).
A template returns those lines; `AppSpec(dashboard=...)` writes them into the manifest at create time. Two html
panels read values the running instance keeps current, so the page shows the live app without the manifest changing:
`App/overview` (its version, identity, pinned references, subtasks and services) and `App/steps` (where a request's
time goes, aggregated from the instance's own recorded traces).

    templates.service_health()                       # overview, the columns as tiles, steps, request graphs, log
    templates.service_health(graphs=[("requests", ["latency_p50_ms", "latency_p95_ms"])])

A template is a plain function returning a list of line dicts: write your own the same way.
"""
from __future__ import annotations

import html
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from .app import App

REQUEST_GRAPHS = (("Latency (ms)", "requests", ["latency_p50_ms", "latency_p95_ms"]),
                  ("Requests per minute", "requests", ["per_minute", "errors"]))


def column(title: str, metric: str, variant: str) -> dict:
    """An instance-table column (and a tile on the instance page): the latest value of a scalar on the instance."""
    return {"title": title, "metric": metric, "variant": variant}


def _overview_rows(app) -> int:
    """Lines the overview takes: the heading, then one per subtask and per service."""
    if app is None:
        return 4
    return 1 + len(getattr(app, "subtasks", {}) or {}) + len(getattr(app, "components", {}) or {})


def _overview(app) -> dict:
    """The overview, sized to its lines (24px each, plus padding)."""
    return {"contents": [{"type": "html", "title": "", "text": "${hyperparams.App.overview.value}"}],
            "style": {"height": f"{48 + 24 * _overview_rows(app)}px"}}


def _steps(app) -> dict:
    """Where a request's time goes, from the instance's own traces (`App/steps`, kept by the runtime). Sized to the
    app's traced functions: each is a row, plus the footer."""
    rows = min(len(getattr(app, "steps", {}) or {}), STEP_ROWS) if app is not None else 4
    return {"contents": [{"type": "html", "title": "Where a request's time goes",
                          "text": "${hyperparams.App.steps.value}"}],
            "style": {"height": f"{96 + 28 * max(rows, 1)}px"}}


def service_health(graphs: Iterable[tuple] = REQUEST_GRAPHS, log: bool = True, steps: bool = True) -> callable:
    """The overview, the columns as one strip of small stat tiles, where a request's time goes (`steps`), the graphs
    side by side, and the log.

    `graphs`: (title, metric, [variants]) - or (metric, [variants]) - per graph; up to three share a line."""
    def lines(app_or_columns) -> list[dict]:
        app = None if isinstance(app_or_columns, list) else app_or_columns
        columns = app_or_columns if app is None else list(getattr(app, "columns", []) or [])
        out = [_overview(app)]
        if columns:
            out.append({"contents": [{"type": "scalar", "title": c["title"], "metric": c["metric"],
                                      "variant": c["variant"]} for c in columns[:8]]})
        if steps:
            out.append(_steps(app))
        charts = []
        for g in graphs:
            title, metric, variants = g if len(g) == 3 else (f"{g[0]}: {', '.join(g[1])}", g[0], g[1])
            charts.append({"type": "scalar-histogram", "title": title, "metric": metric, "variants": list(variants)})
        for i in range(0, len(charts), 3):
            out.append({"contents": charts[i:i + 3], "style": {"height": "200px"}})
        if log:
            out.append({"contents": [{"type": "log", "title": "Log"}], "style": {"height": "220px"}})
        return out
    return lines


def minimal() -> callable:
    """The overview and the log."""
    def lines(app_or_columns) -> list[dict]:
        app = None if isinstance(app_or_columns, list) else app_or_columns
        return [_overview(app), {"contents": [{"type": "log", "title": "Log"}], "style": {"height": "220px"}}]
    return lines


def _ref_label(ref: str) -> str:
    """`prompt:support-system@1` -> `prompt support-system v1`; a subtask or service -> its name."""
    kind, _, rest = ref.partition(":")
    name, _, version = rest.partition("@")
    if kind in ("prompt", "dataset", "model"):
        return f"{kind} {name}" + (f" v{version}" if version else "")
    return name or ref


def overview_html(app: "App") -> str:
    """The running instance's own summary, kept in `App/overview`: a heading (version, identity, the prompts, data
    and models the version pins), then a sentence per subtask and per service. Plain HTML, no scripts."""
    e = html.escape
    who = app.identity.get("name") or "?"
    pinned = [f"{u['type']} {e(u['name'])}" + (f" v{e(str(u['version']))}" if u.get("version") else "")
              for u in app.uses.values() if u["type"] in ("prompt", "dataset", "model")]
    muted = "opacity:.72"
    head = (f"<b>{e(app.name)}</b> {e(app.version_number or '')}"
            f'<span style="{muted}"> &middot; runs as {e(who)}'
            + "".join(f" &middot; {p}" for p in pinned) + "</span>")
    lines = []
    for s in app.subtasks.values():
        name = f'<a href="/projects/*/tasks/{e(s.task_id)}/output/log" target="_top">{e(s.name)}</a>' if s.task_id \
            else f"<b>{e(s.name)}</b>"
        where = f"on {e(s._address)}" if s._address else "and is starting"
        lines.append(f'{name}<span style="{muted}"> runs {e(s.image)} {where}</span>')
    for c in app.components.values():
        if c.route:
            where = f"reached by route {e(c.route)}"
        elif c.base:
            where = f"reached at {e(c.base)}"
        else:
            where = "not resolved yet"
        lines.append(f'<b>{e(c.name)}</b><span style="{muted}"> ({e(c.kind)}) is {where}</span>')
    return ('<div style="font-size:13px;line-height:24px;color:inherit">'
            + "".join(f"<div>{x}</div>" for x in [head, *lines]) + "</div>")


STEP_ROWS = 10   # most rows the step breakdown shows
STEP_DEPTH = 3   # deepest nesting it shows


def _ms(v: float) -> str:
    return f"{v:,.0f} ms" if v < 1000 else f"{v / 1000:,.1f} s"


def step_summary(traces: list[dict]) -> dict:
    """Aggregate recorded traces into the request's step tree: for each step (a path of span names under the
    request), its median duration, the dependencies its spans recorded using, and errors. Nothing is inferred: a
    step is a recorded span, nesting is the recorded parent, `uses` is what the span recorded touching."""
    import statistics
    nodes: dict[tuple, dict] = {}
    for t in traces:
        spans = {r["span_id"]: r for r in t.get("spans") or []}
        root = spans.get(t.get("root")) or next((r for r in spans.values() if r.get("kind") == "request"), None)
        if root is None:
            continue
        kids: dict[str, list] = {}
        for r in spans.values():
            kids.setdefault(r.get("parent_id"), []).append(r)
        # the runtime's own request span is the frame, not a step: start below it
        start = kids.get(root["span_id"], []) if root.get("kind") == "request" else [root]

        def walk(rec, path):
            path = path + (rec["name"],)
            if len(path) > STEP_DEPTH:
                return
            n = nodes.setdefault(path, {"path": path, "kind": rec.get("kind"), "ms": [], "offset": [], "uses": [],
                                        "errors": 0})
            n["ms"].append(float(rec.get("duration_ms") or 0))
            n["offset"].append(float(rec.get("start") or 0) - float(root.get("start") or 0))
            n["uses"] += [u for u in rec.get("uses") or [] if u not in n["uses"]]
            n["errors"] += rec.get("status") == "error"
            for k in kids.get(rec["span_id"], []):
                walk(k, path)

        for r in start:
            walk(r, ())
    rated = [t["feedback"]["score"] for t in traces if t.get("feedback")]
    steps = []
    for n in nodes.values():
        steps.append({"path": list(n["path"]), "kind": n["kind"], "count": len(n["ms"]),
                      "median_ms": statistics.median(n["ms"]), "offset_ms": statistics.median(n["offset"]),
                      "uses": n["uses"], "errors": n["errors"]})
    # parents before children, siblings in the order they ran
    order = {tuple(s["path"]): s["offset_ms"] for s in steps}
    steps.sort(key=lambda s: [order[tuple(s["path"][:i + 1])] for i in range(len(s["path"]))])
    return {"requests": len(traces), "errors": sum(t.get("status") == "error" for t in traces),
            "rated": len(rated), "up": sum(1 for x in rated if x > 0), "steps": steps}


def steps_html(traces: list[dict] | None, tracing: str = "clearml") -> str:
    """`App/steps`: the step tree as rows with a bar each, sized against the longest top-level step."""
    e = html.escape
    style = 'style="font-size:13px;line-height:1.5;color:inherit"'
    if tracing == "off":
        return f"<div {style}>Tracing is off for this instance, so no steps are recorded.</div>"
    s = step_summary(traces or [])
    if not s["steps"]:
        return f"<div {style}>No requests traced yet.</div>"
    top = max((x["median_ms"] for x in s["steps"] if len(x["path"]) == 1), default=1.0) or 1.0
    rows = []
    for x in s["steps"][:STEP_ROWS]:
        depth = len(x["path"]) - 1
        width = max(0.4, min(100.0, 100.0 * x["median_ms"] / top))
        used = ", ".join(e(_ref_label(u)) for u in x["uses"])
        err = f' &middot; {x["errors"]} failed' if x["errors"] else ""
        rows.append(
            '<div style="display:grid;grid-template-columns:minmax(120px,22%) minmax(0,1fr) 72px;gap:10px;'
            'align-items:center;min-height:28px">'
            f'<div style="padding-left:{14 * depth}px;{"font-weight:600" if depth == 0 else ""}">{e(x["path"][-1])}'
            + (f'<div style="font-size:11px;opacity:.65;line-height:1.2">used {used}</div>' if used else "")
            + f'</div><div style="height:10px;border-radius:3px;background:currentColor;opacity:{.55 if depth else .8};'
            f'width:{width:.1f}%"></div><div style="text-align:right">{_ms(x["median_ms"])}{err}</div></div>')
    n = s["requests"]
    foot = (f"Median of the last {n} request{'s' if n != 1 else ''} &middot; {s['errors']} failed &middot; "
            + (f"{s['up']} of {s['rated']} rated up" if s["rated"] else "none rated yet"))
    return f'<div {style}>{"".join(rows)}<div style="margin-top:8px;opacity:.65">{foot}</div></div>'
