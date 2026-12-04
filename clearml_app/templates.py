"""Instance-page templates: the dashboard an app's instance shows, built by the SDK, never copied by hand.

The platform already renders an app's dashboard from its manifest (`dashboard.lines`: html, scalar, scalar graphs, log).
A template returns those lines; `AppSpec(dashboard=...)` writes them into the manifest at create time. The html panel
reads `App/overview`, which the running instance keeps current (its version, identity, subtasks and services), so the
page shows the live app without the manifest changing.

    templates.service_health()                       # overview, the columns as tiles, request graphs, log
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
    if app is None:
        return 4
    return (len(getattr(app, "subtasks", {}) or {}) + len(getattr(app, "components", {}) or {})
            + sum(1 for u in (getattr(app, "uses", {}) or {}).values() if u.get("type") in ("prompt", "dataset", "model")))


def _overview(app) -> dict:
    """The overview, sized to what it lists (a heading line plus one 22px row per subtask, service and reference)."""
    return {"contents": [{"type": "html", "title": "", "text": "${hyperparams.App.overview.value}"}],
            "style": {"height": f"{72 + 22 * _overview_rows(app)}px"}}


def service_health(graphs: Iterable[tuple] = REQUEST_GRAPHS, log: bool = True) -> callable:
    """The overview, the columns as one strip of small stat tiles, the graphs side by side, and the log.

    `graphs`: (title, metric, [variants]) - or (metric, [variants]) - per graph; up to three share a line."""
    def lines(app_or_columns) -> list[dict]:
        app = None if isinstance(app_or_columns, list) else app_or_columns
        columns = app_or_columns if app is None else list(getattr(app, "columns", []) or [])
        out = [_overview(app)]
        if columns:
            out.append({"contents": [{"type": "scalar", "title": c["title"], "metric": c["metric"],
                                      "variant": c["variant"]} for c in columns[:8]]})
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


def overview_html(app: "App") -> str:
    """The running instance's own summary, kept in `App/overview`. Plain HTML, no scripts."""
    e = html.escape
    who = app.identity.get("name") or "?"
    rows = []
    for s in app.subtasks.values():
        where = e(s._address) if s._address else "starting"
        link = f'<a href="/projects/*/tasks/{e(s.task_id)}/output/log" target="_top">{e(s.name)}</a>' if s.task_id \
            else e(s.name)
        rows.append(f"<tr><td>{link}</td><td>subtask</td><td>{e(s.image)}</td><td>{where}</td></tr>")
    for c in app.components.values():
        target = e(c.route or c.base or "")
        rows.append(f"<tr><td>{e(c.name)}</td><td>{e(c.kind)}</td><td>shared, by route</td><td>{target}</td></tr>")
    for u in app.uses.values():
        if u["type"] in ("prompt", "dataset", "model"):
            rows.append(f"<tr><td>{e(u['name'])}</td><td>{e(u['type'])}</td>"
                        f"<td>v{e(str(u.get('version') or '?'))}</td><td></td></tr>")
    style = ("font:13px/1.5 inherit;color:inherit", "border-collapse:collapse;width:100%;margin-top:8px",
             "text-align:left;opacity:.7;font-weight:400;padding:2px 12px 2px 0")
    head = "".join(f'<th style="{style[2]}">{h}</th>' for h in ("Name", "Kind", "What", "Where"))
    return (f'<div style="{style[0]}"><b>{e(app.name)}</b> {e(app.version_number or "")} '
            f'&middot; runs as {e(who)}'
            f'<table style="{style[1]}"><tr>{head}</tr>{"".join(rows)}</table></div>')
