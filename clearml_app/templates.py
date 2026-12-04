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

REQUEST_GRAPHS = (("requests", ["latency_p50_ms", "latency_p95_ms"]), ("requests", ["per_minute", "errors"]))


def column(title: str, metric: str, variant: str) -> dict:
    """An instance-table column (and a tile on the instance page): the latest value of a scalar on the instance."""
    return {"title": title, "metric": metric, "variant": variant}


def service_health(graphs: Iterable[tuple[str, list[str]]] = REQUEST_GRAPHS, log: bool = True) -> callable:
    """Overview panel, one tile per column, a graph per (metric, variants), and the log."""
    def lines(columns: list[dict]) -> list[dict]:
        out = [{"contents": [{"type": "html", "title": "Overview", "text": "${hyperparams.App.overview.value}"}],
                "style": {"height": "260px"}}]
        # the columns as tiles, at most three to a line and the lines balanced (4 -> 2 + 2, 5 -> 3 + 2)
        tiles = [{"type": "scalar", "title": c["title"], "metric": c["metric"], "variant": c["variant"]}
                 for c in columns[:6]]
        rows = -(-len(tiles) // 3)
        for i in range(rows):
            per = -(-len(tiles) // rows)
            if tiles[i * per:(i + 1) * per]:
                out.append({"contents": tiles[i * per:(i + 1) * per], "style": {"height": "110px"}})
        for metric, variants in graphs:
            out.append({"contents": [{"type": "scalar-histogram", "title": f"{metric}: {', '.join(variants)}",
                                      "metric": metric, "variants": list(variants)}]})
        if log:
            out.append({"contents": [{"type": "log", "title": "Log"}]})
        return out
    return lines


def minimal() -> callable:
    """Just the address and the log (what an app got before templates)."""
    def lines(columns: list[dict]) -> list[dict]:
        return [{"contents": [{"type": "html", "title": "Overview", "text": "${hyperparams.App.overview.value}"}]},
                {"contents": [{"type": "log", "title": "Log"}]}]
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
