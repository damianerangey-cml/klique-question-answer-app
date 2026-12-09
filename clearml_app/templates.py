"""Instance-page templates: the dashboard an app's instance shows, built by the SDK, never copied by hand.

The platform already renders an app's dashboard from its manifest (`dashboard.lines`: html, scalar, scalar graphs, log).
A template returns those lines; `AppSpec(dashboard=...)` writes them into the manifest at create time. The html panels
read values the running instance keeps current (`page()`, written each minute by the runtime), so the page shows the
live app without the manifest changing:

  App/overview   the app's details: version, identity, code, pinned references, and its subtasks and services with
                 their platform status
  App/summary    live numbers from the instance's own traces, and its version's eval scores against the version before
  App/steps      where a request's time goes, from the recorded span tree
  App/requests   the latest requests

    templates.service_health()                       # details, summary, steps and requests, request graphs, log

The html uses the page's own colour variables (with fallbacks), so it reads as part of the page. Everything the details
and the summary show links to the platform page that holds it, by the id the SDK recorded (`*_url`, the webapp's own
routes). A template is a plain function returning a list of line dicts: write your own the same way.
"""
from __future__ import annotations

import html
from urllib.parse import quote
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from .app import App

REQUEST_GRAPHS = (("Latency (ms)", "requests", ["latency_p50_ms", "latency_p95_ms"]),
                  ("Requests per minute", "requests", ["per_minute", "errors"]))


def column(title: str, metric: str, variant: str) -> dict:
    """An instance-table column (and a tile on the instance page): the latest value of a scalar on the instance."""
    return {"title": title, "metric": metric, "variant": variant}


def _html(key: str, title: str = "") -> dict:
    return {"type": "html", "title": title, "text": "${hyperparams.App.%s.value}" % key}


def _overview(app) -> dict:
    """The app's details: an untitled html line, first in the template, with no height of its own (the page fits it to
    its content and shows it under the instance header)."""
    return {"contents": [_html("overview")]}


def service_health(graphs: Iterable[tuple] = REQUEST_GRAPHS, log: bool = True, steps: bool = True) -> callable:
    """The details; live numbers next to quality against the previous version; where a request's time goes next to the
    latest requests (`steps`); the graphs side by side; and the log. The app's columns go to the instances table.

    `graphs`: (title, metric, [variants]) - or (metric, [variants]) - per graph; up to three share a line."""
    def lines(app: "App") -> list[dict]:
        out = [_overview(app), {"contents": [_html("summary")]}]
        if steps:
            out.append({"contents": [_html("steps", "Where a request's time goes"), _html("requests", "Recent requests")]})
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
    def lines(app: "App") -> list[dict]:
        return [_overview(app), {"contents": [{"type": "log", "title": "Log"}], "style": {"height": "220px"}}]
    return lines


def _ref_label(ref: str) -> str:
    """`prompt:support-system@1` -> `prompt support-system v1`; a subtask or service -> its name."""
    kind, _, rest = ref.partition(":")
    name, _, version = rest.partition("@")
    if kind in ("prompt", "dataset", "model"):
        return f"{kind} {name}" + (f" v{version}" if version else "")
    return name or ref


# the page's own colours, with fallbacks for anywhere else the html is shown
BORDER = "var(--color-outline-variant,#d6d6dc)"
MUTED = "var(--color-on-surface-variant,#5f6368)"
SOFT = "var(--color-surface-container-low,#f4f4f7)"
STATUS_COLOURS = {"in_progress": "#1D9E75", "queued": "#BA7517", "created": "#BA7517"}   # anything else: stopped
STOPPED_COLOUR = "#E24B4A"
UNKNOWN_COLOUR = "#B4B2A9"
STATUS_WORDS = {"in_progress": "running", "queued": "queued", "created": "starting"}


def _dot(status: str | None) -> str:
    colour = UNKNOWN_COLOUR if not status else STATUS_COLOURS.get(status, STOPPED_COLOUR)
    word = STATUS_WORDS.get(status or "", status or "status unknown")
    return (f'<span title="{html.escape(word)}" style="display:inline-block;width:8px;height:8px;border-radius:50%;'
            f'background:{colour};margin-right:7px;vertical-align:1px"></span>')


def _chip(text: str) -> str:
    return (f'<span style="font-size:12px;border:1px solid {BORDER};border-radius:6px;padding:2px 8px;'
            f'color:{MUTED};white-space:nowrap">{text}</span>')


# The webapp pages an id opens. `*` lets the webapp find the project itself.
def task_url(task_id: str, tab: str = "") -> str:
    return f"/projects/*/tasks/{quote(task_id)}" + (f"/{tab}" if tab else "")


def model_url(model_id: str) -> str:
    return f"/projects/*/models/{quote(model_id)}"


def dataset_url(dataset_id: str) -> str:
    return f"/datasets/simple/*/tasks/{quote(dataset_id)}"


def instance_url(app_id: str, instance_id: str) -> str:
    return f"/applications/{quote(app_id)}/instances/{quote(instance_id)}"


def project_url(project_id: str) -> str:
    return f"/projects/{quote(project_id)}/tasks"


def compare_url(task_ids: list[str]) -> str:
    return f"/projects/*/compare-tasks;ids={','.join(quote(t) for t in task_ids)}/scalars/values"


def version_url(version: dict | None) -> str | None:
    """A version's page: its model, or its task for versions recorded as tasks."""
    if not version or not version.get("id"):
        return None
    return model_url(version["id"]) if version.get("kind", "model") == "model" else task_url(version["id"])


def ref_url(ref: dict) -> str | None:
    """The page of something a version uses, when it recorded an id the platform knows."""
    if ref.get("type") in ("prompt", "model") and ref.get("id"):
        return model_url(ref["id"])
    if ref.get("type") == "dataset" and ref.get("id"):
        return dataset_url(ref["id"])
    if ref.get("instance_id") and ref.get("app_id"):
        return instance_url(ref["app_id"], ref["instance_id"])
    return None


def _a(href: str | None, inner: str, plain: bool = False) -> str:
    """`inner` linked to `href` (a webapp route); as it is when there is nowhere to go. `plain` keeps the text's own
    colour, for blocks such as tiles and chips."""
    if not href:
        return inner
    style = "color:inherit;text-decoration:none;display:block" if plain else "text-decoration:none"
    return f'<a href="{html.escape(href)}" target="_top" style="{style}">{inner}</a>'


# the webapp's own icon font (`al-icon al-ico-*`), one glyph per kind of dependency
ICONS = {"subtask": "al-ico-type-service", "service": "al-ico-model-endpoints", "prompt": "al-ico-documentation",
         "dataset": "al-ico-datasets-outlined", "model": "al-ico-model"}
USED_BY_SHOWN = 3   # most step names a card lists


def used_by(traces: list[dict] | None) -> dict[str, list[str]]:
    """`type:name` -> the steps (span names) that recorded using it (`clearml.app.uses`), in the order first seen.
    The request frame itself is not a step."""
    out: dict[str, list[str]] = {}
    for t in traces or []:
        for span in t.get("spans") or []:
            if span.get("kind") == "request":
                continue
            for ref in span.get("uses") or []:
                steps = out.setdefault(ref.split("@", 1)[0], [])
                if span.get("name") and span["name"] not in steps:
                    steps.append(span["name"])
    return out


def _card(kind: str, name: str, detail: str, status: str | None = None, has_status: bool = False,
          steps: list[str] | None = None, hover: str = "") -> str:
    e = html.escape
    lines = [f'<div style="font-size:12px;color:{MUTED};overflow:hidden;text-overflow:ellipsis;white-space:nowrap">'
             f'{detail}</div>']
    if has_status:
        colour = UNKNOWN_COLOUR if not status else STATUS_COLOURS.get(status, STOPPED_COLOUR)
        word = STATUS_WORDS.get(status or "", status or "status unknown")
        lines.append(f'<div style="font-size:12px;color:{colour};margin-top:6px">{_dot(status)}{e(word)}</div>')
    if steps:
        shown = ", ".join(e(x) for x in steps[:USED_BY_SHOWN])
        more = f" +{len(steps) - USED_BY_SHOWN}" if len(steps) > USED_BY_SHOWN else ""
        lines.append(f'<div style="font-size:12px;color:{MUTED};margin-top:{2 if has_status else 6}px">'
                     f'used by {shown}{more}</div>')
    title = f' title="{e(hover)}"' if hover else ""
    return (f'<div{title} style="border:1px solid {BORDER};border-radius:12px;padding:10px 12px;min-width:0">'
            f'<div style="display:flex;align-items:center;gap:8px;min-width:0">'
            f'<i class="al-icon {ICONS.get(kind, ICONS["service"])}" style="color:{MUTED};font-size:18px;width:18px;'
            f'height:18px"></i><span style="font-weight:500;overflow:hidden;text-overflow:ellipsis;'
            f'white-space:nowrap">{name}</span></div>' + "".join(lines) + "</div>")


def overview_html(app: "App", statuses: dict[str, str] | None = None, traces: list[dict] | None = None) -> str:
    """`App/overview`: the app's details. A heading (version, identity, the code it was built from), then a card for
    everything the version depends on: its subtasks and services with their platform status (`statuses`, by task id),
    and the prompts, data and models it pins. Each card names the steps that recorded using it (from `traces`).
    Plain HTML, no scripts."""
    e, statuses = html.escape, statuses or {}
    who = app.identity.get("name") or "?"
    cfg = getattr(app, "_version_cfg", None) or {}
    code = (cfg.get("code") or {}).get("commit") or ""
    run = cfg.get("run") or (app.version or {}).get("run")
    task_id = getattr(app.task, "id", None)
    project = getattr(app.task, "project", None)
    meta = [f"runs as {e(who)}"]
    if code:
        meta.append("code " + _a(task_url(run, "execution") if run else None, e(code[:7])))
    if isinstance(task_id, str):
        meta.append("task " + _a(task_url(task_id), e(task_id[:7])))
    head = (f'<div style="display:flex;align-items:baseline;gap:8px;flex-wrap:wrap">'
            f'<span style="font-weight:600;font-size:15px">'
            f'{_a(project_url(project) if isinstance(project, str) else None, e(app.name))} '
            f'{_a(version_url(app.version), e(app.version_number or ""))}</span>'
            f'<span style="color:{MUTED}">{" &middot; ".join(meta)}</span></div>')
    used = used_by(traces)
    cards = []
    for s in app.subtasks.values():
        cards.append(_card("subtask", _a(task_url(s.task_id, "log") if s.task_id else None, e(s.name)), e(s.image),
                           statuses.get(s.task_id or ""), True, used.get(f"subtask:{s.name}"),
                           s._address or "no address yet"))
    for c in app.components.values():
        where = f"route {e(c.route)}" if c.route else (e(c.base) if c.base else "not resolved")
        page = instance_url(c.app_id, c.instance_id) if c.instance_id and c.app_id else None
        cards.append(_card("service", _a(page, e(c.name)), f"{e(c.kind)} &middot; {where}",
                           statuses.get(c.instance_id or ""), True, used.get(f"service:{c.name}")))
    for kind in ("prompt", "dataset", "model"):
        for u in app.uses.values():
            if u["type"] != kind:
                continue
            detail = kind + (f" v{e(str(u['version']))}" if u.get("version") else "")
            for extra in (u.get("alias"), u.get("role")):
                if extra:
                    detail += f" &middot; {e(str(extra))}"
            cards.append(_card(kind, _a(ref_url(u), e(u["name"])), detail, steps=used.get(f"{kind}:{u['name']}")))
    grid = ""
    if cards:
        grid = ('<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:8px;'
                'margin-top:12px">' + "".join(cards) + "</div>")
    return f'<div style="font-size:14px;line-height:1.5;color:inherit">{head}{grid}</div>'


def _number(v: float) -> str:
    """A score or measure as the page shows it: two decimals below 10, thousands separators above."""
    return f"{v:.2f}" if abs(v) < 10 else f"{v:,.0f}"


def _tile(label: str, value: str, sub: str = "", sub_colour: str = "", href: str | None = None) -> str:
    return _a(href, f'<div style="background:{SOFT};border-radius:8px;padding:10px 12px;min-width:0;height:100%;'
                    f'box-sizing:border-box">'
                    f'<div style="font-size:12px;color:{MUTED};white-space:nowrap;overflow:hidden;'
                    f'text-overflow:ellipsis">{label}</div>'
                    f'<div style="font-size:22px;font-weight:600;line-height:1.3">{value}</div>'
                    f'<div style="font-size:12px;color:{sub_colour or MUTED}">{sub or "&nbsp;"}</div></div>', plain=True)


def _group(title: str, tiles: list[str]) -> str:
    return (f'<div style="min-width:0"><div style="font-size:12px;color:{MUTED};margin-bottom:6px">{title}</div>'
            '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:8px">'
            + "".join(tiles) + "</div></div>")


def _label(name: str) -> str:
    return name.replace("_", " ").capitalize()


def summary_html(app: "App", traces: list[dict] | None) -> str:
    """`App/summary`: live numbers from the instance's own traces (requests, failures, p95 latency, tokens per
    request, ratings), and the eval scores this version was published with against the version before it."""
    e, traces = html.escape, traces or []
    task_id = getattr(app.task, "id", None)
    scalars_page = task_url(task_id, "scalars") if isinstance(task_id, str) else None
    # the full traces, as the tracer uploaded them (`Tracer.flush`)
    traces_page = task_url(task_id, "artifacts/other/traces/output") if isinstance(task_id, str) else None
    if traces:
        n = len(traces)
        failed = sum(t.get("status") == "error" for t in traces)
        lat = sorted(float(t.get("duration_ms") or 0) for t in traces)
        p95 = lat[min(n - 1, int(0.95 * n))]
        tokens = sum(int(t.get("tokens_in") or 0) + int(t.get("tokens_out") or 0) for t in traces) / n
        rated = [t["feedback"]["score"] for t in traces if t.get("feedback")]
        live = [_tile("Requests", f"{n:,}", f"{100 * failed / n:.0f}% failed", href=traces_page),
                _tile("p95 latency", _ms(p95), "from traces", href=scalars_page),
                _tile("Tokens / request", f"{tokens:,.0f}",
                      f"{sum(1 for x in rated if x > 0)} of {len(rated)} rated up" if rated else "none rated yet",
                      href=scalars_page)]
    else:
        live = [_tile("Requests", "0", "none yet")]
    cfg = getattr(app, "_version_cfg", None) or {}
    scores = cfg.get("scores") or {}
    run = cfg.get("run") or (app.version or {}).get("run")
    results_page = task_url(run, "plots") if run else None      # the eval's per-question results table
    prev = getattr(app, "previous_version", None) or {}
    before = prev.get("scores") or {}
    quality = []
    for k, v in list(scores.items())[:6]:
        sub = ""
        if k in before:
            d = float(v) - float(before[k])
            sub = "same" if abs(d) < 1e-9 else ("+" if d > 0 else "&minus;") + _number(abs(d))
        quality.append(_tile(e(_label(k)), _number(float(v)), sub, href=results_page))
    title = "Quality at publish"
    if before:
        both = compare_url([run, prev["run"]]) if run and prev.get("run") else None
        title += ", " + _a(both, f"vs {e(prev['number'])}")
    groups = [_group("Live", live)]
    groups.append(_group(title, quality) if quality else
                  _group("Quality at publish", [_tile("Eval scores", "&mdash;", "none recorded")]))
    return ('<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:20px;'
            'font-size:14px;color:inherit">' + "".join(groups) + "</div>")


def _input_text(value) -> str:
    if isinstance(value, dict):
        value = next((v for v in value.values() if isinstance(v, str)), None) or next(iter(value.values()), "")
    text = str(value if value is not None else "")
    return text if len(text) <= 80 else text[:77] + "..."


def requests_html(traces: list[dict] | None, rows: int = 6) -> str:
    """`App/requests`: the latest requests from the instance's own traces - when, the input, its tag when it is not
    production, latency, tokens, and failures."""
    import time as _time
    e = html.escape
    traces = list(traces or [])[-rows:][::-1]
    if not traces:
        return '<div style="font-size:14px">No requests yet.</div>'
    cell = f"padding:6px 8px 6px 0;border-top:1px solid {BORDER};vertical-align:top"
    head = "".join(f'<th style="text-align:{a};font-weight:400;color:{MUTED};padding:0 8px 6px 0">{h}</th>'
                   for h, a in (("When", "left"), ("Input", "left"), ("Latency", "right"), ("Tokens", "right")))
    body = []
    for t in traces:
        when = _time.strftime("%H:%M:%S", _time.gmtime(float(t.get("start") or 0)))
        tags = [x for x in t.get("tags") or [] if x != "production"]
        tag = "".join(f" {_chip(e(x))}" for x in tags)
        fail = f' <span style="color:{STOPPED_COLOUR}">failed</span>' if t.get("status") == "error" else ""
        tokens = int(t.get("tokens_in") or 0) + int(t.get("tokens_out") or 0)
        body.append(f'<tr><td style="{cell};color:{MUTED};white-space:nowrap">{when}</td>'
                    f'<td style="{cell}">{e(_input_text(t.get("input")))}{tag}{fail}</td>'
                    f'<td style="{cell};text-align:right;white-space:nowrap">{_ms(float(t.get("duration_ms") or 0))}</td>'
                    f'<td style="{cell};text-align:right">{tokens:,}</td></tr>')
    return ('<table style="width:100%;border-collapse:collapse;font-size:13px;color:inherit">'
            f"<tr>{head}</tr>{''.join(body)}</table>")


def page(app: "App") -> dict[str, str]:
    """Every value the instance page reads, as of now: what the runtime writes each minute."""
    traces = app.tracer.traces()
    return {"App/overview": overview_html(app, app.statuses(), traces), "App/summary": summary_html(app, traces),
            "App/steps": steps_html(traces, app.tracer.mode), "App/requests": requests_html(traces)}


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


KIND_COLOURS = {"chain": "#AFA9EC", "llm": "#7F77DD", "retriever": "#5DCAA5", "embed": "#85B7EB",
                "tool": "#EF9F27"}   # by the span's recorded kind; anything else is grey
OTHER_COLOUR = "#B4B2A9"


def steps_html(traces: list[dict] | None, tracing: str = "clearml") -> str:
    """`App/steps`: the step tree as rows - name, a bar against the longest top-level step (coloured by the span's
    kind), the median time, and under the bar what the step used."""
    e = html.escape
    style = 'style="font-size:14px;line-height:1.5;color:inherit"'
    if tracing == "off":
        return f"<div {style}>Tracing is off for this instance.</div>"
    s = step_summary(traces or [])
    if not s["steps"]:
        return f"<div {style}>No requests yet.</div>"
    top = max((x["median_ms"] for x in s["steps"] if len(x["path"]) == 1), default=1.0) or 1.0
    grid = "display:grid;grid-template-columns:minmax(120px,18%) minmax(0,1fr) 80px;column-gap:16px;align-items:center"
    rows = []
    for x in s["steps"][:STEP_ROWS]:
        depth = len(x["path"]) - 1
        width = max(0.3, min(100.0, 100.0 * x["median_ms"] / top))
        colour = KIND_COLOURS.get(x["kind"], OTHER_COLOUR)
        err = f'<div style="font-size:12px;color:#E24B4A">{x["errors"]} failed</div>' if x["errors"] else ""
        rows.append(
            f'<div style="{grid};margin-top:{10 if depth == 0 else 6}px">'
            f'<div style="padding-left:{16 * depth}px;{"font-weight:600" if depth == 0 else ""}">{e(x["path"][-1])}</div>'
            f'<div style="height:14px;border-radius:4px;background:{colour};width:{width:.1f}%;min-width:3px"></div>'
            f'<div style="text-align:right">{_ms(x["median_ms"])}{err}</div></div>')
        if x["uses"]:
            used = ", ".join(e(_ref_label(u)) for u in x["uses"])
            rows.append(f'<div style="{grid}"><div></div><div style="font-size:13px;opacity:.7;padding-left:2px">'
                        f'used {used}</div><div></div></div>')
    n = s["requests"]
    foot = (f"Median of the last {n} request{'s' if n != 1 else ''} &middot; {s['errors']} failed &middot; "
            + (f"{s['up']} of {s['rated']} rated up" if s["rated"] else "none rated yet"))
    return f'<div {style}>{"".join(rows)}<div style="margin-top:12px;font-size:13px;opacity:.7">{foot}</div></div>'
