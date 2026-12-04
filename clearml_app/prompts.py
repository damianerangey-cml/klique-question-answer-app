"""A prompt registry on ClearML, in the shape of MLflow's, LangSmith's and Langfuse's.

A prompt is a name; each change to it is a new, immutable, numbered version; aliases (`production`, `staging`...)
point at one version and are moved without touching any app. An app version records the prompt version it loaded
and a published app runs exactly that one: moving an alias affects the next version, never one already scored.

Stored as ClearML models in the project `Prompts`: one model per version, named `<name> v<N>`, framework `prompt`,
system tag `prompt`, the template in the model's design (`{"template": ..., "name": ..., "version": N}`), aliases as
tags `alias:<alias>`. They show in the model registry and can be found, tagged and published like any model.

    from clearml_app import prompts
    p = prompts.register("support-system", "You are ... {question}", alias="production", message="first version")
    p = prompts.load("support-system", alias="production")   # or version=2
    text = p.format(question="...")
    prompts.set_alias("support-system", alias="production", version=1)   # roll a prompt back
"""
from __future__ import annotations

import re
import string
from dataclasses import dataclass
from typing import Any

from clearml.backend_api import Session

PROJECT = "Prompts"
SYSTEM_TAG = "prompt"
FRAMEWORK = "prompt"


class PromptError(RuntimeError):
    pass


@dataclass
class Prompt:
    name: str
    version: int
    template: str
    aliases: list[str]
    id: str
    message: str = ""

    @property
    def variables(self) -> list[str]:
        return sorted({f for _, f, _, _ in string.Formatter().parse(self.template) if f})

    def format(self, **values: Any) -> str:
        """The template with its {variables} filled in. Inside a traced function, the span records the prompt."""
        self._mark()
        return self.template.format(**values)

    def __str__(self) -> str:
        self._mark()
        return self.template

    def _mark(self) -> None:
        from .trace import mark_use, ref_key
        mark_use(ref_key("prompt", self.name, self.version))

    def ref(self) -> dict:
        return {"name": self.name, "version": self.version, "aliases": self.aliases, "id": self.id}


_session: Session | None = None


def _call(service: str, action: str, body: dict) -> dict:
    global _session
    _session = _session or Session()
    r = _session.send_request(service, action, json=body)
    data = r.json()
    if r.status_code != 200:
        raise PromptError(f"{service}.{action}: {data.get('meta', {}).get('result_msg') or r.status_code}")
    return data.get("data") or {}


def _project_id() -> str:
    found = _call("projects", "get_all_ex", {"name": f"^{PROJECT}$", "only_fields": ["id"]}).get("projects") or []
    if found:
        return found[0]["id"]
    return _call("projects", "create", {"name": PROJECT, "description": "Prompt registry: one model per prompt version"})["id"]


def _versions(name: str) -> list[dict]:
    return [m for m in _call("models", "get_all_ex", {
        "system_tags": [SYSTEM_TAG], "name": f"^{re.escape(name)} v\\d+$",
        "only_fields": ["id", "name", "design", "tags", "comment", "created"]}).get("models") or []
            if ((m.get("design") or {}).get("name") == name)]


def _to_prompt(m: dict) -> Prompt:
    d = m.get("design") or {}
    return Prompt(name=d.get("name"), version=int(d.get("version")), template=d.get("template", ""),
                  aliases=sorted(t.split(":", 1)[1] for t in m.get("tags") or [] if t.startswith("alias:")),
                  id=m["id"], message=m.get("comment") or "")


def register(name: str, template: str, alias: str | None = None, message: str = "") -> Prompt:
    """A new version of the prompt `name` (version 1 if it is new). The same template as the latest version is not a
    new version: that one is returned (and given `alias`, if asked)."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,60}", name):
        raise ValueError("a prompt name is lowercase letters, digits, dashes and underscores")
    existing = sorted((_to_prompt(m) for m in _versions(name)), key=lambda p: p.version)
    if existing and existing[-1].template == template:
        latest = existing[-1]
        if alias and alias not in latest.aliases:
            return set_alias(name, alias, latest.version)
        return latest
    version = (existing[-1].version + 1) if existing else 1
    model = _call("models", "create", {
        "name": f"{name} v{version}", "uri": f"prompt://{name}/{version}", "framework": FRAMEWORK,
        "project": _project_id(), "system_tags": [SYSTEM_TAG], "tags": [], "ready": True,
        "comment": message, "design": {"name": name, "version": version, "template": template}})["id"]
    prompt = Prompt(name=name, version=version, template=template, aliases=[], id=model, message=message)
    return set_alias(name, alias, version) if alias else prompt


def set_alias(name: str, alias: str, version: int) -> Prompt:
    """Point `alias` at `version` (and away from any other version)."""
    target = None
    for m in _versions(name):
        p = _to_prompt(m)
        tags = [t for t in m.get("tags") or [] if t != f"alias:{alias}"]
        if p.version == version:
            tags.append(f"alias:{alias}")
            target = m
        if tags != (m.get("tags") or []):
            _call("models", "update", {"model": m["id"], "tags": tags})
    if not target:
        raise PromptError(f"prompt {name!r} has no version {version}")
    return load(name, version=version)


def load(name: str, alias: str | None = "production", version: int | None = None) -> Prompt:
    """A prompt version, by number or by alias (default: the version `production` points at)."""
    for m in _versions(name):
        p = _to_prompt(m)
        if (version is not None and p.version == version) or (version is None and alias in p.aliases):
            return p
    raise PromptError(f"prompt {name!r} has no {f'version {version}' if version is not None else f'alias {alias!r}'}")


def history(name: str) -> list[Prompt]:
    return sorted((_to_prompt(m) for m in _versions(name)), key=lambda p: p.version)
