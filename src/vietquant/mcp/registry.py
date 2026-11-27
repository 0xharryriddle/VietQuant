"""Shared MCP building blocks: content blocks, rich tool output, resources, prompts.

Tool modules (:mod:`~vietquant.mcp.tools`, :mod:`~vietquant.mcp.research_tools`,
:mod:`~vietquant.mcp.data_tools`, :mod:`~vietquant.mcp.macro_tools`,
:mod:`~vietquant.mcp.viz_tools`) register onto one :class:`Registry` per session; the protocol
layer in :mod:`~vietquant.mcp.server` only reads it.  Everything here is plain data, so a
resource or prompt can be tested without a server.
"""

from __future__ import annotations

import base64
import re
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "Prompt",
    "PromptArgument",
    "Registry",
    "Resource",
    "ResourceContents",
    "ResourceNotFound",
    "ResourceTemplate",
    "RunRecord",
    "RunStore",
    "SessionOptions",
    "ToolOutput",
    "embedded_blob",
    "embedded_text",
    "image_block",
    "resource_link",
    "text_block",
]

APP_EXTENSION = "io.modelcontextprotocol/ui"
APP_MIME = "text/html;profile=mcp-app"


# --------------------------------------------------------------------------- content blocks


def text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def image_block(data: bytes, mime_type: str = "image/png") -> dict[str, Any]:
    """An ``ImageContent`` block (base64); vision-capable models see the picture."""
    return {"type": "image", "data": base64.b64encode(data).decode("ascii"), "mimeType": mime_type}


def resource_link(
    uri: str,
    name: str,
    *,
    title: str | None = None,
    description: str | None = None,
    mime_type: str | None = None,
    size: int | None = None,
) -> dict[str, Any]:
    """A ``resource_link`` block: the client may fetch ``uri`` with ``resources/read``."""
    block: dict[str, Any] = {"type": "resource_link", "uri": uri, "name": name}
    if title is not None:
        block["title"] = title
    if description is not None:
        block["description"] = description
    if mime_type is not None:
        block["mimeType"] = mime_type
    if size is not None:
        block["size"] = size
    return block


def embedded_text(uri: str, text: str, mime_type: str) -> dict[str, Any]:
    return {"type": "resource", "resource": {"uri": uri, "mimeType": mime_type, "text": text}}


def embedded_blob(uri: str, data: bytes, mime_type: str) -> dict[str, Any]:
    blob = base64.b64encode(data).decode("ascii")
    return {"type": "resource", "resource": {"uri": uri, "mimeType": mime_type, "blob": blob}}


@dataclass(frozen=True, slots=True)
class ToolOutput:
    """A tool result with more than JSON: images, links, a custom text block or ``_meta``.

    ``payload`` is the JSON result (``structuredContent`` when the tool declares an output
    schema or links an app view).  ``text`` replaces the default JSON text block when given;
    ``content`` blocks follow it.  Handlers may still return a plain ``dict``.
    """

    payload: dict[str, Any]
    content: tuple[dict[str, Any], ...] = ()
    text: str | None = None
    meta: dict[str, Any] | None = None


# --------------------------------------------------------------------------- resources


class ResourceNotFound(LookupError):
    """``resources/read`` for an unknown URI (JSON-RPC error -32002)."""


@dataclass(frozen=True, slots=True)
class ResourceContents:
    """One item of a ``resources/read`` result: ``text`` or ``blob`` (bytes), never both."""

    uri: str
    mime_type: str
    text: str | None = None
    blob: bytes | None = None
    meta: dict[str, Any] | None = None

    def to_wire(self) -> dict[str, Any]:
        entry: dict[str, Any] = {"uri": self.uri, "mimeType": self.mime_type}
        if self.blob is not None:
            entry["blob"] = base64.b64encode(self.blob).decode("ascii")
        else:
            entry["text"] = self.text or ""
        if self.meta:
            entry["_meta"] = self.meta
        return entry


@dataclass(frozen=True, slots=True)
class Resource:
    """A concrete resource; ``read`` is called on every ``resources/read``."""

    uri: str
    name: str
    title: str
    description: str
    mime_type: str
    read: Callable[[], Sequence[ResourceContents]]
    size: int | None = None
    meta: dict[str, Any] | None = None

    def to_wire(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "uri": self.uri,
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "mimeType": self.mime_type,
        }
        if self.size is not None:
            entry["size"] = self.size
        if self.meta:
            entry["_meta"] = self.meta
        return entry


_VAR = re.compile(r"\{([a-z_][a-z0-9_]*)\}")


@dataclass(frozen=True, slots=True)
class ResourceTemplate:
    """An RFC 6570 level-1 template (``{name}`` segments match ``[^/]+``, URL-decoded).

    ``complete(argument, prefix)`` feeds ``completion/complete``; it may be omitted.
    """

    uri_template: str
    name: str
    title: str
    description: str
    mime_type: str
    read: Callable[[dict[str, str]], Sequence[ResourceContents]]
    complete: Callable[[str, str], Sequence[str]] | None = None

    def match(self, uri: str) -> dict[str, str] | None:
        from urllib.parse import unquote

        parts = _VAR.split(self.uri_template)
        pattern = "".join(
            f"(?P<{part}>[^/]+)" if index % 2 else re.escape(part)
            for index, part in enumerate(parts)
        )
        found = re.fullmatch(pattern, uri)
        if found is None:
            return None
        return {key: unquote(value) for key, value in found.groupdict().items()}

    @property
    def variables(self) -> tuple[str, ...]:
        return tuple(_VAR.findall(self.uri_template))

    def to_wire(self) -> dict[str, Any]:
        return {
            "uriTemplate": self.uri_template,
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "mimeType": self.mime_type,
        }


# --------------------------------------------------------------------------- prompts


@dataclass(frozen=True, slots=True)
class PromptArgument:
    name: str
    description: str
    required: bool = False
    complete: Callable[[str], Sequence[str]] | None = None


@dataclass(frozen=True, slots=True)
class Prompt:
    """A prompt template; ``render(arguments)`` returns ``PromptMessage`` dicts."""

    name: str
    title: str
    description: str
    arguments: tuple[PromptArgument, ...]
    render: Callable[[dict[str, str]], list[dict[str, Any]]]

    def to_wire(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "arguments": [
                {"name": a.name, "description": a.description, "required": a.required}
                for a in self.arguments
            ],
        }


# --------------------------------------------------------------------------- registry


class Registry:
    """Resources, dynamic resource listers, templates and prompts of one session."""

    def __init__(self) -> None:
        self.resources: dict[str, Resource] = {}
        self.listers: list[Callable[[], Iterable[Resource]]] = []
        self.templates: list[ResourceTemplate] = []
        self.prompts: dict[str, Prompt] = {}

    def add_resource(self, resource: Resource) -> None:
        self.resources[resource.uri] = resource

    def add_lister(self, lister: Callable[[], Iterable[Resource]]) -> None:
        """``lister()`` yields resources that exist right now (datasets, runs, charts)."""
        self.listers.append(lister)

    def add_template(self, template: ResourceTemplate) -> None:
        self.templates.append(template)

    def add_prompt(self, prompt: Prompt) -> None:
        self.prompts[prompt.name] = prompt

    def list_resources(self) -> list[Resource]:
        found: dict[str, Resource] = dict(self.resources)
        for lister in self.listers:
            for resource in lister():
                found.setdefault(resource.uri, resource)
        return list(found.values())

    def read(self, uri: str) -> list[ResourceContents]:
        """Contents of ``uri``; raises :class:`ResourceNotFound` (or ``ToolError`` on refusal)."""
        if uri in self.resources:
            return list(self.resources[uri].read())
        for template in self.templates:
            variables = template.match(uri)
            if variables is not None:
                return list(template.read(variables))
        for lister in self.listers:
            for resource in lister():
                if resource.uri == uri:
                    return list(resource.read())
        raise ResourceNotFound(uri)


# --------------------------------------------------------------------------- session state


@dataclass(frozen=True, slots=True)
class SessionOptions:
    """Server-wide switches; the defaults keep the session offline and read-only on disk.

    ``macro_store`` is the point-in-time macro store the macro tools read (``None``: no macro
    store, macro tools that need one refuse).  ``allow_network`` lets ``macro_fetch`` contact
    providers; it is off unless the operator passes ``--allow-network``.
    """

    macro_store: Path | None = None
    allow_network: bool = False
    max_runs: int = 32
    max_rows: int = 5_000
    client_ui: bool = False


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One recorded backtest kept in memory so agents can read tables and draw charts.

    ``view`` is the data the run saw (the research view when sealed), never the lockbox.
    """

    trial_id: str
    trial_seq: int
    dataset: str
    label: str
    strategy: dict[str, Any]
    config: Any
    result: Any
    instruments: dict[str, Any]
    view: Any
    summary: dict[str, Any]
    periods_per_year: int
    meta: dict[str, Any] = field(default_factory=dict)


class RunStore:
    """Bounded insertion-ordered map ``trial_id -> RunRecord`` (oldest evicted first)."""

    def __init__(self, limit: int) -> None:
        self.limit = max(1, limit)
        self._runs: OrderedDict[str, RunRecord] = OrderedDict()

    def add(self, record: RunRecord) -> None:
        self._runs[record.trial_id] = record
        self._runs.move_to_end(record.trial_id)
        while len(self._runs) > self.limit:
            self._runs.popitem(last=False)

    def get(self, trial_id: str) -> RunRecord | None:
        return self._runs.get(trial_id)

    def latest(self) -> RunRecord | None:
        return next(reversed(self._runs.values()), None)

    def __iter__(self) -> Iterator[RunRecord]:
        """Newest first."""
        return iter(list(reversed(self._runs.values())))

    def __len__(self) -> int:
        return len(self._runs)


def wire_list(items: Iterable[Any]) -> list[dict[str, Any]]:
    return [item.to_wire() for item in items]
