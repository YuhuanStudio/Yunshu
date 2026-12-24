"""Schemas for Anthropic's client-executed tools (``bash_*``, ``text_editor_*``, ``memory_*``).

These tools are declared by ``type`` and name only (``{"type": "bash_20250124", "name": "bash"}``): the
schema lives inside Claude, which was trained on it. A local model has no such training, so without a
schema it cannot produce a valid ``tool_use`` input. The gateway fills in the documented input schema and
a short description; the client still executes the tool and sends the ``tool_result`` back.
"""

from __future__ import annotations

import re
from typing import Any

_EDITOR_COMMANDS = ["view", "create", "str_replace", "insert", "undo_edit"]

BASH: dict[str, Any] = {
    "description": "Run commands in a bash shell. State (working directory, variables) persists between calls.",
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The bash command to run."},
            "restart": {
                "type": "boolean",
                "description": "Set true to restart the shell.",
            },
        },
    },
}

TEXT_EDITOR: dict[str, Any] = {
    "description": (
        "View, create and edit text files. `view` shows a file (optionally a line range) or lists a directory; "
        "`create` writes `file_text`; `str_replace` replaces the exact text `old_str` with `new_str`; "
        "`insert` adds `insert_text` after line `insert_line`."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "enum": _EDITOR_COMMANDS},
            "path": {
                "type": "string",
                "description": "Absolute path of the file or directory.",
            },
            "file_text": {"type": "string", "description": "Content for `create`."},
            "old_str": {
                "type": "string",
                "description": "Exact text to replace (`str_replace`).",
            },
            "new_str": {
                "type": "string",
                "description": "Replacement text (`str_replace`).",
            },
            "insert_line": {
                "type": "integer",
                "description": "Line after which to insert (`insert`).",
            },
            "insert_text": {
                "type": "string",
                "description": "Text to insert (`insert`).",
            },
            "view_range": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "[start, end] line numbers for `view`; end -1 means to the end.",
            },
        },
        "required": ["command", "path"],
    },
}

MEMORY: dict[str, Any] = {
    "description": (
        "Store and retrieve information across conversations in the /memories directory: "
        "`view`, `create`, `str_replace`, `insert`, `delete`, `rename`."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "enum": ["view", "create", "str_replace", "insert", "delete", "rename"],
            },
            "path": {"type": "string"},
            "file_text": {"type": "string"},
            "old_str": {"type": "string"},
            "new_str": {"type": "string"},
            "insert_line": {"type": "integer"},
            "insert_text": {"type": "string"},
            "old_path": {"type": "string"},
            "new_path": {"type": "string"},
            "view_range": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["command"],
    },
}

COMPUTER: dict[str, Any] = {
    "description": "Control the client's computer display. Coordinates are pixels; execute actions on the client and return screenshots as tool results.",
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "key",
                    "type",
                    "mouse_move",
                    "left_click",
                    "left_click_drag",
                    "right_click",
                    "middle_click",
                    "double_click",
                    "screenshot",
                    "cursor_position",
                    "scroll",
                    "triple_click",
                    "left_mouse_down",
                    "left_mouse_up",
                    "hold_key",
                    "wait",
                ],
            },
            "text": {"type": "string"},
            "coordinate": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 2,
                "maxItems": 2,
            },
            "scroll_direction": {
                "type": "string",
                "enum": ["up", "down", "left", "right"],
            },
            "scroll_amount": {"type": "integer", "minimum": 0},
            "duration": {"type": "number", "minimum": 0},
        },
        "required": ["action"],
    },
}

_FAMILIES = (
    (re.compile(r"^computer_\d+$"), COMPUTER),
    (re.compile(r"^bash_\d+$"), BASH),
    (re.compile(r"^text_editor_\d+$"), TEXT_EDITOR),
    (re.compile(r"^memory_\d+$"), MEMORY),
)


def schema_for(tool_type: str | None) -> dict | None:
    """``{"description", "input_schema"}`` for a client-executed Anthropic tool type, else None."""
    for pat, spec in _FAMILIES:
        if tool_type and pat.match(tool_type):
            import copy

            result = copy.deepcopy(spec)
            if (
                tool_type.startswith("text_editor_")
                and tool_type >= "text_editor_20250429"
            ):
                result["input_schema"]["properties"]["command"]["enum"].remove(
                    "undo_edit"
                )
            if tool_type == "computer_20241022":
                result["input_schema"]["properties"]["action"]["enum"] = [
                    "key",
                    "type",
                    "mouse_move",
                    "left_click",
                    "left_click_drag",
                    "right_click",
                    "middle_click",
                    "double_click",
                    "screenshot",
                    "cursor_position",
                ]
            elif tool_type.startswith("computer_") and tool_type >= "computer_20251124":
                result["input_schema"]["properties"]["action"]["enum"].append("zoom")
                result["input_schema"]["properties"]["region"] = {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 4,
                    "maxItems": 4,
                }
            return result
    return None


# ``computer_toolset_20260801``: one entry declares 17 member tools, each called by its own name;
# the reply's tool_use block names the toolset (docs: computer use tool, "toolset").
COMPUTER_TOOLSET = "computer_toolset_20260801"
_XY = {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}
_TEXT = {"type": "string"}
_CLICK: tuple[dict, list[str]] = ({"coordinate": _XY, "text": _TEXT}, [])
_NONE: tuple[dict, list[str]] = ({}, [])
_DURATION = {"type": "number", "minimum": 0, "maximum": 300}
_MEMBERS: dict[str, tuple[str, tuple[dict, list[str]]]] = {
    "screenshot": ("Capture the whole display; returns an image.", _NONE),
    "zoom": (
        "Capture a region [x0, y0, x1, y1] at full resolution; returns an image.",
        (
            {
                "region": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 4,
                    "maxItems": 4,
                }
            },
            ["region"],
        ),
    ),
    "left_click": ("Left click at coordinate, or where the cursor is.", _CLICK),
    "right_click": ("Right click.", _CLICK),
    "middle_click": ("Middle click.", _CLICK),
    "double_click": ("Double click.", _CLICK),
    "triple_click": ("Triple click.", _CLICK),
    "left_click_drag": (
        "Press at start_coordinate, drag to coordinate, release.",
        (
            {"start_coordinate": _XY, "coordinate": _XY, "text": _TEXT},
            ["start_coordinate", "coordinate"],
        ),
    ),
    "mouse_move": ("Move the cursor.", ({"coordinate": _XY}, ["coordinate"])),
    "left_mouse_down": ("Press the left button.", _NONE),
    "left_mouse_up": ("Release the left button.", _NONE),
    "cursor_position": ("Report the cursor position.", _NONE),
    "scroll": (
        "Scroll.",
        (
            {
                "scroll_direction": {
                    "type": "string",
                    "enum": ["up", "down", "left", "right"],
                },
                "scroll_amount": {"type": "integer", "minimum": 0},
                "coordinate": _XY,
                "text": _TEXT,
            },
            ["scroll_direction", "scroll_amount"],
        ),
    ),
    "type": ("Type text at the current focus.", ({"text": _TEXT}, ["text"])),
    "key": (
        "Press a key or a +-joined combination.",
        (
            {
                "text": _TEXT,
                "repeat": {"type": "integer", "minimum": 1, "maximum": 100},
            },
            ["text"],
        ),
    ),
    "hold_key": (
        "Hold a key for duration seconds.",
        ({"text": _TEXT, "duration": _DURATION}, ["text", "duration"]),
    ),
    "wait": ("Pause for duration seconds.", ({"duration": _DURATION}, ["duration"])),
}
_OLD_FIELDS = (
    "name",
    "display_width_px",
    "display_height_px",
    "display_number",
    "enable_zoom",
)


def expand_toolsets(tools: list) -> list:
    """``tools`` with every ``computer_toolset_20260801`` entry replaced by its enabled members (each
    carrying ``toolset_name``). Raises ``ValueError`` where the reference refuses the request."""
    if not any(t.type == COMPUTER_TOOLSET for t in tools):
        return tools
    out = []
    for tool in tools:
        if tool.type != COMPUTER_TOOLSET:
            out.append(tool)
            continue
        extra = tool.model_extra or {}
        given = [f for f in _OLD_FIELDS if f in extra or (f == "name" and tool.name)]
        if given:
            raise ValueError(
                f"tools: {COMPUTER_TOOLSET} does not take {', '.join(given)}"
            )
        configs = extra.get("configs") or {}
        unknown = sorted(set(configs) - set(_MEMBERS))
        if unknown:
            raise ValueError(f"tools: unknown computer toolset member {unknown[0]!r}")
        for name, (description, (properties, required)) in _MEMBERS.items():
            if (configs.get(name) or {}).get("enabled", True) is False:
                continue
            out.append(
                type(tool)(
                    name=name,
                    description=description,
                    input_schema={
                        "type": "object",
                        "properties": properties,
                        "required": required,
                    },
                    toolset_name="computer",
                )
            )
    names = [t.name for t in out if t.name]
    clash = sorted({n for n in names if n in _MEMBERS and names.count(n) > 1})
    if clash or any(t.name == "computer" for t in out):
        raise ValueError(
            f"tools: {COMPUTER_TOOLSET} cannot be declared with another computer tool "
            f"or a tool named {(clash or ['computer'])[0]!r}"
        )
    return out


def toolset_members(tools: list | None) -> dict[str, str]:
    """``{tool name: toolset name}`` of the expanded members among ``tools``."""
    found = {}
    for t in tools or []:
        toolset = (getattr(t, "model_extra", None) or {}).get("toolset_name")
        if toolset:
            found[t.name] = toolset
    return found


def fill_client_tool_schemas(tools: list | None) -> bool:
    """Give schema-less ``bash_*`` / ``text_editor_*`` / ``memory_*`` tools their schema, in place.

    Returns True when something changed. Tools that already carry an ``input_schema`` are left alone.
    """
    changed = False
    for t in tools or []:
        spec = schema_for(getattr(t, "type", None))
        if spec is not None and not getattr(t, "input_schema", None):
            import copy

            t.input_schema = copy.deepcopy(spec["input_schema"])
            if str(getattr(t, "type", "")).startswith("computer_"):
                t.description = (
                    (t.description or spec["description"])
                    + f" Display: {getattr(t, 'display_width_px', '?')} x {getattr(t, 'display_height_px', '?')} pixels, display {getattr(t, 'display_number', 1)}."
                )
            if (
                str(getattr(t, "type", "")).startswith("computer_")
                and "zoom" in t.input_schema["properties"]["action"]["enum"]
                and not getattr(t, "enable_zoom", False)
            ):
                t.input_schema["properties"]["action"]["enum"].remove("zoom")
            if str(getattr(t, "type", "")).startswith("text_editor_") and getattr(
                t, "max_characters", None
            ):
                t.description = (
                    (t.description or spec["description"])
                    + f" View results are limited to {t.max_characters} characters by the client."
                )
            if not getattr(t, "description", None):
                t.description = spec["description"]
            changed = True
    return changed
