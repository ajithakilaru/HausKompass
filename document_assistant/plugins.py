"""Plugins: functions for the chat that are added as files, without changing the app.

A plugin is one Python file in the `plugins/` folder next to `app.py`. It
defines a module-level `PLUGIN`:

    from langchain_core.tools import tool
    from document_assistant.plugins import Plugin, PluginContext

    def build_tools(context: PluginContext):
        @tool
        def shout(text: str) -> str:
            \"\"\"Write a text in capital letters.\"\"\"
            return text.upper()
        return [shout]

    PLUGIN = Plugin(
        name="shout",
        title="Capital letters",
        description="Writes a text in capital letters.",
        build_tools=build_tools,
        instructions="Call shout when the user asks for capital letters.",
    )

The folder is read again whenever its files change, so a plugin that is
added, edited, or deleted is picked up without a restart. A file that
cannot be loaded is reported and skipped; it never stops the chat.

Plugins are code and run with the rights of the app. Only whoever runs the
server puts files into the folder; users of the app switch the installed
plugins on and off for their account on the Tools page.
"""

import importlib.util
import os
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from threading import Lock

from langchain_core.tools import BaseTool, StructuredTool

# Set in `.env` to keep plugins somewhere else.
PLUGIN_DIRECTORY_VARIABLE = "HAUSKOMPASS_PLUGIN_DIRECTORY"
DEFAULT_PLUGIN_DIRECTORY = Path(__file__).resolve().parent.parent / "plugins"
# A tool result is part of a prompt; a plugin cannot flood it.
MAX_RESULT_CHARACTERS = 4000
_NAME = re.compile(r"[a-z][a-z0-9_]{1,39}")


@dataclass(frozen=True)
class PluginContext:
    """What a plugin's tools may use from the chat they are built for."""

    today: date
    # The code of the answer's language, such as "de"; None for the question's.
    language: str | None
    # The model writes placeholders such as [IBAN_1] for personal data.
    # unmask gives the real value; mask hides personal data in a text.
    mask: Callable[[str], str]
    unmask: Callable[[str], str]


@dataclass(frozen=True)
class Plugin:
    # A short identifier: lower-case letters, digits, underscores.
    name: str
    # Shown on the Tools page.
    title: str
    description: str
    build_tools: Callable[[PluginContext], Sequence[BaseTool]]
    # Added to the chat's instructions while the plugin is on: when to call
    # its tools.
    instructions: str = ""
    # If a tool contacts a service on the internet: which one, and what is
    # sent. Shown on the Tools page, so the user can decide.
    internet: str = ""


@dataclass(frozen=True)
class PluginProblem:
    """A plugin file, or one of its tools, that could not be used."""

    file: str
    message: str


def plugin_directory() -> Path:
    configured = os.getenv(PLUGIN_DIRECTORY_VARIABLE, "").strip()
    return Path(configured) if configured else DEFAULT_PLUGIN_DIRECTORY


def _load_file(path: Path) -> Plugin:
    # A name of its own, so plugins cannot shadow each other or the app.
    module_name = f"hauskompass_plugin_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"{path.name} cannot be loaded as a Python module.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    plugin = getattr(module, "PLUGIN", None)
    if not isinstance(plugin, Plugin):
        raise TypeError("The file defines no PLUGIN = Plugin(...).")
    if not _NAME.fullmatch(plugin.name):
        raise ValueError(
            f"The plugin name {plugin.name!r} must be lower-case letters, "
            "digits, and underscores."
        )
    if not plugin.title.strip() or not plugin.description.strip():
        raise ValueError("A plugin needs a title and a description.")
    return plugin


# What the folder held when it was last read: (file name, changed, size) of
# every plugin file, with the result of loading them.
_loaded: tuple[tuple, list[tuple[str, Plugin]], list[PluginProblem]] | None = None
_lock = Lock()


def load_plugins(
    directory: Path | None = None,
) -> tuple[list[tuple[str, Plugin]], list[PluginProblem]]:
    """The plugins in the folder as (file name, plugin), and what failed.

    Files are loaded again only when the folder's contents have changed.
    """
    global _loaded
    directory = directory or plugin_directory()
    files = (
        sorted(
            path
            for path in directory.glob("*.py")
            if not path.name.startswith(("_", "."))
        )
        if directory.is_dir()
        else []
    )
    state = (
        str(directory),
        *((path.name, path.stat().st_mtime_ns, path.stat().st_size) for path in files),
    )
    with _lock:
        if _loaded is not None and _loaded[0] == state:
            return _loaded[1], _loaded[2]
        plugins: list[tuple[str, Plugin]] = []
        problems: list[PluginProblem] = []
        for path in files:
            try:
                plugin = _load_file(path)
            # A plugin is foreign code: whatever it raises, the app goes on.
            except Exception as error:  # noqa: BLE001
                problems.append(
                    PluginProblem(path.name, f"{type(error).__name__}: {error}")
                )
                continue
            if any(plugin.name == other.name for _, other in plugins):
                problems.append(
                    PluginProblem(
                        path.name, f"Another plugin is already called {plugin.name!r}."
                    )
                )
                continue
            plugins.append((path.name, plugin))
        _loaded = (state, plugins, problems)
        return plugins, problems


def _guarded(plugin_tool: BaseTool, context: PluginContext) -> BaseTool:
    """The tool with a safe result: text, masked, bounded; errors the model can read."""

    def run(**arguments) -> str:
        try:
            result = plugin_tool.invoke(arguments)
        # Whatever a plugin raises becomes a failed tool call, not a crash.
        except Exception as error:
            raise ValueError(f"{type(error).__name__}: {error}") from error
        # Personal data a plugin looked up must not reach the model unmasked.
        return context.mask(str(result))[:MAX_RESULT_CHARACTERS]

    return StructuredTool.from_function(
        func=run,
        name=plugin_tool.name,
        description=plugin_tool.description,
        args_schema=plugin_tool.args_schema,
    )


def build_plugin_tools(
    file: str, plugin: Plugin, context: PluginContext, taken: set[str]
) -> tuple[list[BaseTool], list[PluginProblem]]:
    """The plugin's tools for one chat. taken are tool names already in use."""
    try:
        tools = list(plugin.build_tools(context))
    except Exception as error:  # noqa: BLE001
        return [], [PluginProblem(file, f"{type(error).__name__}: {error}")]
    built: list[BaseTool] = []
    problems: list[PluginProblem] = []
    for plugin_tool in tools:
        if not isinstance(plugin_tool, BaseTool):
            problems.append(PluginProblem(file, "build_tools returned something that is no tool."))
        elif plugin_tool.name in taken:
            problems.append(
                PluginProblem(file, f"A tool called {plugin_tool.name!r} exists already.")
            )
        else:
            taken.add(plugin_tool.name)
            built.append(_guarded(plugin_tool, context))
    return built, problems
