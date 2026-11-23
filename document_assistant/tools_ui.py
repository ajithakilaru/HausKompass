"""The Tools page: switch the chat's tools and plugins on and off."""

import streamlit as st

from document_assistant import database
from document_assistant.i18n import t
from document_assistant.plugins import plugin_directory
from document_assistant.tool_registry import (
    BUILT_IN_TOOLS,
    installed_plugins,
    plugin_key,
    set_switched_on,
    switched_off,
    tool_key,
)

PLUGIN_EXAMPLE = '''from langchain_core.tools import tool

from document_assistant.plugins import Plugin, PluginContext


def build_tools(context: PluginContext):
    @tool
    def shout(text: str) -> str:
        """Write a text in capital letters."""
        return text.upper()

    return [shout]


PLUGIN = Plugin(
    name="shout",
    title="Capital letters",
    description="Writes a text in capital letters.",
    build_tools=build_tools,
    instructions="Call shout when the user asks for capital letters.",
)
'''


def _save(key: str) -> None:
    try:
        set_switched_on(key, bool(st.session_state[f"switch_{key}"]))
    except database.Error as error:
        st.session_state.tools_notice = t("Could not save the setting: {error}", error=error)


def _switch(key: str, off: set[str]) -> None:
    widget_key = f"switch_{key}"
    # The saved setting decides, also after it was changed on another device.
    st.session_state[widget_key] = key not in off
    st.toggle(
        t("On"),
        key=widget_key,
        on_change=_save,
        args=(key,),
        label_visibility="collapsed",
    )


def _internet(what: str) -> None:
    if what:
        st.caption(":material/public: " + t("Uses the internet: {what}", what=t(what)))


def render_tools_page() -> None:
    st.title(t("Tools"))
    st.caption(
        t(
            "The assistant calls these tools while it answers a question. "
            "Switch off what it should not use. A change applies to your "
            "account from the next question on."
        )
    )
    try:
        off = switched_off()
    except database.Error as error:
        st.error(t("Could not load the tool settings: {error}", error=error))
        return
    if notice := st.session_state.pop("tools_notice", None):
        st.warning(notice)
    plugins, problems = installed_plugins()

    tool_count = len(BUILT_IN_TOOLS) + sum(len(names) for _, _, names in plugins)
    on_count = sum(tool_key(tool.name) not in off for tool in BUILT_IN_TOOLS) + sum(
        len(names) for _, plugin, names in plugins if plugin_key(plugin.name) not in off
    )
    st.markdown(
        "**" + t("{on} of {total} tools are on", on=on_count, total=tool_count) + "**"
    )

    st.subheader(t("Built-in tools"))
    for tool in BUILT_IN_TOOLS:
        with st.container(border=True):
            text_column, switch_column = st.columns([6, 1], vertical_alignment="center")
            with text_column:
                st.markdown(f"**`{tool.name}`**  \n{t(tool.description)}")
                _internet(tool.internet)
            with switch_column:
                _switch(tool_key(tool.name), off)

    st.subheader(t("Plugins"))
    st.caption(
        t(
            "Plugins add functions to the chat. Each is a file in the folder "
            "`{folder}`. Whoever runs the app adds or removes files there; "
            "they are found without a restart, and you switch them on or off "
            "here.",
            folder=plugin_directory().name,
        )
    )
    if not plugins:
        st.info(t("No plugins are installed."))
    for file, plugin, names in plugins:
        with st.container(border=True):
            text_column, switch_column = st.columns([6, 1], vertical_alignment="center")
            with text_column:
                # A plugin brings its own texts; they are shown as written.
                st.markdown(f"**{plugin.title}**  \n{plugin.description}")
                st.caption(
                    t(
                        "File: `{file}` · Tools: {tools}",
                        file=file,
                        tools=", ".join(f"`{name}`" for name in names) or "–",
                    )
                )
                if plugin.internet:
                    st.caption(
                        ":material/public: "
                        + t("Uses the internet: {what}", what=plugin.internet)
                    )
            with switch_column:
                _switch(plugin_key(plugin.name), off)
    for problem in problems:
        st.warning(
            t(
                "Could not be used: `{file}`. {message}",
                file=problem.file,
                message=problem.message,
            ),
            icon=":material/extension_off:",
        )
    st.button(t("Look for new plugins"), icon=":material/refresh:")
    with st.expander(t("How to write a plugin"), icon=":material/code:"):
        st.markdown(
            t(
                "A plugin is one Python file that defines `PLUGIN`. Save this "
                "example as `{folder}/shout.py` and it appears on this page; "
                "delete the file and it is gone. Plugins are code and run "
                "with the rights of the app, so install only files you trust.",
                folder=plugin_directory().name,
            )
        )
        st.code(PLUGIN_EXAMPLE, language="python")
