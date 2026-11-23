# Plugins

Each `.py` file in this folder is a plugin: it adds tools to the chat without
changing the app. The app reads the folder again whenever a file is added,
changed, or deleted, so no restart is needed. Users switch installed plugins
on and off for their account on the **Tools** page.

| File | Tool | What it does |
|---|---|---|
| `calculator.py` | `calculate` | Arithmetic with amounts, done in code |
| `currency.py` | `convert_currency` | An amount in another currency, at the ECB reference rate from frankfurter.dev (only the currency codes are sent) |

## Write one

```python
from langchain_core.tools import tool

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
```

- `name`: lower-case letters, digits, underscores; unique among plugins.
- `title`, `description`: shown on the Tools page, as written.
- `build_tools(context)`: returns LangChain tools. It is called for every
  question, so it can use `context.today` and `context.language`.
- `instructions`: added to the chat's instructions while the plugin is on.
  Say when the tool must be called, and when not.
- `internet`: if a tool contacts a service, say which one and what is sent.
  The Tools page shows it.

## What the app does with a plugin's tools

- **Personal data.** The AI model only sees placeholders such as `[IBAN_1]`.
  A tool that needs the real value calls `context.unmask(text)`. Every result
  is masked again before it goes back to the model, so a plugin cannot leak
  personal data to the model by accident. Do not send unmasked values to a
  service on the internet.
- **Errors.** Whatever a tool raises becomes a failed tool call that the
  model can read; it never stops an answer. Raise `ValueError` with a message
  that tells the model what to do instead.
- **Results** are cut to 4,000 characters and cleaned of instruction-like
  text, like the results of the built-in tools.
- **Names.** A tool cannot take the name of a built-in tool or of another
  plugin's tool; the Tools page reports the clash.
- **A file that cannot be loaded** is reported on the Tools page and
  skipped. Files that start with `_` are ignored, so helpers can live here.

## Trust

A plugin is Python code and runs with the rights of the app: it can read
the database key and the letters. Put only files you trust into this folder.
That is why plugins are installed as files by whoever runs the server, and
not uploaded through the web page.

To keep plugins somewhere else, set `HAUSKOMPASS_PLUGIN_DIRECTORY` in `.env`.
