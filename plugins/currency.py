"""Plugin: amounts in another currency, at the reference rate of the European
Central Bank.

The rates come from the Frankfurter API (https://frankfurter.dev), which
republishes the ECB's daily reference rates, free and without a key. Only
the two currency codes are sent, for example
https://api.frankfurter.dev/v1/latest?base=EUR&symbols=TRY. The amount
stays on this computer and is multiplied here.
"""

import json
import re
import urllib.error
import urllib.parse
import urllib.request

from langchain_core.tools import tool

from document_assistant.plugins import Plugin, PluginContext

API_URL = "https://api.frankfurter.dev/v1/latest"
API_TIMEOUT_SECONDS = 8
_CODE = re.compile(r"[A-Z]{3}")


def fetch_rate(base: str, target: str) -> tuple[float, str]:
    """The reference rate from base to target and the day it is from."""
    query = urllib.parse.urlencode({"base": base, "symbols": target})
    request = urllib.request.Request(
        f"{API_URL}?{query}",
        headers={"Accept": "application/json", "User-Agent": "document-assistant"},
    )
    try:
        with urllib.request.urlopen(request, timeout=API_TIMEOUT_SECONDS) as response:
            payload = json.load(response)
        return float(payload["rates"][target]), str(payload["date"])
    except urllib.error.HTTPError as error:
        # The service answers 404 for a currency it has no rate for.
        raise ValueError(
            f"There is no reference rate for {base} to {target}. The European "
            "Central Bank publishes rates for about 30 currencies; say that "
            "this one is not among them."
        ) from error
    except (urllib.error.URLError, TimeoutError, KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "The exchange-rate service could not be reached. Say that you "
            "could not look up the rate."
        ) from error


def _code(currency: str) -> str:
    code = currency.strip().upper()
    if not _CODE.fullmatch(code):
        raise ValueError(
            f"{currency!r} is not a currency code. Use three letters such as "
            "EUR, USD, TRY, or PLN."
        )
    return code


def build_tools(context: PluginContext, fetch=fetch_rate):
    @tool
    def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
        """Convert an amount into another currency at the latest reference
        rate of the European Central Bank, looked up on the internet.

        Use this when the user asks what an amount is in another currency,
        for example "How much is this bill in Turkish lira?".

        Args:
            amount: The amount to convert, as a number.
            from_currency: The currency of the amount, as a three-letter
                code such as EUR.
            to_currency: The currency to convert into, such as USD, TRY,
                or PLN.
        """
        base, target = _code(from_currency), _code(to_currency)
        if base == target:
            raise ValueError("Both currencies are the same.")
        rate, day = fetch(base, target)
        return json.dumps(
            {
                "amount": amount,
                "from": base,
                "to": target,
                "rate": rate,
                "rate_date": day,
                "result": round(amount * rate, 2),
                "source": "Reference rate of the European Central Bank, via frankfurter.dev",
                "note": (
                    "A reference rate. A bank or card charges its own rate and "
                    "fees, so the real amount differs."
                ),
            }
        )

    return [convert_currency]


PLUGIN = Plugin(
    name="currency",
    title="Currency converter",
    description=(
        "Tells what an amount from a letter is in another currency, at the "
        "daily reference rate of the European Central Bank."
    ),
    build_tools=build_tools,
    instructions=(
        "When the user asks for an amount in another currency, call "
        "convert_currency; give the result with the rate and its date, and "
        "say that it is a reference rate and that banks charge their own."
    ),
    internet=(
        "Asks frankfurter.dev for the exchange rate. Only the two currency "
        "codes are sent; the amount is not."
    ),
)
