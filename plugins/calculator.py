"""Plugin: arithmetic with amounts, done in code instead of by the AI model."""

import ast
import json
import math
import operator
import re
from collections.abc import Callable

from langchain_core.tools import tool

from document_assistant.plugins import Plugin, PluginContext

MAX_EXPRESSION_CHARACTERS = 200
# Keeps a power from running for minutes or filling the memory.
MAX_EXPONENT = 100
# No household or business amount comes near this. Every step is checked
# against it, so a power of a power, such as ((9**99)**99)**99, is refused
# before it is computed instead of holding the server for minutes.
MAX_RESULT = 10**15
_TOO_LARGE = "The result is too large."

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
# 2026-11-26 would be read as a subtraction.
_DATE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}\.\d{1,2}\.\d{4}")


def _value(node: ast.AST) -> float:
    """The value of a parsed expression; only numbers and arithmetic are allowed."""
    if isinstance(node, ast.Expression):
        return _value(node.body)
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        return _bounded(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_value(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _value(node.left), _value(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise ValueError(f"The exponent may be at most {MAX_EXPONENT}.")
            # Estimated from the logarithm, before the power is worked out.
            if left != 0 and right * math.log10(abs(left)) > math.log10(MAX_RESULT):
                raise ValueError(_TOO_LARGE)
        return _bounded(_BINARY[type(node.op)](left, right))
    raise ValueError(
        "Only numbers, + - * / % ** and parentheses are allowed, for example "
        "(92 - 82) / 82 * 100."
    )


def _bounded(result: float) -> float:
    """The result of one step, if it is a real number of a sensible size."""
    if isinstance(result, complex):
        raise ValueError("The result is not a real number.")
    if not math.isfinite(result) or abs(result) > MAX_RESULT:
        raise ValueError(_TOO_LARGE)
    return result


def evaluate(expression: str) -> float:
    """Work out an arithmetic expression. Nothing but arithmetic is run."""
    if len(expression) > MAX_EXPRESSION_CHARACTERS:
        raise ValueError("The expression is too long.")
    if _DATE.search(expression):
        raise ValueError(
            "This holds a date. calculate is for amounts only and cannot work "
            "with dates."
        )
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as error:
        raise ValueError(
            "This is not an arithmetic expression. Write numbers with a decimal "
            "point and without currency, for example 184.60 + 92 * 12."
        ) from error
    try:
        return _value(tree)
    except ZeroDivisionError as error:
        raise ValueError("Division by zero.") from error
    except OverflowError as error:
        raise ValueError("The result is too large.") from error


def build_tools(context: PluginContext):
    @tool
    def calculate(expression: str) -> str:
        """Work out arithmetic with amounts exactly: sums, differences,
        percentages, a monthly price per year.

        Use this for every calculation with amounts instead of doing it in
        your head, for example the yearly cost of a monthly instalment
        (92 * 12), a price increase in percent ((92 - 82) / 82 * 100), or
        the total of several bills. It is for amounts only: never use it
        for dates, and never with a figure you assume, such as an
        exchange rate or a price that is in no document.

        Args:
            expression: The calculation with numbers only: decimal points,
                no thousands separators, no currency. Allowed are + - * /
                % ** and parentheses.
        """
        result = evaluate(expression)
        return json.dumps(
            {
                "expression": expression.strip(),
                "result": result,
                "rounded_to_cents": round(result, 2),
            }
        )

    return [calculate]


PLUGIN = Plugin(
    name="calculator",
    title="Calculator",
    description=(
        "Adds up bills, works out a price increase in percent, or turns a "
        "monthly amount into a yearly one. The numbers are calculated in "
        "code, not by the AI model, so they are exact."
    ),
    build_tools=build_tools,
    instructions=(
        "For any arithmetic with amounts (a sum, a difference, a percentage, "
        "monthly to yearly), call calculate with the numbers from the "
        "documents, the user, or a tool result, and state its result; never "
        "work amounts out yourself. Never use calculate for dates, and never "
        "with a figure you assume, such as an exchange rate."
    ),
)
