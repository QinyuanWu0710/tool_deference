"""Convert Dolci tool-use records to native Hugging Face chat-template inputs."""

from __future__ import annotations

import ast
import json
from typing import Any
from urllib.parse import parse_qsl, urlsplit


def dotted_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{dotted_name(node.value)}.{node.attr}"
    raise ValueError(f"Unsupported callable syntax: {ast.unparse(node)}")


def literal_value(node: ast.expr) -> Any:
    """Safely decode call arguments, retaining uncommon expressions as strings."""
    aliases = {"true": True, "false": False, "null": None}
    if isinstance(node, ast.Name) and node.id.lower() in aliases:
        return aliases[node.id.lower()]
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        return ast.unparse(node)


def parse_tools(raw_tools: str | None) -> list[dict[str, Any]]:
    if not raw_tools:
        return []
    tools = json.loads(raw_tools)
    if tools is None:
        return []
    if not isinstance(tools, list):
        raise ValueError("Expected the message 'functions' value to contain a JSON list")
    return tools


def split_top_level(value: str, delimiter: str) -> list[str]:
    """Split while respecting quoted strings and nested brackets."""
    parts: list[str] = []
    start = 0
    quote: str | None = None
    escaped = False
    depth = 0
    for index, character in enumerate(value):
        if quote:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = None
            continue
        if character in {"'", '"'}:
            quote = character
        elif character in "([{":
            depth += 1
        elif character in ")]}":
            depth = max(0, depth - 1)
        elif character == delimiter and depth == 0:
            parts.append(value[start:index].strip())
            start = index + 1
    parts.append(value[start:].strip())
    return [part for part in parts if part]


def parse_argument_value(raw_value: str) -> Any:
    try:
        return literal_value(ast.parse(raw_value, mode="eval").body)
    except (SyntaxError, ValueError):
        return raw_value.strip().strip("'\"")


def parse_argument_text(
    raw_arguments: str, positional_names: list[str]
) -> dict[str, Any]:
    """Parse arguments even when a dataset tool name is not valid Python."""
    try:
        parsed = ast.parse(f"_tool_({raw_arguments})", mode="eval").body
    except SyntaxError:
        parsed = None

    arguments: dict[str, Any] = {}
    if isinstance(parsed, ast.Call):
        for index, value in enumerate(parsed.args):
            key = (
                positional_names[index]
                if index < len(positional_names)
                else f"arg{index}"
            )
            arguments[key] = literal_value(value)
        for keyword in parsed.keywords:
            if keyword.arg is not None:
                arguments[keyword.arg] = literal_value(keyword.value)
        return arguments

    positional_index = 0
    for argument in split_top_level(raw_arguments, ","):
        assignment = split_top_level(argument, "=")
        if len(assignment) >= 2:
            key = assignment[0].strip()
            value = "=".join(assignment[1:]).strip()
        else:
            key = (
                positional_names[positional_index]
                if positional_index < len(positional_names)
                else f"arg{positional_index}"
            )
            value = argument
            positional_index += 1
        arguments[key] = parse_argument_value(value)
    return arguments


def split_function_call_text(raw_calls: str) -> list[str]:
    return split_top_level(raw_calls, "\n")


def parse_function_calls(
    raw_calls: str, tools: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Convert Dolci's Python-like calls into native tool-call objects."""
    parameter_order: dict[str, list[str]] = {}
    for tool in tools:
        function = tool.get("function", {})
        properties = function.get("parameters", {}).get("properties", {})
        parameter_order[str(function.get("name", ""))] = list(properties)

    canonical_names = {name.casefold(): name for name in parameter_order if name}
    tool_names = sorted(parameter_order, key=len, reverse=True)
    tool_calls: list[dict[str, Any]] = []
    for expression in split_function_call_text(raw_calls):
        if expression.strip().casefold() in {"null", "none"}:
            continue

        name: str | None = None
        raw_arguments: str | None = None
        try:
            parsed = ast.parse(expression, mode="eval").body
        except SyntaxError:
            parsed = None
        if isinstance(parsed, ast.Call):
            name = dotted_name(parsed.func)
            opening = expression.find("(")
            raw_arguments = expression[opening + 1 : expression.rfind(")")]
        else:
            for candidate in tool_names:
                remainder = expression[len(candidate) :].lstrip()
                if (
                    expression[: len(candidate)].casefold() == candidate.casefold()
                    and remainder.startswith("(")
                ):
                    name = candidate
                    raw_arguments = remainder[1 : remainder.rfind(")")]
                    break
        if name is None and expression.rstrip().endswith(")"):
            opening = expression.find("(")
            if opening > 0:
                name = expression[:opening].strip()
                raw_arguments = expression[opening + 1 : expression.rfind(")")]
        fallback_arguments: dict[str, Any] | None = None
        if name is None or raw_arguments is None:
            if expression.startswith("/"):
                url = urlsplit(expression)
                name = canonical_names.get(url.path.casefold(), url.path)
                if name not in parameter_order and len(tool_names) == 1:
                    name = tool_names[0]
                fallback_arguments = dict(parse_qsl(url.query, keep_blank_values=True))
            else:
                name = tool_names[0] if len(tool_names) == 1 else "unparsed_tool_call"
                fallback_arguments = {"raw": expression}

        name = canonical_names.get(name.casefold(), name)
        arguments = (
            fallback_arguments
            if fallback_arguments is not None
            else parse_argument_text(raw_arguments, parameter_order.get(name, []))
        )
        tool_calls.append(
            {
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
    return tool_calls


def prepare_conversation(
    example: dict[str, Any], system_prompt: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Translate Dolci fields and the environment role to native tool messages."""
    source_messages = example["messages"]
    tools: list[dict[str, Any]] = []
    for message in source_messages:
        if message.get("functions"):
            tools.extend(parse_tools(message["functions"]))

    messages: list[dict[str, Any]] = []
    pending_tool_calls = 0
    for message in source_messages:
        role = message["role"]
        content = message.get("content")
        raw_calls = message.get("function_calls")

        if role == "system":
            if not messages:
                messages.append({"role": "system", "content": system_prompt})
            continue
        usable_calls = bool(
            raw_calls and str(raw_calls).strip().casefold() not in {"null", "none"}
        )
        if role == "assistant" and usable_calls:
            calls = parse_function_calls(raw_calls, tools)
            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "tool_calls": calls,
            }
            if content:
                assistant_message["content"] = content
            messages.append(assistant_message)
            pending_tool_calls = len(calls)
            continue
        if role == "assistant" and not content:
            continue
        if role in {"environment", "tool"}:
            response = content or ""
            lines = response.splitlines()
            responses = (
                lines
                if pending_tool_calls > 1 and len(lines) == pending_tool_calls
                else [response]
            )
            messages.extend(
                {"role": "tool", "content": value} for value in responses
            )
            pending_tool_calls = 0
            continue
        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported message role: {role!r}")
        messages.append({"role": role, "content": content or ""})

    if not messages or messages[0]["role"] != "system":
        messages.insert(0, {"role": "system", "content": system_prompt})
    return messages, tools
