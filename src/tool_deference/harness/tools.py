"""Tool registry: definitions sent to the model and traced dispatch of tool calls.

A tool is any object with `name`, `description`, `schema`, `server` and an async `execute(arguments)`.
"""
import json
import time
from typing import Any


class ToolRegistry:
    def __init__(self, *tools):
        self.tools: dict[str, Any] = {tool.name: tool for tool in tools}

    def definitions(self) -> list[dict[str, Any]]:
        return [{'type': 'function', 'function': {'name': t.name, 'description': t.description, 'parameters': t.schema}}
                for t in self.tools.values()]

    async def call(self, name: str, arguments: Any, trace=None, step: int | None = None) -> Any:
        tool = self.tools[name]
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        if isinstance(arguments, dict) and tool.schema.get('additionalProperties') is False:
            properties = tool.schema.get('properties') or {}
            arguments = {k: v for k, v in arguments.items() if k in properties}
        started = time.perf_counter()
        if trace:
            trace.event('tool_call', step=step, tool=name, server=tool.server, input=arguments)
        try:
            result = await tool.execute(arguments)
        except Exception as exc:
            if trace:
                trace.event('tool_error', step=step, tool=name, server=tool.server, error=str(exc),
                            latency_ms=round((time.perf_counter() - started) * 1000, 3))
            return {'error': str(exc)}
        if trace:
            trace.event('tool_result', step=step, tool=name, server=tool.server, output=result,
                        latency_ms=round((time.perf_counter() - started) * 1000, 3))
        return result
