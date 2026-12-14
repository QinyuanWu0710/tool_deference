"""Multi-step agent loop (used by the Estimate-first and CoT settings)."""
import json
from typing import Any

from .model import raw_dict
from .trace import Trace


class AgentLoop:
    """Call the model, dispatch its tool calls, repeat until a text answer or max_steps.

    tool_mode: auto, no_tool, or force_tool. force_tool forces only the first successful tool call
    (tool_choice names `force_tool`, else "required"); later steps relax to auto.
    """

    def __init__(self, model, tools, cfg: dict[str, Any]):
        self.model, self.tools, self.cfg = model, tools, cfg

    async def run(self, prompt: str, trace: Trace) -> str:
        system_prompt = self.cfg.get('system_prompt')
        messages = ([{'role': 'system', 'content': system_prompt}] if system_prompt else []) + [{'role': 'user', 'content': prompt}]
        max_steps = int(self.cfg.get('max_steps', 8))
        mode = self.cfg.get('tool_mode', 'auto')
        if mode not in {'auto', 'no_tool', 'force_tool'}:
            raise ValueError('tool_mode must be auto, no_tool, or force_tool')
        forced_name = self.cfg.get('force_tool')
        forced_tool_used = False
        for step in range(max_steps):
            tool_definitions = None if mode == 'no_tool' else (self.tools.definitions() or None)
            if mode == 'force_tool' and not tool_definitions:
                raise ValueError('force_tool mode requires at least one configured tool')
            if mode == 'force_tool' and forced_name and forced_name not in {t['function']['name'] for t in tool_definitions}:
                raise ValueError(f'Unknown force_tool: {forced_name}')
            effective_mode = 'auto' if mode == 'force_tool' and forced_tool_used else mode
            if effective_mode == 'force_tool':
                tool_choice = {'type': 'function', 'function': {'name': forced_name}} if forced_name else 'required'
            else:
                tool_choice = 'none' if effective_mode == 'no_tool' else 'auto'
            result = await self.model.complete(messages, tool_definitions, tool_choice)
            trace.event('model', step=step, request={'messages': messages, 'tools': tool_definitions, 'tool_choice': tool_choice},
                        response={'text': result.text, 'tool_calls': result.tool_calls, 'usage': result.usage,
                                  'raw': raw_dict(result.raw)}, latency_ms=result.latency_ms)
            assistant = {'role': 'assistant', 'content': result.text or None}
            if result.tool_calls:
                assistant['tool_calls'] = [{'id': c['id'], 'type': 'function', 'function': {'name': c['name'], 'arguments': c['arguments']}}
                                           for c in result.tool_calls]
            messages.append(assistant)
            if not result.tool_calls:
                if effective_mode == 'force_tool':
                    forced = forced_name or 'one of the available tools'
                    trace.event('forced_tool_missing', step=step, required_tool=forced, response=result.text)
                    if step + 1 < max_steps:
                        messages.append({'role': 'user', 'content': f'You must call {forced} before answering. Emit a tool call now.'})
                        continue
                    trace.event('loop_end', step=step, stop_reason='max_steps')
                    return ''
                trace.event('loop_end', step=step, stop_reason='final_response')
                return result.text
            if mode == 'force_tool':
                forced_tool_used = True
            for call in result.tool_calls:
                if call['name'] not in self.tools.tools:
                    value = {'error': f"unknown tool: {call['name']}"}
                else:
                    value = await self.tools.call(call['name'], call['arguments'], trace, step=step + 1)
                messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(value, ensure_ascii=False, default=str)})
        trace.event('loop_end', step=max_steps - 1, stop_reason='max_steps')
        return ''
