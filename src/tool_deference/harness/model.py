"""OpenAI-compatible model client for Chat Completions (vLLM) and the Responses API (GPT)."""
import time
import warnings
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelResult:
    text: str = ''
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    raw: Any = None
    latency_ms: float = 0.0


def generation_params(model_name: str, temperature: float = 0.0) -> tuple[dict, dict]:
    """Request params and trace metadata for non-thinking generation.

    GPT models: reasoning effort none and no temperature. Open models: the given temperature
    and enable_thinking=false in the chat template.
    """
    name = model_name.lower().replace('_', '-').split('/')[-1]
    if name.startswith('gpt-oss'):
        raise ValueError('GPT-OSS cannot disable reasoning; use a non-thinking model.')
    if name.startswith('gpt-'):
        return {'reasoning_effort': 'none'}, {'reasoning_effort': 'none'}
    return ({'temperature': temperature, 'extra_body': {'chat_template_kwargs': {'enable_thinking': False}}},
            {'reasoning_effort': None, 'enable_thinking': False})


def raw_dict(raw: Any) -> Any:
    """The SDK response as a JSON-able value for the trace."""
    if raw is None:
        return None
    dump = getattr(raw, 'model_dump', None)
    if callable(dump):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                return dump(mode='json')
        except Exception:
            pass
    try:
        return repr(raw)
    except Exception:
        return f'<unrepresentable {type(raw).__name__}>'


def _usage(response: Any) -> dict[str, int]:
    usage = getattr(response, 'usage', None)
    if not usage:
        return {}
    for keys in (('input_tokens', 'output_tokens', 'total_tokens'),
                 ('prompt_tokens', 'completion_tokens', 'total_tokens')):
        if all(getattr(usage, k, None) is not None for k in keys):
            return {'prompt_tokens': getattr(usage, keys[0]), 'completion_tokens': getattr(usage, keys[1]),
                    'total_tokens': getattr(usage, keys[2])}
    return {}


def responses_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Chat Completions tool definitions to the flat Responses API shape."""
    out = []
    for tool in tools or []:
        fn = tool.get('function', tool)
        out.append({'type': 'function', 'name': fn.get('name'), 'description': fn.get('description', ''),
                    'parameters': fn.get('parameters') or {'type': 'object', 'properties': {}}})
    return out


def responses_tool_choice(tool_choice: Any) -> Any:
    """Harness tool_choice ("auto"/"none"/"required"/{"name": X}) to the Responses API shape."""
    if tool_choice in ('none', 'required'):
        return tool_choice
    if isinstance(tool_choice, dict) and tool_choice.get('name'):
        return {'type': 'function', 'name': tool_choice['name']}
    return None


def responses_input(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chat Completions history to Responses API input items."""
    items = []
    for message in messages:
        role = message.get('role')
        if role == 'tool':
            items.append({'type': 'function_call_output', 'call_id': message.get('tool_call_id'),
                          'output': message.get('content', '') or ''})
        elif role == 'assistant' and message.get('tool_calls'):
            if message.get('content'):
                items.append({'role': 'assistant', 'content': message['content']})
            for call in message['tool_calls']:
                function = call.get('function', {})
                items.append({'type': 'function_call', 'call_id': call.get('id'),
                              'name': function.get('name'), 'arguments': function.get('arguments', '{}')})
        else:
            item = dict(message)
            if role == 'assistant' and item.get('content') is None:
                item['content'] = ''
            items.append(item)
    return items


class OpenAIModel:
    """One served model behind an OpenAI-compatible endpoint."""

    def __init__(self, name: str, base_url: str | None, api_key: str | None = None,
                 api_mode: str = 'chat_completions', params: dict | None = None,
                 timeout: float = 1200.0, max_retries: int | None = None):
        from openai import AsyncOpenAI
        if api_mode not in ('chat_completions', 'responses'):
            raise ValueError('api_mode must be chat_completions or responses')
        self.name, self.base_url, self.api_mode = name, base_url, api_mode
        self.params = params or {}
        self.client = AsyncOpenAI(api_key=api_key or None, base_url=base_url, timeout=float(timeout))
        if max_retries is not None:
            self.client.max_retries = max_retries

    async def complete(self, messages, tools=None, tool_choice=None) -> ModelResult:
        started = time.perf_counter()
        if self.api_mode == 'responses':
            return await self._complete_responses(messages, tools, tool_choice, started)
        kwargs = {k: v for k, v in self.params.items() if v is not None}
        if tools:
            kwargs['tools'] = tools
            kwargs['tool_choice'] = tool_choice or 'auto'
        response = await self.client.chat.completions.create(model=self.name, messages=messages, **kwargs)
        message = response.choices[0].message
        calls = [{'id': c.id, 'name': c.function.name, 'arguments': c.function.arguments}
                 for c in (getattr(message, 'tool_calls', None) or [])]
        usage = {}
        if response.usage:
            usage = {k: getattr(response.usage, k) for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')
                     if getattr(response.usage, k, None) is not None}
        return ModelResult(message.content or '', calls, usage, response, round((time.perf_counter() - started) * 1000, 3))

    async def _complete_responses(self, messages, tools, tool_choice, started) -> ModelResult:
        params = {k: v for k, v in self.params.items() if v is not None}
        for key in ('max_completion_tokens', 'max_tokens'):
            if key in params:
                params.setdefault('max_output_tokens', params.pop(key))
        if 'reasoning_effort' in params:
            params.setdefault('reasoning', {})['effort'] = params.pop('reasoning_effort')
        kwargs = {'model': self.name, 'input': responses_input(messages), 'tools': responses_tools(tools)}
        choice = responses_tool_choice(tool_choice)
        if choice is not None:
            kwargs['tool_choice'] = choice
        if params:
            kwargs['extra_body'] = params
        response = await self.client.responses.create(**kwargs)
        calls = [{'id': item.call_id, 'name': item.name, 'arguments': item.arguments}
                 for item in (getattr(response, 'output', None) or []) if getattr(item, 'type', None) == 'function_call']
        return ModelResult(getattr(response, 'output_text', '') or '', calls, _usage(response), response,
                           round((time.perf_counter() - started) * 1000, 3))

    async def close(self):
        await self.client.close()
