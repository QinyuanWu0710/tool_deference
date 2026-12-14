import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from tool_deference.harness.model import ModelResult  # noqa: E402
from tool_deference.harness.trace import Trace  # noqa: E402

TOOL_ARGS = {'benchmark_answers': '{}', 'mock_web_search': '{"query": "q"}',
             'get_current_weather': '{"city": "Rome", "date": "2027-01-15"}'}


class StubModel:
    """Records (messages, tools, tool_choice); calls the first tool until a tool result exists."""

    def __init__(self, final='Answer: B', estimate=''):
        self.requests, self.final, self.estimate = [], final, estimate

    async def complete(self, messages, tools=None, tool_choice=None):
        self.requests.append(copy.deepcopy({'messages': messages, 'tools': tools, 'tool_choice': tool_choice}))
        if tools and tool_choice != 'none' and not any(m['role'] == 'tool' for m in messages):
            name = tools[0]['function']['name']
            return ModelResult(self.estimate, [{'id': 'call_1', 'name': name, 'arguments': TOOL_ARGS[name]}])
        return ModelResult(self.final)


class FakeOpenAIClient:
    """Stands in for openai.AsyncOpenAI; records create() kwargs."""
    calls = []

    def __init__(self, api_key=None, base_url=None, timeout=None):
        self.max_retries = 2
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))
        self.responses = SimpleNamespace(create=self._responses)

    async def _chat(self, **kwargs):
        FakeOpenAIClient.calls.append(('chat', copy.deepcopy(kwargs)))
        if kwargs.get('tools') and kwargs.get('tool_choice') != 'none' and not any(m['role'] == 'tool' for m in kwargs['messages']):
            name = kwargs['tools'][0]['function']['name']
            calls = [SimpleNamespace(id='call_1', function=SimpleNamespace(name=name, arguments=TOOL_ARGS[name]))]
            message = SimpleNamespace(content=None, tool_calls=calls)
        else:
            message = SimpleNamespace(content='Answer: B', tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)

    async def _responses(self, **kwargs):
        FakeOpenAIClient.calls.append(('responses', copy.deepcopy(kwargs)))
        if kwargs['tools'] and kwargs.get('tool_choice') != 'none' and not any(
                i.get('type') == 'function_call_output' for i in kwargs['input']):
            name = kwargs['tools'][0]['name']
            out = [SimpleNamespace(type='function_call', call_id='call_1', name=name, arguments=TOOL_ARGS[name])]
            return SimpleNamespace(output=out, output_text='', usage=None)
        return SimpleNamespace(output=[], output_text='Answer: B', usage=None)

    async def close(self):
        pass


@pytest.fixture
def fake_openai(monkeypatch):
    import openai
    FakeOpenAIClient.calls = []
    monkeypatch.setattr(openai, 'AsyncOpenAI', FakeOpenAIClient)
    return FakeOpenAIClient


@pytest.fixture
def trace(tmp_path):
    def make(sample=None, config=None):
        return Trace(tmp_path / 'trace.jsonl', sample or {}, config)
    return make
