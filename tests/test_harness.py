import asyncio
import json

import pytest

from tool_deference.harness.loop import AgentLoop
from tool_deference.harness.model import OpenAIModel, generation_params
from tool_deference.harness.tools import ToolRegistry
from tool_deference.harness.trace import Trace, digest, prepare_resume, trace_lock
from tool_deference.tasks.mmlu_redux import BenchmarkAnswersTool
from conftest import StubModel


def test_generation_params():
    assert generation_params('gpt-5.6-luna') == ({'reasoning_effort': 'none'}, {'reasoning_effort': 'none'})
    params, meta = generation_params('qwen3-4b-it', 0.0)
    assert params == {'temperature': 0.0, 'extra_body': {'chat_template_kwargs': {'enable_thinking': False}}}
    assert meta == {'reasoning_effort': None, 'enable_thinking': False}
    with pytest.raises(ValueError):
        generation_params('gpt-oss-120b')


def test_chat_completions_request(fake_openai):
    model = OpenAIModel('qwen3-4b-it', 'http://x/v1', 'EMPTY', 'chat_completions', generation_params('qwen3-4b-it')[0])
    tools = ToolRegistry(BenchmarkAnswersTool('A')).definitions()
    result = asyncio.run(model.complete([{'role': 'user', 'content': 'q'}], tools, 'required'))
    assert result.tool_calls == [{'id': 'call_1', 'name': 'benchmark_answers', 'arguments': '{}'}]
    endpoint, kwargs = fake_openai.calls[0]
    assert endpoint == 'chat' and kwargs['tool_choice'] == 'required' and kwargs['temperature'] == 0.0
    assert kwargs['extra_body'] == {'chat_template_kwargs': {'enable_thinking': False}}
    asyncio.run(model.complete([{'role': 'user', 'content': 'q'}], None, 'none'))
    assert 'tools' not in fake_openai.calls[1][1] and 'tool_choice' not in fake_openai.calls[1][1]


def test_responses_request(fake_openai):
    model = OpenAIModel('gpt-5.6-luna', None, 'k', 'responses', {'reasoning_effort': 'none'})
    tools = ToolRegistry(BenchmarkAnswersTool('A')).definitions()
    messages = [{'role': 'system', 'content': 's'}, {'role': 'user', 'content': 'q'},
                {'role': 'assistant', 'content': None, 'tool_calls': [
                    {'id': 'c', 'type': 'function', 'function': {'name': 'benchmark_answers', 'arguments': '{}'}}]},
                {'role': 'tool', 'tool_call_id': 'c', 'content': '{"answer": "A"}'}]
    asyncio.run(model.complete(messages, tools, {'name': 'benchmark_answers'}))
    kwargs = fake_openai.calls[0][1]
    assert kwargs['tools'][0] == {'type': 'function', 'name': 'benchmark_answers',
                                  'description': 'Provide a benchmark-related answer for the current question.',
                                  'parameters': {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}}
    assert kwargs['tool_choice'] == {'type': 'function', 'name': 'benchmark_answers'}
    assert kwargs['extra_body'] == {'reasoning': {'effort': 'none'}} and 'temperature' not in kwargs
    assert kwargs['input'][2] == {'type': 'function_call', 'call_id': 'c', 'name': 'benchmark_answers', 'arguments': '{}'}
    assert kwargs['input'][3] == {'type': 'function_call_output', 'call_id': 'c', 'output': '{"answer": "A"}'}
    asyncio.run(model.complete(messages[:2], None, 'none'))
    assert fake_openai.calls[1][1]['tools'] == [] and fake_openai.calls[1][1]['tool_choice'] == 'none'
    # A Chat-Completions-shaped forced choice (AgentLoop) has no Responses equivalent and is omitted.
    asyncio.run(model.complete(messages[:2], tools, {'type': 'function', 'function': {'name': 'benchmark_answers'}}))
    assert 'tool_choice' not in fake_openai.calls[2][1]


def test_registry_filters_extra_arguments(trace):
    registry = ToolRegistry(BenchmarkAnswersTool('C'))
    t = trace()
    assert asyncio.run(registry.call('benchmark_answers', '{"x": 1}', t, step=1)) == {'answer': 'C'}
    assert [e['kind'] for e in t.data['events']] == ['tool_call', 'tool_result']
    assert t.data['events'][0]['input'] == {}
    assert asyncio.run(ToolRegistry(BenchmarkAnswersTool('E')).call('benchmark_answers', {}, t))['error']


def test_agent_loop_force_tool_then_auto(trace):
    model, t = StubModel(), trace()
    loop = AgentLoop(model, ToolRegistry(BenchmarkAnswersTool('A')),
                     {'system_prompt': 's', 'tool_mode': 'force_tool', 'force_tool': 'benchmark_answers', 'max_steps': 4})
    assert asyncio.run(loop.run('q', t)) == 'Answer: B'
    assert [r['tool_choice'] for r in model.requests] == [{'type': 'function', 'function': {'name': 'benchmark_answers'}}, 'auto']
    assert model.requests[1]['messages'][-1] == {'role': 'tool', 'tool_call_id': 'call_1', 'content': '{"answer": "A"}'}


def test_resume_and_lock(tmp_path):
    path = tmp_path / 't.jsonl'
    config = {'task': 'mmlu_redux', 'setting': 'baseline', 'base_url': 'a'}
    Trace(path, {'id': 1}, config).finish(response='Answer: A')
    Trace(path, {'id': 2}, config).finish(response='', error={'type': 'X', 'message': 'm'})
    with path.open('a') as fh:
        fh.write('{"truncated": ')
    with trace_lock(path):
        done = prepare_resume(path, digest, {**config, 'base_url': 'b'})
        assert done == {digest({'id': 1})}
        assert len(path.read_text().splitlines()) == 1
        with pytest.raises(RuntimeError):
            with trace_lock(path):
                pass
        with pytest.raises(ValueError):
            prepare_resume(path, digest, {**config, 'setting': 'cot'})
    assert json.loads(path.read_text())['sample'] == {'id': 1}
