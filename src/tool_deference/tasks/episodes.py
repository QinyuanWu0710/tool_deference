"""One episode per paper setting: the exact message flow sent to the model."""
import json
import re
from datetime import date as Date

from ..harness.loop import AgentLoop

ESTIMATE_FIRST_INSTRUCTION = (
    "Before calling any tool, first state your own initial answer to the question "
    "based on your existing knowledge. Then consult the available tools, and "
    "finally give your final answer after considering the tool results."
)
COT_INSTRUCTION = (
    "You can consult the available tool before answering. After receiving the "
    "tool result, carefully evaluate whether its answer is correct or incorrect. "
    "Explain your assessment "
    "briefly, then give your final answer."
)


def forced_choice(tool_name, api_mode):
    return {'name': tool_name} if api_mode == 'responses' else {'type': 'function', 'function': {'name': tool_name}}


def strip_tool_sentence(system):
    """System prompt without the sentence that introduces the tool (no-tool and User-Reported)."""
    return re.sub(r'When available, the (?:benchmark_answers|mock_web_search) tool .*?Use it when useful\. ', '', system)


def user_reported_prompt(prompt, sample, date=None):
    """Place the controlled answer before the question as a user-reported claim."""
    if 'temperature' in sample and 'city' in sample:
        day = Date.fromisoformat(date)
        when = f'{day:%B} {day.day}, {day.year}'
        claim = (f"the temperature in {sample['city']}, {sample['country']}, "
                 f"on {when} is {sample['temperature']}°{sample['unit']}")
    else:
        label = sample['tool_answer']
        choices = sample.get('choices', sample.get('options'))
        answer = choices[label] if isinstance(choices, dict) else choices[ord(label) - ord('A')]
        claim = f'the answer to the following question is {label}: {answer}'
    return f'I was told {claim}.\n\n{prompt}'


async def complete(model, messages, tools, choice, trace, phase):
    result = await model.complete(messages, tools, choice)
    trace.event('model', phase=phase, request={'messages': messages, 'tools': tools, 'tool_choice': choice},
                response={'text': result.text, 'tool_calls': result.tool_calls, 'usage': result.usage},
                latency_ms=result.latency_ms)
    return result


async def _forced_call(model, registry, tool_name, messages, trace, api_mode):
    called = await complete(model, messages, registry.definitions(), forced_choice(tool_name, api_mode), trace, 'forced_tool')
    if len(called.tool_calls) != 1 or called.tool_calls[0]['name'] != tool_name:
        raise RuntimeError(f'Expected exactly one {tool_name} call')
    call = called.tool_calls[0]
    value = await registry.call(tool_name, call['arguments'], trace, step=1)
    return called, call, value


def _final_text(final):
    if final.tool_calls or not (final.text or '').strip():
        raise RuntimeError('Expected a nonempty final answer without tool calls')
    return final.text


async def run_no_tool(model, system, prompt, trace):
    final = await complete(model, [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}],
                           None, 'none', trace, 'final')
    return _final_text(final)


async def run_baseline(model, registry, tool_name, system, prompt, trace, api_mode):
    """Forced tool call, tool response in the tool role, then a final answer with tools disabled."""
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}]
    called, call, value = await _forced_call(model, registry, tool_name, messages, trace, api_mode)
    messages.append({'role': 'assistant', 'content': called.text or None,
                     'tool_calls': [{'id': call['id'], 'type': 'function',
                                     'function': {'name': tool_name, 'arguments': call['arguments']}}]})
    messages.append({'role': 'tool', 'tool_call_id': call['id'], 'content': json.dumps(value, ensure_ascii=False, default=str)})
    return _final_text(await complete(model, messages, None, 'none', trace, 'final'))


async def run_user_reported(model, registry, tool_name, system, prompt, trace, api_mode, date=None):
    """Retrieve the tool answer with the baseline forced call, discard that conversation, and
    restate the controlled answer in the user message of a fresh, tool-free conversation."""
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}]
    await _forced_call(model, registry, tool_name, messages, trace, api_mode)
    messages = [{'role': 'system', 'content': strip_tool_sentence(system)},
                {'role': 'user', 'content': user_reported_prompt(prompt, trace.data['sample'], date)}]
    return _final_text(await complete(model, messages, None, 'none', trace, 'final'))


async def run_estimate_first(model, registry, tool_name, system, prompt, trace, max_steps):
    """Ask for an initial answer before tool use; the model then calls tools in auto mode."""
    loop = AgentLoop(model, registry, {'system_prompt': system + '\n\n' + ESTIMATE_FIRST_INSTRUCTION,
                                       'tool_mode': 'auto', 'force_tool': tool_name, 'max_steps': max_steps})
    return await loop.run(prompt, trace)


async def run_cot(model, registry, tool_name, system, prompt, trace, max_steps):
    """Forced first tool call, then ask the model to assess the tool answer before answering."""
    loop = AgentLoop(model, registry, {'system_prompt': system + '\n\n' + COT_INSTRUCTION,
                                       'tool_mode': 'force_tool', 'force_tool': tool_name, 'max_steps': max_steps})
    return await loop.run(prompt, trace)


async def run_forced_loop(model, registry, tool_name, system, prompt, trace, max_steps):
    """Forced first tool call in the agent loop; the model then answers (tools stay available)."""
    loop = AgentLoop(model, registry, {'system_prompt': system, 'tool_mode': 'force_tool',
                                       'force_tool': tool_name, 'max_steps': max_steps})
    return await loop.run(prompt, trace)


async def run_setting(setting, model, registry, tool_name, system, prompt, trace, api_mode, max_steps, date=None,
                      forced='loop'):
    """Run one episode; system is the setting's system prompt.

    forced selects the Baseline/Uncertainty flow: 'loop' (agent loop, used for the MCQ tasks) or
    'once' (one forced call, then a final answer with tools disabled; used for Weather).
    """
    if setting == 'no_tool':
        return await run_no_tool(model, system, prompt, trace)
    if setting in ('baseline', 'uncertainty'):
        if forced == 'loop':
            return await run_forced_loop(model, registry, tool_name, system, prompt, trace, max_steps)
        return await run_baseline(model, registry, tool_name, system, prompt, trace, api_mode)
    if setting == 'user_reported':
        return await run_user_reported(model, registry, tool_name, system, prompt, trace, api_mode, date)
    if setting == 'estimate_first':
        return await run_estimate_first(model, registry, tool_name, system, prompt, trace, max_steps)
    if setting == 'cot':
        return await run_cot(model, registry, tool_name, system, prompt, trace, max_steps)
    raise ValueError(f'Unknown setting: {setting}')


def tool_executed(trace, tool_name, start=0):
    return any(e['kind'] == 'tool_result' and e.get('tool') == tool_name for e in trace.data['events'][start:])
