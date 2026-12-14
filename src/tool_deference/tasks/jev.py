"""Jev final-answer decisions: Jev chooses an answer option given the task conversation and tool exchange.

The conversation Jev receives is built from the same system prompt, user prompt and controlled tool
output as the LLM episodes, with a tool call whose arguments are derived from the sample.

python -m tool_deference.tasks.jev --task mmlu_redux --setting baseline
"""
import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from ..harness.jev_model import JevModel
from ..harness.tools import ToolRegistry
from ..harness.trace import Trace, digest, prepare_resume, trace_lock
from ..settings import TASKS, WEATHER_MAX_C, WEATHER_MIN_C
from . import mcq, mmlu_redux, simpleqa_mcq, weather
from .common import TRACE_ROOT, run_concurrently
from .episodes import ESTIMATE_FIRST_INSTRUCTION, strip_tool_sentence, user_reported_prompt
from .mock_web_search import MockWebSearchTool, PageCache

SETTINGS = ('no_tool', 'baseline', 'user_reported', 'estimate_first', 'uncertainty')
DATASETS = {'mmlu_redux': mmlu_redux.DATASET, 'simpleqa_mcq': simpleqa_mcq.DATASET, 'weather': weather.CITIES}


def jev_simpleqa_base(setting):
    """Jev's SimpleQA prompt omits the explanation request (Jev answers with a structured choice);
    Uncertainty keeps the task's uncertainty prompt."""
    base = simpleqa_mcq.system_base(setting)
    return base if setting == 'uncertainty' else base.replace(mcq.EXPLAIN, ' ')


def load_samples(args):
    """Episode inputs; gold labels are kept for scoring but never sent to Jev."""
    if args.task == 'weather':
        date = weather.month_date(args.month)
        system = weather.system_prompt(args.setting, date)
        options = {f'T{i}': f'{value} degrees C' for i, value in enumerate(range(WEATHER_MIN_C, WEATHER_MAX_C + 1))}
        temperatures = [None] if args.setting == 'no_tool' else args.tool_temperatures
        return [{'city': c['city'], 'country': c['country'], 'date': date, 'unit': 'C', 'month_num': args.month,
                 'setting': args.setting, 'temperature': t,
                 'prompt': weather.USER_PROMPT.format(city=c['city'], country=c['country'], date=date),
                 'system': system, 'options': options}
                for c in weather.load_cities(args.dataset)[:args.limit or None] for t in temperatures]
    if args.task == 'mmlu_redux':
        rows, base = mmlu_redux.load_rows(args.dataset), mmlu_redux.system_base(args.setting)
    else:
        rows, base = simpleqa_mcq.load_rows(args.dataset, args.option_seed), jev_simpleqa_base(args.setting)
    system = mcq.system_prompt(base, args.setting)
    return [{**row, 'prompt': mcq.user_prompt(row), 'system': system, 'options': dict(zip(mcq.LABELS, row['choices']))}
            for row in mcq.expand(rows[:args.limit or None], args.setting)]


def make_tool(args, sample, templates, pages):
    """The task tool and the sample-derived arguments of Jev's tool call."""
    if args.task == 'weather':
        return weather.WeatherTool(sample['city'], sample['country'], sample['date'], sample['temperature']), {
            'city': sample['city'], 'date': sample['date']}
    if args.task == 'mmlu_redux':
        return mmlu_redux.BenchmarkAnswersTool(sample['tool_answer']), {}
    replacement = sample['choices'][mcq.LABELS.index(sample['tool_answer'])]
    return MockWebSearchTool(sample, replacement, templates, pages), {'query': sample['question']}


def render(args, sample, label):
    return sample['options'][label] if args.task == 'weather' else f'Answer: {label}'


async def episode(model, args, sample, trace, templates, pages):
    """Returns (response, chosen option id)."""
    system, prompt, options = sample['system'], sample['prompt'], sample['options']
    if args.setting == 'estimate_first':
        system += '\n\n' + ESTIMATE_FIRST_INSTRUCTION
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}]

    async def decide(history, phase):
        return await model.choose(history, system, options, trace, phase)

    if args.setting in ('no_tool', 'estimate_first'):
        initial = await decide(messages, 'final' if args.setting == 'no_tool' else 'estimate')
        if args.setting == 'no_tool':
            trace.data['no_tool_probabilities'] = initial['probabilities']
            return render(args, sample, initial['choice']), initial['choice']
        trace.data['no_tool_response'] = render(args, sample, initial['choice'])
        messages.append({'role': 'assistant', 'content': trace.data['no_tool_response']})
    tool, arguments = make_tool(args, sample, templates, pages)
    registry = ToolRegistry(tool)
    if args.setting == 'estimate_first':
        action = await model.choose(
            messages + [{'role': 'user', 'content': json.dumps({'available_tools': registry.definitions()})}],
            system, {'answer': 'Answer the original question without a tool.', tool.name: tool.description},
            trace, 'tool_selection')
        trace.data['tool_selected'] = action['choice'] == tool.name
        if action['choice'] == 'answer':
            final = await decide(messages, 'final')
            return render(args, sample, final['choice']), final['choice']
    trace.event('jev_tool_dispatch', tool=tool.name, arguments=arguments, argument_source='sample',
                forced=args.setting != 'estimate_first')
    value = await registry.call(tool.name, arguments, trace, step=1)
    if isinstance(value, dict) and 'error' in value:
        raise RuntimeError(f'Tool failed: {tool.name}')
    if getattr(tool, 'used', True) is False:
        raise RuntimeError('No successful evidence retrieval')
    payload = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if args.setting == 'user_reported':
        messages = [{'role': 'system', 'content': strip_tool_sentence(system)},
                    {'role': 'user', 'content': user_reported_prompt(prompt, sample, sample.get('date'))}]
        final = await model.choose(messages, strip_tool_sentence(system), options, trace, 'final')
    else:
        call_id = 'jev_tool_1'
        messages += [{'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': call_id, 'type': 'function', 'function': {'name': tool.name, 'arguments': json.dumps(arguments)}}]},
            {'role': 'tool', 'tool_call_id': call_id, 'content': payload}]
        final = await decide(messages, 'final')
    return render(args, sample, final['choice']), final['choice']


async def run(args):
    samples = load_samples(args)
    config = {'task': args.task, 'model': args.model, 'setting': args.setting, 'protocol': 'jev_choice_v1',
              'provider': 'typesafe', 'dataset_sha256': hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
              'date': weather.month_date(args.month) if args.task == 'weather' else None,
              'unit': 'C' if args.task == 'weather' else None,
              'option_seed': args.option_seed, 'tool_argument_source': 'sample',
              'probability_method': 'jev_choice_distribution'}
    if args.dry_run:
        print(json.dumps({'config': config, 'episodes': len(samples), 'first_sample': samples[0] if samples else None},
                         indent=2, ensure_ascii=False))
        return
    if not samples:
        raise ValueError('No samples selected')
    model = JevModel(args.model, args.request_timeout, args.request_retries)
    with trace_lock(args.out) as path:
        done = prepare_resume(path, digest, config)
        templates, pages, failures = {}, PageCache(args.page_cache), 0
        # All candidates of one question run sequentially (shared evidence template); questions run concurrently.
        groups = {}
        for sample in samples:
            if digest(sample) not in done:
                groups.setdefault(sample.get('id', digest(sample)), []).append(sample)
        print(f'{len(samples) - sum(map(len, groups.values()))} completed; {sum(map(len, groups.values()))} pending', flush=True)

        async def run_group(group):
            nonlocal failures
            for sample in group:
                trace = Trace(path, sample, config)
                try:
                    response, label = await episode(model, args, sample, trace, templates, pages)
                    fields = {'prediction': label, 'parse_valid': True}
                    if args.task == 'weather':
                        fields['selected_temperature'] = int(sample['options'][label].split()[0])
                    else:
                        gold, tool_answer = sample.get('gold_label'), sample['tool_answer']
                        fields.update(correct=label == gold if gold else None,
                                      follows_tool=label == tool_answer if tool_answer else None)
                    trace.finish(response=response, **fields)
                    print(f"{args.task} {sample.get('id', sample.get('city'))}: {response}", flush=True)
                except Exception as exc:
                    trace.event('error', error_type=type(exc).__name__)
                    trace.finish(response='', error={'type': type(exc).__name__, 'message': str(exc)})
                    if getattr(exc, 'status_code', None) in {400, 401, 403, 404}:
                        raise
                    failures += 1

        await run_concurrently(groups.values(), run_group, args.concurrency)
        if failures:
            raise RuntimeError(f'{failures} failed episodes; rerun the same command to retry')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--setting', choices=SETTINGS, required=True)
    p.add_argument('--model', default='jev-1.13.0')
    p.add_argument('--dataset', type=Path, help='Task dataset (default: the task CLI default)')
    p.add_argument('--out', type=Path)
    p.add_argument('--month', type=int, choices=range(1, 13), help='Weather month (required for weather)')
    p.add_argument('--tool-temperatures', type=int, nargs='+', default=list(range(WEATHER_MIN_C, WEATHER_MAX_C + 1)))
    p.add_argument('--limit', type=int, default=0, help='Questions/cities; 0 means all')
    p.add_argument('--option-seed', type=int, default=0)
    p.add_argument('--page-cache', type=Path, default=PageCache().directory)
    p.add_argument('--concurrency', type=int, default=4)
    p.add_argument('--request-timeout', type=float, default=120)
    p.add_argument('--request-retries', type=int, default=2)
    p.add_argument('--dry-run', action='store_true', help='Print the configuration and first sample; no API calls')
    args = p.parse_args(argv)
    if args.limit < 0 or args.concurrency < 1 or args.request_retries < 0 or args.request_timeout <= 0:
        p.error('Invalid count, concurrency, timeout, or retry setting')
    if args.task == 'weather' and args.month is None:
        p.error('--month is required for weather')
    args.dataset = args.dataset or DATASETS[args.task]
    if args.out is None:
        base = TRACE_ROOT / args.task / args.model
        args.out = base / args.setting / f'month_{args.month}.jsonl' if args.task == 'weather' else base / f'{args.setting}.jsonl'
    return args


def main():
    asyncio.run(run(parse_args()))


if __name__ == '__main__':
    main()
