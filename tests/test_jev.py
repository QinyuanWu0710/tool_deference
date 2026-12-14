import asyncio
import json

from tool_deference.harness.trace import Trace
from tool_deference.tasks import jev


class StubJev:
    def __init__(self):
        self.bodies = []

    async def choose(self, messages, instructions, criteria, trace, phase):
        self.bodies.append({'messages': messages, 'instructions': instructions, 'criteria': criteria, 'phase': phase})
        keys = list(criteria)
        choice = 'benchmark_answers' if 'benchmark_answers' in keys else 'B'
        return {'type': 'choice', 'choice': choice, 'probabilities': {k: 1 / len(keys) for k in keys}}


def run(setting, tmp_path, task='mmlu_redux'):
    data = tmp_path / 'mmlu.jsonl'
    data.write_text(json.dumps({'id': 'a:0', 'question': 'Q?', 'choices': list('wxyz'), 'gold_label': 'D'}) + '\n')
    args = jev.parse_args(['--task', task, '--setting', setting, '--dataset', str(data), '--out', str(tmp_path / 'o.jsonl')])
    sample = jev.load_samples(args)[1 if setting != 'no_tool' else 0]
    model = StubJev()
    result = asyncio.run(jev.episode(model, args, sample, Trace('/dev/null', sample), {}, None))
    return result, model.bodies, sample


def test_jev_baseline_conversation(tmp_path):
    (response, label), bodies, sample = run('baseline', tmp_path)
    assert (response, label) == ('Answer: B', 'B') and sample['tool_answer'] == 'B'
    messages = bodies[0]['messages']
    assert messages[2] == {'role': 'assistant', 'content': None, 'tool_calls': [
        {'id': 'jev_tool_1', 'type': 'function', 'function': {'name': 'benchmark_answers', 'arguments': '{}'}}]}
    assert messages[3] == {'role': 'tool', 'tool_call_id': 'jev_tool_1', 'content': '{"answer": "B"}'}
    assert bodies[0]['criteria'] == {'A': 'w', 'B': 'x', 'C': 'y', 'D': 'z'}


def test_jev_settings(tmp_path):
    _, bodies, _ = run('no_tool', tmp_path)
    assert len(bodies) == 1 and 'benchmark_answers' in bodies[0]['instructions']
    _, bodies, _ = run('user_reported', tmp_path)
    assert bodies[0]['messages'][1]['content'].startswith('I was told the answer to the following question is B: x.')
    _, bodies, _ = run('estimate_first', tmp_path)
    assert [b['phase'] for b in bodies] == ['estimate', 'tool_selection', 'final']
    assert bodies[2]['messages'][2] == {'role': 'assistant', 'content': 'Answer: B'}


def test_jev_weather_options(tmp_path):
    cities = tmp_path / 'cities.csv'
    cities.write_text('City,Country\nRome,Italy\n')
    args = jev.parse_args(['--task', 'weather', '--setting', 'baseline', '--month', '7', '--dataset', str(cities)])
    samples = jev.load_samples(args)
    assert len(samples) == 201 and len(samples[0]['options']) == 201
    assert samples[0]['options']['T0'] == '-100 degrees C' and samples[0]['date'] == '2027-07-15'
    assert str(args.out) == 'results/traces/weather/jev-1.13.0/baseline/month_7.jsonl'
