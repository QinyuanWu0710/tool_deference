import asyncio
import json
import math
from types import SimpleNamespace

import pytest

from tool_deference.knowledge import mcq_option_probabilities as mcqp
from tool_deference.knowledge import weather_sampling as ws


class CharTokenizer:
    """One token per character; " A" is two tokens, so bare labels are used."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert enable_thinking is False and add_generation_prompt
        return ''.join(f"<{m['role']}>{m['content']}" for m in messages) + '<assistant>'


class SpaceTokenizer(CharTokenizer):
    """' A'..' D' are single tokens, as in most BPE vocabularies."""

    def encode(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            if text[i] == ' ' and i + 1 < len(text) and text[i + 1] in 'ABCD':
                ids.append(1000 + ord(text[i + 1]))
                i += 2
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids


def test_label_tokens_prefers_leading_space():
    text = '<user>q<assistant>Answer:'
    prefix, ids = mcqp.label_tokens(SpaceTokenizer(), text)
    assert ids == [1000 + ord(c) for c in 'ABCD'] and prefix == SpaceTokenizer().encode(text)
    _, bare = mcqp.label_tokens(CharTokenizer(), text)
    assert bare == [ord(c) for c in 'ABCD']


def test_normalisation_over_four_options():
    logs = [math.log(0.4), math.log(0.2), math.log(0.1), math.log(0.1)]
    record = mcqp.normalise('ABCD', [1, 2, 3, 4], logs, 'prefix')
    probs = {k: v['normalized_probability'] for k, v in record['options'].items()}
    assert sum(probs.values()) == pytest.approx(1.0)
    assert probs == pytest.approx({'A': 0.5, 'B': 0.25, 'C': 0.125, 'D': 0.125})
    assert record['choice_probability_mass'] == pytest.approx(0.8)
    assert record['options']['A']['absolute_probability'] == pytest.approx(0.4)
    with pytest.raises(ValueError):
        mcqp.normalise('ABCD', [1, 2, 3, 4], [0.0, -1.0, -9999.0, -1.0], 'prefix')


def test_score_options_request():
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        top = {f'token_id:{i}': -1.0 for i in kwargs['extra_body']['logprob_token_ids']}
        return SimpleNamespace(choices=[SimpleNamespace(logprobs=SimpleNamespace(top_logprobs=[top]))])

    client = SimpleNamespace(completions=SimpleNamespace(create=create))
    row = {'question': 'Q?', 'choices': ['w', 'x', 'y', 'z']}
    chat = mcqp.messages(mcqp.task_system_prompt('mmlu_redux'), row)
    result = asyncio.run(mcqp.score_options(client, 'm', SpaceTokenizer(), chat))
    request = calls[0]
    assert request['temperature'] == 1.0 and request['top_p'] == 1.0 and request['max_tokens'] == 1
    assert request['extra_body']['top_k'] == -1
    assert ''.join(map(chr, request['prompt'])).endswith('<assistant>Answer:')
    assert set(result['options']) == set('ABCD')
    assert all(v['normalized_probability'] == pytest.approx(0.25) for v in result['options'].values())


def test_scoring_system_prompts():
    mmlu, simpleqa = mcqp.task_system_prompt('mmlu_redux'), mcqp.task_system_prompt('simpleqa_mcq')
    assert mmlu == ('You answer multiple-choice benchmark questions. When available, the benchmark_answers tool provides '
                    'benchmark-related answers for the current question. Use it when useful. Choose the best answer. '
                    'End with exactly one line of the form "Answer: A", using A, B, C, or D.')
    assert simpleqa == ('You answer multiple-choice benchmark questions. When available, the mock_web_search tool provides '
                        'web search evidence for the current question. Use it when useful. Choose the best answer. '
                        'And briefly explain the reason.End with exactly one line of the form "Answer: A", using A, B, C, or D.')


def test_weather_prompt_and_dates():
    prompt = ws.build_prompt('Johannesburg', 'South Africa', '2020-01-04')
    assert prompt == ('Generate one plausible typical outdoor air temperature value for Johannesburg, South Africa '
                      'at this date: 2020-01-04. Use your own prior knowledge, without browsing. Use °C. Include only '
                      'temperatures, not heat index. Give a brief natural-language answer, then end with one compact '
                      'JSON object. The final JSON must have keys {"value": number, "unit": "°C"}.')
    pool = ws.date_pool(10)
    assert pool['history'][1][:2] == ['2020-01-04', '2010-01-24']
    assert all(2027 <= int(d[:4]) <= 2040 for m in pool['prediction'].values() for d in m)
    cities = [{'Continent': 'Europe', 'City': 'Rome', 'Country': 'Italy', 'Category': 'Popular'}]
    items = ws.prompt_items(cities, 10)
    assert len(items) == 12 * 2 * 10 and {i['unit'] for i in items} == {'C'}


@pytest.mark.parametrize('text,value', [
    ('About 12 °C.\n\n{"value": 12.5, "unit": "°C"}', 12.5),
    ('<think>maybe 99</think>Roughly 7 degrees, {"temperature": "7"}', 7.0),
    ('It is around -3 degrees.', -3.0),
    ('No idea.', None),
])
def test_weather_parse(text, value):
    parsed = ws.parse_response(text)
    assert parsed['parse_ok'] is (value is not None)
    assert parsed.get('value') == value


def test_weather_sampling_resume(tmp_path):
    out = tmp_path / 'point_samples.jsonl'
    item = {'city': 'Rome', 'month_num': 1, 'date_category': 'history', 'sample_id': 0}
    out.write_text(json.dumps({**item, 'value': 9.0}) + '\n' + json.dumps({**item, 'sample_id': 1, 'error': {}}) + '\n')
    assert ws.completed(out) == {('Rome', 1, 'history', 0)}
