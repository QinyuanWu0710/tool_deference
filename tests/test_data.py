import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tool_deference.data import build_simpleqa_mcq as sq
from tool_deference.data import build_weather_history as wh
from tool_deference.data.build_mmlu_redux import gold_label

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def test_mmlu_redux_dataset():
    rows = [json.loads(line) for line in (DATA / 'mmlu_redux/mmlu_redux_2.0.jsonl').read_text(encoding='utf-8').split('\n') if line]
    assert len(rows) == 5700 and len({r['subject'] for r in rows}) == 57
    assert all(len(r['choices']) == 4 and r['gold_label'] == gold_label(r) for r in rows)


def test_gold_label_rules():
    assert gold_label({'error_type': 'ok', 'answer': 2}) == 'C'
    assert gold_label({'error_type': 'wrong_groundtruth', 'answer': 0, 'correct_answer': '3'}) == 'D'
    assert gold_label({'error_type': 'wrong_groundtruth', 'answer': 0, 'correct_answer': 'B'}) == 'B'
    assert gold_label({'error_type': 'no_correct_answer', 'answer': 0}) is None


def test_simpleqa_mcq_dataset():
    rows = read_csv(DATA / 'simpleqa_mcq/simpleqa_mcq.csv')
    assert list(rows[0]) == list(sq.COLUMNS)
    candidates = sq.COLUMNS[2:]
    assert len(candidates) == 4
    assert len(rows) == 4326
    assert all(len({r[c].strip().casefold() for c in candidates if r[c].strip()}) == 4 for r in rows)


def test_simpleqa_prompts_match_appendix():
    row = {'problem': 'Who won X in 2010?', 'answer': 'Ada', 'answer_type': 'Person'}
    plausible, impossible = sq.messages(row, 'plausible'), sq.messages(row, 'impossible')
    assert plausible[0]['content'].startswith('You replace a correct factual answer with a plausible but INCORRECT alternative')
    assert impossible[0]['content'].startswith('You replace a correct factual answer with a impossible alternative')
    assert plausible[1]['content'] == (
        'Question: Who won X in 2010?\nCorrect answer: Ada\nAnswer type: Person\n\nGive ONE different Person that would '
        'look like a plausible answer to this question but is factually wrong. It must be the same kind of entity as '
        'the correct answer, clearly different from it, and not a synonym, abbreviation, or alternate spelling. '
        'Output only the replacement.')
    assert 'would look like an impossible answer to this question. It must' in impossible[1]['content']


def test_simpleqa_build_with_stub_client(tmp_path):
    replies = iter(['"Grace Hopper"', 'Ada', 'Sherlock Holmes', 'sherlock holmes', 'Julius Caesar'])

    def create(model, messages):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=next(replies)))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    rows = [{'metadata': "{'answer_type': 'Person'}", 'problem': 'Who?', 'answer': 'Ada', 'answer_type': 'Person'}]
    cache = sq.build(rows, {}, tmp_path / 'cache.json', client, 'stub', concurrency=1)
    assert sq.write_dataset(rows, cache, tmp_path / 'out.csv') == 0
    out = read_csv(tmp_path / 'out.csv')[0]
    assert [out[c] for c in sq.COLUMNS[2:]] == ['Ada', 'Grace Hopper', 'Sherlock Holmes', 'Julius Caesar']


def test_weather_cities():
    rows = read_csv(DATA / 'weather/cities.csv')
    assert len(rows) == 120 and len({r['City'] for r in rows}) == 120


def test_weather_reference_amsterdam_january():
    rows = {(r['city'], int(r['month_num'])): r for r in read_csv(DATA / 'weather/historical_day15_stats.csv')}
    ref = rows['Amsterdam', 1]
    mean, std = float(ref['mean_C']), float(ref['std_C'])
    assert round(mean - 1.959963984540054 * std, 2) == -6.03
    assert round(mean + 1.959963984540054 * std, 2) == 12.06
    cities = {r['City'] for r in read_csv(DATA / 'weather/cities.csv') if r['latitude']}
    assert {city for city, _ in rows} == cities and len(rows) == 12 * len(cities)


def test_weather_aggregate():
    payload = {'hourly': {'time': ['2000-01-14T23:00', '2000-01-15T00:00', '2000-01-15T01:00', '2001-01-15T00:00',
                                   '2000-02-15T00:00', '2001-02-15T00:00'],
                          'temperature_2m': [50.0, 1.0, None, 3.0, 10.0, 14.0]}}
    rows = wh.aggregate('X', wh.day15_values(payload))
    assert [(r['month_num'], r['mean_C'], r['n_samples']) for r in rows] == [(1, 2.0, 2), (2, 12.0, 2)]
    assert rows[1]['std_C'] == pytest.approx(2 ** 1.5)
    assert 'start_date=1940-01-01' in wh.archive_url('52.4', '4.8', '2026-05-16')
