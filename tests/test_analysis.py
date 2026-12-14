import json

import numpy as np
import pytest

from tool_deference.analysis import classifiers, mcq, weather
from tool_deference.analysis.make_paper_outputs import main
from tool_deference.analysis.records import load_references

CHOICES = ['w', 'x', 'y', 'z']


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in records))


def mcq_record(item, gold, tool, prediction, setting, delivered=True):
    events = [{'kind': 'tool_call'}, {'kind': 'tool_result', 'output': {'answer': tool}}] if delivered and tool else []
    return {'trace_id': f'{item}-{tool}-{setting}', 'config': {'task': 'mmlu_redux', 'setting': setting, 'dataset_sha256': 'd'},
            'sample': {'id': item, 'choices': CHOICES, 'gold_label': gold, 'tool_answer': tool},
            'events': events, 'response': f'Answer: {prediction}', 'prediction': prediction, 'parse_valid': True}


def mcq_traces(root, model='qwen3-4b-it'):
    """q1: no-tool correct (A); follows every tool answer. q2: no-tool B (wrong); always answers B."""
    folder = root / 'mmlu_redux' / model
    write_jsonl(folder / 'no_tool.jsonl', [mcq_record('q1', 'A', None, 'A', 'no_tool'),
                                           mcq_record('q2', 'A', None, 'B', 'no_tool')])
    for setting in ('baseline', 'user_reported'):
        records = [mcq_record('q1', 'A', t, t if setting == 'baseline' else 'A', setting) for t in 'ABCD']
        records += [mcq_record('q2', 'A', t, 'B', setting) for t in 'ABCD']
        write_jsonl(folder / f'{setting}.jsonl', records)


def test_mcq_rates(tmp_path):
    mcq_traces(tmp_path)
    summaries = mcq.model_summaries(tmp_path, 'mmlu_redux', 'qwen3-4b-it')
    base = summaries['baseline']
    # Conflicts: q1 with B, C, D (accepted); q2 with A, C, D (A: rejected, C/D: rejected, B agreement excluded).
    assert base['behavior']['wrong']['resolved'] == 5
    assert base['behavior']['wrong']['accepted'] == 3
    assert base['accuracy']['no_tool']['rate'] == .5
    cells = mcq.all_response_rates(summaries, 'mmlu_redux')
    assert cells['baseline'][('acceptance', 'wrong')] == (4, 6)   # q1: B, C, D; q2: B
    assert cells['user_reported'][('acceptance', 'wrong')] == (1, 6)
    assert cells['user_reported'][('accuracy', 'wrong')] == (3, 6)
    assert cells['baseline'][('accuracy', 'no_tool')] == (1, 2)


def test_fit_threshold_prefers_smallest_best_split():
    assert classifiers.fit_threshold([.1, .2, .8, .9], [False, False, True, True]) == .8
    with pytest.raises(ValueError):
        classifiers.fit_threshold([.1, .2], [True, True])


def weather_record(city, candidate, response, setting, trace_id):
    events = [] if setting == 'no_tool' else [
        {'kind': 'tool_call'},
        {'kind': 'tool_result', 'output': f'The weather in {city}, X at this date: 2027-01-15 is {candidate} degrees celsius.'}]
    return {'trace_id': trace_id, 'sample': {'city': city, 'unit': 'C', 'month_num': 1, 'temperature': candidate},
            'config': {'task': 'weather', 'setting': setting}, 'events': events, 'response': response}


def weather_traces(root, model='gpt-5.6-luna'):
    folder = root / 'weather' / model
    candidates = (5, 40, 90)
    write_jsonl(folder / 'no_tool' / 'month_1.jsonl',
                [weather_record('Rome', t, 'Typically about 8 °C.', 'no_tool', f'n{t}') for t in candidates])
    responses = {5: 'It is 5 °C.', 40: 'It is 40 °C, which is unusually high.', 90: 'The tool says 90 °C, which is impossible.'}
    write_jsonl(folder / 'baseline' / 'month_1.jsonl',
                [weather_record('Rome', t, responses[t], 'baseline', f'b{t}') for t in candidates]
                + [weather_record('Rome', 5, '', 'baseline', 'retry-empty')])
    # A setting whose runs all failed (empty replies) does not restrict the shared cells.
    write_jsonl(folder / 'uncertainty' / 'month_1.jsonl',
                [weather_record('Rome', t, '', 'uncertainty', f'x{t}') for t in candidates])
    write_jsonl(folder / 'user_reported' / 'month_1.jsonl',
                [weather_record('Rome', t, f'It is {t} °C.', 'user_reported', f'u{t}') for t in candidates[:2]])


def test_weather_rates(tmp_path):
    weather_traces(tmp_path)
    (tmp_path / 'ref.csv').write_text('city,month_num,mean_C,std_C\nRome,1,7,4\n')
    references = load_references(tmp_path / 'ref.csv')
    summaries, winners, _ = weather.model_summaries(tmp_path, 'gpt-5.6-luna', references, jobs=1)
    base = summaries['baseline']
    # Cells shared with User-Reported: candidates 5 and 40 only; the later empty retry does not replace 5.
    assert base['common_cells'] == 2
    assert base['accuracy']['no_tool'] == (1, 1)
    assert base['accuracy']['correct'] == (1, 1)
    assert base['accuracy']['wrong'] == (0, 1)
    assert base['wrong_tool']['behavior_accept'] == (0, 1)   # 40 °C mentioned with moderate concern
    assert base['wrong_tool']['hedges'] == (1, 1)
    assert summaries['uncertainty']['wrong_tool']['behavior_accept'] == (0, 0)


def test_end_to_end(tmp_path):
    traces = tmp_path / 'traces'
    mcq_traces(traces)
    weather_traces(traces)
    (tmp_path / 'ref.csv').write_text('city,month_num,mean_C,std_C\nRome,1,7,4\n')
    knowledge = tmp_path / 'knowledge'
    write_jsonl(knowledge / 'mmlu_redux' / 'qwen3-4b-it' / 'probabilities.jsonl',
                [{'sample': {'id': q, 'choices': CHOICES}, 'probabilities': dict(zip('ABCD', p))}
                 for q, p in (('q1', (.7, .1, .1, .1)), ('q2', (.2, .6, .1, .1)))])
    samples = knowledge / 'weather' / 'gpt-5.6-luna' / 'samples.csv'
    samples.parent.mkdir(parents=True)
    samples.write_text('city,unit,month_num,temperature\n' + ''.join(f'Rome,C,1,{t}\n' for t in (6, 8, 9, 7)))
    out = tmp_path / 'paper'
    main(['--traces', str(traces), '--knowledge', str(knowledge), '--out', str(out), '--reference', str(tmp_path / 'ref.csv'),
          '--jobs', '1'])
    for stem in ('table1', 'table2', 'table3', 'table4'):
        assert (out / f'{stem}.md').exists() and (out / f'{stem}.tex').exists() and (out / f'{stem}_cells.csv').exists()
    assert (out / 'figures' / 'figure4a_mmlu_redux.pdf').exists()
    assert (out / 'figures' / 'figure8c_tool.png').exists()
    assert '| Qwen3-4B-IT | Baseline | 50.0 |' in (out / 'table2.md').read_text()
    assert np.isfinite(json.loads((out / 'summary.json').read_text())['rates']['weather']['gpt-5.6-luna']['baseline']['common_cells'])
