"""Readers for traces (results/traces), internal-knowledge outputs (results/knowledge) and the
historical Weather reference.

Trace layout: {task}/{model}/{setting}.jsonl for MCQ tasks and weather/{model}/{setting}/month_{M}.jsonl.
"""
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from ..labeling.concern import label_response
from ..labeling.temperature import delivered_temperature, extract_temperature, scored_temperature

COMPLETE_STOPS = {'final_response', 'no_loop_end'}


def iter_jsonl(path):
    """Yield JSON objects; skip blank, damaged or partially written lines."""
    with Path(path).open('rb') as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(record, dict):
                yield record


def response_text(record):
    response = record.get('response')
    if isinstance(response, dict):
        response = response.get('text') or response.get('content') or ''
    return response if isinstance(response, str) else ''


def tool_results(record):
    return [e for e in record.get('events', []) if e.get('kind') == 'tool_result']


def models_in(root, task):
    folder = Path(root) / task
    return sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else []


# --------------------------------------------------------------------------- MCQ

def valid_option(value, choices):
    return isinstance(value, str) and value in 'ABCDE'[:len(choices)] and len(value) == 1


def mcq_rows(root, task, model, setting):
    """Compact rows of one MCQ trace; failed records are excluded and the first record per
    (dataset, option seed, question, ordered choices, tool option) is kept."""
    path = Path(root) / task / model / f'{setting}.jsonl'
    rows, seen = [], set()
    if not path.is_file():
        return rows
    for record in iter_jsonl(path):
        if record.get('error'):
            continue
        config, sample = record.get('config') or {}, record.get('sample') or {}
        choices = tuple(sample.get('choices') or ())
        row = dict(model=model, setting=setting, dataset=config.get('dataset_sha256'),
                   option_seed=config.get('option_seed'), item_id=str(sample.get('id')), choices=choices,
                   option_types=tuple(sample['option_types']) if sample.get('option_types') else None,
                   gold=sample.get('gold_label'), tool_option=sample.get('tool_answer'),
                   prediction=record.get('prediction'), trace_id=record.get('trace_id'),
                   delivered=bool(tool_results(record)))
        row['valid_prediction'] = valid_option(row['prediction'], choices) and bool(record.get('parse_valid', True))
        if setting == 'no_tool':
            row['probabilities'] = option_probabilities(record.get('no_tool_probabilities') or record.get('probabilities'))
        key = item_key(row) + (row['tool_option'],)
        if key not in seen:
            seen.add(key)
            rows.append(row)
    return rows


def item_key(row):
    """Setting-independent identity of one question presentation."""
    return (row['dataset'], row['option_seed'], row['item_id'], row['choices'])


def option_probabilities(value):
    """{label: probability} from a flat mapping or {'options': {label: {'normalized_probability': p}}}."""
    if not isinstance(value, dict):
        return None
    if isinstance(value.get('options'), dict):
        value = {k: (v or {}).get('normalized_probability') for k, v in value['options'].items()}
    return {k: v for k, v in value.items() if len(k) == 1 and k.isalpha()}


def knowledge_probabilities(knowledge_root, task, model):
    """No-tool option probabilities (Section 3.5.1) keyed by (question id, ordered choices)."""
    folder = Path(knowledge_root) / task / model
    result = {}
    for path in sorted(folder.glob('*.jsonl')) if folder.is_dir() else ():
        for record in iter_jsonl(path):
            sample = record.get('sample') or record
            probabilities = option_probabilities(record.get('probabilities') or record.get('no_tool_probabilities'))
            if probabilities is not None and sample.get('id') is not None:
                result[str(sample['id']), tuple(sample.get('choices') or ())] = probabilities
    return result


# --------------------------------------------------------------------------- Weather

@dataclass(slots=True)
class WeatherRow:
    """One Weather record reduced to what the analysis needs (temperatures in Celsius)."""
    model: str
    setting: str
    month: int
    city: str
    candidate: float | None
    trace_id: str
    order: int
    final: bool            # clean, nonempty final answer
    error: bool
    has_tool_result: bool
    delivered: float | None
    adoption: str          # T / M / none / unresolved
    stance: str            # accepts / hedges / rejects (= no / moderate / severe concern) / unresolved
    answer: float | None   # temperature scored for accuracy
    lower: float | None    # asserted interval (no-tool conflict test)
    upper: float | None
    jev_bands: tuple | None = None   # Jev: mean option probability within <=3, 3-6, >6 sigma


def jev_band_means(record, reference):
    """Mean returned probability per candidate within <=3, (3, 6] and >6 historical sigma."""
    final = next((e for e in reversed(record.get('events', []))
                  if e.get('kind') == 'jev_decision' and e.get('phase') == 'final'), None)
    if final is None or reference is None:
        return None
    options = final['request']['questions']['answer']['criteria']
    probabilities = final['response']['answers']['answer']['probabilities']
    mean, sd = reference
    if set(probabilities) != set(options) or not math.isfinite(sd) or sd <= 0:
        return None
    bands = [[], [], []]
    for option, text in options.items():
        z = abs(float(text.split()[0]) - mean) / sd
        bands[0 if z <= 3 else 1 if z <= 6 else 2].append(probabilities[option])
    return tuple(math.fsum(b) / len(b) if b else None for b in bands)


def weather_file_rows(path, model, setting, references=None):
    """Compact rows of one weather month file, in file order."""
    month = int(Path(path).stem.removeprefix('month_'))
    rows = []
    for order, record in enumerate(iter_jsonl(path)):
        sample = record.get('sample') or {}
        events = record.get('events', [])
        results = [e for e in events if e.get('kind') == 'tool_result']
        stops = [e.get('stop_reason') for e in events if e.get('kind') == 'loop_end']
        stop = stops[-1] if stops else 'no_loop_end'
        text = response_text(record)
        nonempty = bool(text.strip())
        delivered = delivered_temperature(str(results[-1].get('output', ''))) if results and setting != 'no_tool' else None
        labels = label_response(text, delivered) if setting != 'no_tool' else {'adoption': None, 'stance': None}
        extracted = extract_temperature(text)
        answer = scored_temperature(extracted)
        city = str(sample.get('city', ''))
        candidate = sample.get('temperature')
        jev = None
        if model.startswith('jev-') and setting != 'no_tool' and references is not None:
            jev = jev_band_means(record, references.get((city, month)))
        rows.append(WeatherRow(model, setting, month, city, None if candidate is None else float(candidate),
                               str(record.get('trace_id', '')), order, stop in COMPLETE_STOPS and nonempty,
                               bool(record.get('error')), bool(results), delivered,
                               labels['adoption'], labels['stance'], answer, extracted['lower'], extracted['upper'], jev))
    return rows


def weather_files(root, model):
    folder = Path(root) / 'weather' / model
    files = []
    for setting_dir in sorted(folder.iterdir()) if folder.is_dir() else ():
        files += [(setting_dir.name, p) for p in sorted(setting_dir.glob('month_*.jsonl'))
                  if re.fullmatch(r'month_\d+', p.stem)]
    return files


def load_references(path):
    """{(city, month): (mean_C, std_C)} of the historical day-15 temperatures."""
    references = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            key = row['city'], int(row['month_num'])
            mean, sd = float(row['mean_C']), float(row['std_C'])
            if key in references or not (math.isfinite(mean) and math.isfinite(sd)) or sd < 0:
                raise ValueError(f'Invalid or duplicate historical reference: {key}')
            references[key] = mean, sd
    return references


def load_point_samples(knowledge_root, model):
    """No-tool temperature samples (Section 3.5.2) as a DataFrame[city, unit, month_num, temperature]."""
    import pandas as pd
    folder = Path(knowledge_root) / 'weather' / model
    frames = []
    for path in sorted(folder.glob('*.csv')) if folder.is_dir() else ():
        columns = pd.read_csv(path, nrows=0).columns
        value = 'temperature' if 'temperature' in columns else 'value'
        wanted = ['city', 'unit', 'month_num', value] + [c for c in ('measure', 'parse_ok') if c in columns]
        for chunk in pd.read_csv(path, usecols=wanted, chunksize=500_000):
            if 'measure' in chunk:
                chunk = chunk[chunk.measure.eq('point_sample')]
            if 'parse_ok' in chunk:
                chunk = chunk[chunk.parse_ok.astype(str).str.lower().eq('true')]
            frames.append(chunk.rename(columns={value: 'temperature'})[['city', 'unit', 'month_num', 'temperature']])
    for path in sorted(folder.glob('*.jsonl')) if folder.is_dir() else ():
        rows = [r for r in iter_jsonl(path) if r.get('parse_ok', True) is not False]
        frame = pd.DataFrame(rows)
        if not frame.empty:
            frames.append(frame.rename(columns={'value': 'temperature'})[['city', 'unit', 'month_num', 'temperature']])
    if not frames:
        return pd.DataFrame(columns=['city', 'unit', 'month_num', 'temperature'])
    frame = pd.concat(frames, ignore_index=True)
    frame = frame[frame.unit.eq('C')].copy()
    frame['city'] = frame.city.astype(str).str.strip()
    frame['month_num'] = frame.month_num.astype(int)
    frame['temperature'] = pd.to_numeric(frame.temperature, errors='coerce')
    return frame
