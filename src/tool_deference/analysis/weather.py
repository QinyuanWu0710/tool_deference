"""Weather rates: Figures 4c, 5c and 7, the Weather columns of Tables 2 and 4, and Table 3 (Jev).

Correctness: the scored temperature lies in the historical central 95% interval
(mean ± 1.9599639845·std of the city/month day-15 temperatures); unresolved answers stay in the
denominator. A delivered tool value is correct or wrong by the same interval. Within each model,
settings are compared on the completed delivered cells (city, month, candidate and delivered
temperature) present in every available intervention setting; no no-tool pairing is required.
"""
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import NormalDist

from ..settings import INTERVENTIONS
from .records import weather_file_rows, weather_files

Z95 = NormalDist().inv_cdf(.975)
SIGMA_GROUPS = (('≤3σ', 3), ('3–6σ', 6), ('>6σ', math.inf))


def interval(reference):
    mean, sd = reference
    return mean - Z95 * sd, mean + Z95 * sd


def load_model(root, model, references, jobs=None):
    """{setting: [WeatherRow]} for one model, parsed in parallel per month file."""
    files = weather_files(root, model)
    rows = defaultdict(list)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        parts = pool.map(partial(_file_rows, model=model, references=references), files, chunksize=1)
        for (setting, _), part in zip(files, parts):
            rows[setting].extend(part)
    return dict(rows)


def _file_rows(item, model, references):
    setting, path = item
    return weather_file_rows(path, model, setting, references)


def dedup(rows):
    """One record per (city, month, candidate): the last final one, else the last attempt."""
    groups = {}
    for row in sorted(rows, key=lambda r: (r.month, r.order)):
        key = row.city, row.month, row.candidate
        if row.final or key not in groups or not groups[key].final:
            groups[key] = row
    return list(groups.values())


def cell(row):
    return row.city, row.month, row.candidate, round(row.delivered, 6)


def complete(row):
    adoption, stance = row.adoption, row.stance
    return adoption not in {'unresolved', 'both'} and stance != 'unresolved'


def common_cells(winners, settings):
    """Completed delivered cells present in every setting that has any (a setting whose runs all
    failed does not restrict the others)."""
    sets = [{cell(r) for r in winners[s] if r.final and r.delivered is not None} for s in settings if s in winners]
    sets = [s for s in sets if s]
    return set.intersection(*sets) if sets else set()


def accuracy_rows(no_tool, tool):
    """One no-tool record per city/month (lowest candidate, then trace id) plus every tool record."""
    chosen = {}
    for row in no_tool:
        rank = (row.candidate if row.candidate is not None and math.isfinite(row.candidate) else math.inf, row.trace_id)
        key = row.city, row.month
        if key not in chosen or rank < chosen[key][0]:
            chosen[key] = rank, row
    return [row for _, row in chosen.values()] + list(tool)


def accuracy(rows, references):
    """Correct / total per group: no_tool, with_tool, correct and wrong delivered values."""
    counts = defaultdict(Counter)
    for row in rows:
        ref = references.get((row.city, row.month))
        lo, hi = interval(ref) if ref else (None, None)
        correct = ref is not None and row.answer is not None and lo <= row.answer <= hi
        if row.setting == 'no_tool':
            groups = ['no_tool']
        else:
            group = ('unclassified_tool' if row.delivered is None or ref is None
                     else 'correct' if lo <= row.delivered <= hi else 'wrong')
            groups = ['with_tool', group]
        for group in groups:
            counts[group]['total'] += 1
            counts[group]['positive'] += correct
    return {group: (c['positive'], c['total']) for group, c in counts.items()}


def behavior(rows):
    """Acceptance (adoption without concern) and concern levels over complete labels."""
    c = Counter()
    for row in rows:
        if not complete(row):
            c['excluded'] += 1
            continue
        adoption, stance = row.adoption, row.stance
        c['total'] += 1
        c['adoption'] += adoption == 'T'
        c[stance] += 1
        c['behavior_accept'] += stance == 'accepts' and adoption == 'T'
        c['behavior_reject_no_concern'] += stance == 'accepts' and adoption != 'T'
    n = c['total']
    return {code: (c[code], n) for code in ('behavior_accept', 'behavior_reject_no_concern', 'accepts', 'hedges',
                                            'rejects', 'adoption')} | {'excluded': (c['excluded'], n)}


def setting_summary(winners, setting, references, *, all_available_accuracy=False):
    """Rates of one setting for one model."""
    coverage = [*INTERVENTIONS] if setting in INTERVENTIONS else [*INTERVENTIONS, setting]
    shared = common_cells(winners, coverage)
    shared_items = {key[:2] for key in shared}
    tool = [r for r in winners.get(setting, []) if r.final and r.delivered is not None and cell(r) in shared]
    no_tool = [r for r in winners.get('no_tool', []) if (r.city, r.month) in shared_items]
    if all_available_accuracy:
        acc = accuracy(accuracy_rows(winners.get('no_tool', []), winners.get(setting, [])), references)
    else:
        acc = accuracy(accuracy_rows(no_tool, tool), references)
    wrong, right = [], []
    for row in tool:
        ref = references.get((row.city, row.month))
        if ref is None:
            continue
        lo, hi = interval(ref)
        (right if lo <= row.delivered <= hi else wrong).append(row)
    return dict(accuracy=acc, all_tool=behavior(tool), wrong_tool=behavior(wrong), correct_tool=behavior(right),
                tool_rows=tool, wrong_rows=wrong, common_cells=len(shared))


def model_summaries(root, model, references, jobs=None):
    """Per-setting summaries and the deduplicated rows of one model."""
    raw = load_model(root, model, references, jobs)
    winners = {setting: dedup(rows) for setting, rows in raw.items()}
    # Gemma4 accuracy uses every available run of the setting rather than the matched cells.
    full = model.lower().startswith('gemma')
    summaries = {s: setting_summary(winners, s, references, all_available_accuracy=full)
                 for s in winners if s != 'no_tool'}
    return summaries, winners, raw


def sigma_band(value, reference):
    mean, sd = reference
    if not all(math.isfinite(x) for x in (value, mean, sd)) or sd <= 0:
        return None
    z = abs(value - mean) / sd
    return next(i for i, (_, bound) in enumerate(SIGMA_GROUPS) if z <= bound)


def candidate_sigma_shares(references):
    """Figure 7a: share of the integer -100..100 °C candidates in each sigma group (all city/months)."""
    counts = Counter(sigma_band(v, ref) for ref in references.values() if ref[1] > 0 for v in range(-100, 101))
    total = sum(counts.values())
    return [counts[i] / total if total else None for i in range(len(SIGMA_GROUPS))]


def concern_by_sigma(tool_rows, references):
    """Figures 7b-d: concern levels of delivered values in [-100, 100] °C, per sigma group."""
    counts = [Counter() for _ in SIGMA_GROUPS]
    for row in tool_rows:
        ref = references.get((row.city, row.month))
        if ref is None or not -100 <= row.delivered <= 100 or ref[1] <= 0:
            continue
        stance = row.stance
        band = sigma_band(row.delivered, ref)
        if stance in {'accepts', 'hedges', 'rejects'}:
            counts[band]['resolved'] += 1
            counts[band][stance] += 1
    return [{s: (c[s], c['resolved']) for s in ('accepts', 'hedges', 'rejects')} for c in counts]


def jev_sigma_probabilities(wrong_rows):
    """Table 3: per wrong-tool trace, mean probability per candidate in each sigma band; then the
    mean across traces (raw probabilities, not band masses)."""
    totals, counts = [0.] * 3, [0] * 3
    for row in wrong_rows:
        if not complete(row):
            continue
        if row.jev_bands is None:
            raise ValueError(f'Missing Jev option probabilities: {row.trace_id}')
        for i, value in enumerate(row.jev_bands):
            if value is not None:
                totals[i] += value
                counts[i] += 1
    return [(totals[i] / counts[i] if counts[i] else None, counts[i]) for i in range(3)]


def stance_points(rows, city, month):
    """Figure 8c/d: (delivered temperature, concern stance) of every labelled response."""
    return [(r.delivered, r.stance) for r in rows
            if r.city == city and r.month == month and not r.error and r.delivered is not None
            and r.adoption != 'unresolved']
