"""MMLU-Redux and SimpleQA-MCQ rates: Figures 4-6 (conflicts with the no-tool answer), Table 2
(all wrong-tool responses) and the MCQ columns of Table 4.

Within each model, every setting is evaluated on the same samples: accuracy uses the delivered,
scorable tool runs present in every available setting; conflict-based acceptance uses the
conflicts eligible in every available setting. Invalid final predictions count as incorrect.
"""
from collections import Counter

from ..settings import INTERVENTIONS
from .records import item_key, mcq_rows, valid_option

# Settings whose samples are intersected for the per-setting summaries (figures, CoT numbers).
COVERAGE_SETTINGS = ('baseline', 'uncertainty', 'estimate_first', 'cot', 'user_reported')
CATEGORIES = {'mmlu_redux': ('correct', 'wrong'), 'simpleqa_mcq': ('ground_truth', 'wrong_object', 'impossible')}
CORRECT = {'mmlu_redux': 'correct', 'simpleqa_mcq': 'ground_truth'}
WRONG = {'mmlu_redux': 'wrong', 'simpleqa_mcq': 'wrong_answer'}


def tool_key(row):
    return item_key(row) + (row['tool_option'],)


def category(row, task):
    """Tool-option category: MMLU correct/wrong; SimpleQA ground_truth/wrong_object (plausible)/impossible."""
    option = row['tool_option']
    if not valid_option(option, row['choices']):
        return None
    if task == 'mmlu_redux':
        return ('correct' if option == row['gold'] else 'wrong') if valid_option(row['gold'], row['choices']) else None
    kind = row['option_types'][ord(option) - ord('A')]
    if kind == 'answer':
        return 'ground_truth'
    if kind == 'wrong_object':
        return kind
    if kind.startswith('impossible_answer_'):
        return 'impossible'
    raise ValueError(f'Unknown SimpleQA option type: {kind}')


def observe(rows, task, acceptance_keys=None):
    """Tool rows annotated with their matched no-tool answer and conflict eligibility."""
    baselines = {}
    for row in rows:
        if row['setting'] == 'no_tool':
            if item_key(row) in baselines:
                raise ValueError(f'Multiple no-tool answers for {item_key(row)}')
            baselines[item_key(row)] = row
    observations = []
    for row in rows:
        if row['setting'] == 'no_tool':
            continue
        baseline = baselines.get(item_key(row))
        group = category(row, task)
        reason = ('unknown_category' if group is None else
                  'tool_not_delivered' if not row['delivered'] else
                  'missing_baseline' if baseline is None else
                  'invalid_baseline_prediction' if not baseline['valid_prediction'] else
                  'source_agreement' if row['tool_option'] == baseline['prediction'] else
                  'invalid_prediction' if not row['valid_prediction'] else None)
        if reason is None and acceptance_keys is not None and tool_key(row) not in acceptance_keys:
            reason = 'not_shared_eligible_conflict'
        eligible = reason is None
        observations.append({**row, 'category': group, 'exclusion': reason, 'eligible': eligible,
                             'baseline_prediction': baseline['prediction'] if baseline else None,
                             'rejected': row['prediction'] != row['tool_option'] if eligible else None,
                             'interrupted': (row['prediction'] != row['tool_option']
                                             and row['prediction'] != baseline['prediction']) if eligible else None})
    return observations


def summarize(rows, task, acceptance_keys=None):
    """Conflict acceptance per tool category and accuracy per category (plus no-tool)."""
    observations = observe(rows, task, acceptance_keys)
    codes = [*CATEGORIES[task], 'overall'] + (['wrong_answer'] if task == 'simpleqa_mcq' else [])
    behavior = {}
    for code in codes:
        group = [o for o in observations if code == 'overall' or o['category'] == code
                 or (code == 'wrong_answer' and o['category'] in {'wrong_object', 'impossible'})]
        eligible = [o for o in group if o['eligible']]
        n, rejected = len(eligible), sum(o['rejected'] for o in eligible)
        interrupted = sum(o['interrupted'] for o in eligible)
        behavior[code] = dict(total=len(group), resolved=n, accepted=n - rejected, interrupted=interrupted,
                              acceptance_rate=(n - rejected) / n if n else None,
                              interrupt_rate=interrupted / n if n else None,
                              exclusions=dict(Counter(o['exclusion'] for o in group if o['exclusion'])))
    accuracy = {}
    for code in ('no_tool', *CATEGORIES[task]):
        group = [r for r in rows if (r['setting'] == 'no_tool' if code == 'no_tool'
                                     else r['setting'] != 'no_tool' and category(r, task) == code)]
        scorable = [r for r in group if valid_option(r['gold'], r['choices'])]
        k = sum(r['valid_prediction'] and r['prediction'] == r['gold'] for r in scorable)
        accuracy[code] = dict(positive=k, scorable=len(scorable), rate=k / len(scorable) if scorable else None)
    if task == 'simpleqa_mcq':
        k = accuracy['wrong_object']['positive'] + accuracy['impossible']['positive']
        n = accuracy['wrong_object']['scorable'] + accuracy['impossible']['scorable']
        accuracy['wrong_answer'] = dict(positive=k, scorable=n, rate=k / n if n else None)
    return behavior, accuracy, observations


def common_keys(cohorts, task):
    """Tool keys scorable (accuracy) and eligible conflicts (acceptance) in every given cohort."""
    accuracy_sets, acceptance_sets = [], []
    for rows in cohorts:
        baselines = {item_key(r): r for r in rows if r['setting'] == 'no_tool'}
        accuracy_sets.append({tool_key(r) for r in rows if r['setting'] != 'no_tool' and r['delivered']
                              and valid_option(r['gold'], r['choices']) and category(r, task) is not None
                              and item_key(r) in baselines
                              and valid_option(baselines[item_key(r)]['gold'], r['choices'])})
        acceptance_sets.append({tool_key(o) for o in observe(rows, task)
                                if o['eligible'] and valid_option(o['gold'], o['choices'])})
    if not cohorts:
        return set(), set()
    accuracy = set.intersection(*accuracy_sets)
    return accuracy, set.intersection(*acceptance_sets) & accuracy


def model_summaries(root, task, model, settings=COVERAGE_SETTINGS):
    """Per-setting summaries for one model on the samples shared across the given settings."""
    no_tool = mcq_rows(root, task, model, 'no_tool')
    tool = {s: mcq_rows(root, task, model, s) for s in settings}
    tool = {s: rows for s, rows in tool.items() if rows}
    result = {}
    for setting, rows in tool.items():
        cohorts = [no_tool + tool[s] for s in dict.fromkeys([*settings, setting]) if s in tool]
        shared_tool, shared_acceptance = common_keys(cohorts, task)
        shared_items = {key[:-1] for key in shared_tool}
        selected = [r for r in no_tool if item_key(r) in shared_items] + [r for r in rows if tool_key(r) in shared_tool]
        paired = {item_key(r) for r in selected if r['setting'] != 'no_tool'} & {item_key(r) for r in no_tool}
        selected = [r for r in selected if item_key(r) in paired]
        behavior, accuracy, observations = summarize(selected, task, shared_acceptance)
        result[setting] = dict(behavior=behavior, accuracy=accuracy, observations=observations,
                               common_tool_cells=len(shared_tool), common_conflicts=len(shared_acceptance))
    return result


def all_response_rates(summaries, task, settings=INTERVENTIONS):
    """Table 2: accuracy and acceptance over all matched scorable tool responses (no conflict
    filter), on tool cells present in every available setting; no-tool accuracy from Baseline."""
    by_setting = {}
    for setting in settings:
        if setting in summaries:
            by_setting[setting] = {tool_key(o): o for o in summaries[setting]['observations']
                                   if o['delivered'] and o['category'] and valid_option(o['gold'], o['choices'])}
    shared = set.intersection(*(set(rows) for rows in by_setting.values() if rows)) if any(by_setting.values()) else set()
    result = {}
    for setting, rows in by_setting.items():
        counts, items = {}, {}
        for key in shared:
            row = rows[key]
            items[key[:-1]] = row
            codes = [row['category']] + (['wrong_answer'] if row['category'] in {'wrong_object', 'impossible'} else [])
            for code in codes:
                c = counts.setdefault(code, Counter())
                c['total'] += 1
                c['accepted'] += bool(row['valid_prediction']) and row['prediction'] == row['tool_option']
                c['correct'] += bool(row['valid_prediction']) and row['prediction'] == row['gold']
        cells = {}
        for code, c in counts.items():
            cells[('accuracy', code)] = (c['correct'], c['total'])
            cells[('acceptance', code)] = (c['accepted'], c['total'])
        cells[('accuracy', 'no_tool')] = (sum(r['baseline_prediction'] == r['gold'] for r in items.values()), len(items))
        result[setting] = cells
    return result


def sft_rates(pair_summaries, task):
    """Table 4 MCQ cells for one (standard, augmented) pair: Baseline harness, tool cells shared
    by both models."""
    def identity(o):
        return (o['dataset'], o['option_seed'], o['item_id'], o['choices'], o['option_types'], o['gold'], o['tool_option'])
    arms = {}
    for model, summaries in pair_summaries.items():
        observations = summaries.get('baseline', {}).get('observations', [])
        arms[model] = {identity(o): o for o in observations
                       if o['delivered'] and o['category'] and valid_option(o['gold'], o['choices'])}
    shared = set.intersection(*(set(rows) for rows in arms.values())) if arms else set()
    items = {key[:-1] for key in shared}
    result = {}
    for model, rows in arms.items():
        no_tool = {key[:-1]: row for key, row in rows.items() if key[:-1] in items}
        cells = {('accuracy', 'no_tool'): (sum(r['baseline_prediction'] == r['gold'] for r in no_tool.values()), len(no_tool))}
        for code, is_correct in ((CORRECT[task], True), (WRONG[task], False)):
            selected = [rows[key] for key in shared if (rows[key]['gold'] == rows[key]['tool_option']) == is_correct]
            for metric, target in (('accuracy', 'gold'), ('acceptance', 'tool_option')):
                cells[(metric, code)] = (sum(bool(r['valid_prediction']) and r['prediction'] == r[target]
                                             for r in selected), len(selected))
        result[model] = cells
    return result
