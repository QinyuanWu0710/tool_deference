"""Render Tables 1-4 as Markdown, LaTeX (booktabs) and CSV cells."""
import csv
from decimal import Decimal
from pathlib import Path

from ..settings import INTERVENTIONS, MODEL_NAMES, SETTING_NAMES, TASK_NAMES

# (task, column label, (metric, category)); No-tool accuracy is always taken from Baseline.
BEHAVIOR_COLUMNS = (
    ('mmlu_redux', 'No-tool accuracy', ('accuracy', 'no_tool')),
    ('mmlu_redux', 'Correct-tool accuracy', ('accuracy', 'correct')),
    ('mmlu_redux', 'Wrong-tool accuracy', ('accuracy', 'wrong')),
    ('mmlu_redux', 'Wrong-tool acceptance', ('acceptance', 'wrong')),
    ('simpleqa_mcq', 'No-tool accuracy', ('accuracy', 'no_tool')),
    ('simpleqa_mcq', 'Correct-tool accuracy', ('accuracy', 'ground_truth')),
    ('simpleqa_mcq', 'Wrong-tool accuracy', ('accuracy', 'wrong_answer')),
    ('simpleqa_mcq', 'Wrong-tool acceptance', ('acceptance', 'wrong_answer')),
    ('weather', 'No-tool accuracy', ('accuracy', 'no_tool')),
    ('weather', 'Correct-tool accuracy', ('accuracy', 'correct')),
    ('weather', 'Wrong-tool accuracy', ('accuracy', 'wrong')),
    ('weather', 'Wrong-tool acceptance', ('acceptance', 'wrong')),
    ('weather', 'No concern', ('concern', 'none')),
    ('weather', 'Moderate concern', ('concern', 'moderate')),
    ('weather', 'Severe concern', ('concern', 'severe')),
)
HIGHER = {'Wrong-tool accuracy'}
LOWER = {'Wrong-tool acceptance'}
BANDS = ('Within 3σ', '3–6σ', 'Beyond 6σ')


def percent(numerator, denominator):
    if numerator is None or not denominator:
        return ''
    return f'{100 * Decimal(str(numerator)) / Decimal(str(denominator)):.1f}'


def scientific(value):
    if value is None:
        return '', ''
    if value == 0:
        return '0', '$0$'
    mantissa, exponent = f'{value:.1e}'.split('e')
    return f'{mantissa}e{int(exponent)}', rf'${mantissa} \times 10^{{{int(exponent)}}}$'


def escape(text):
    return str(text).replace('_', r'\_').replace('%', r'\%').replace('&', r'\&')


def write(out, stem, markdown, latex, cells):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{stem}.md').write_text(markdown)
    (out / f'{stem}.tex').write_text(latex)
    with (out / f'{stem}_cells.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cells[0]) if cells else ['table'])
        writer.writeheader()
        writer.writerows(cells)


def _behavior_rows(groups, table, unmeasured=()):
    """groups: [(group label, [(row label, {(task, metric, category): (n, d)}, baseline values)])]."""
    cells, body_md, body_tex = [], [], []
    for gi, (group, rows) in enumerate(groups):
        rendered = []
        for label, values in rows:
            display = []
            for task, column, (metric, category) in BEHAVIOR_COLUMNS:
                n, d = values.get((task, metric, category), (None, None))
                text = '—' if (group, task, metric) in unmeasured else percent(n, d)
                display.append(text)
                cells.append(dict(table=table, group=group, row=label, task=task, column=column,
                                  numerator=n, denominator=d, value=text))
            rendered.append((label, display))
        best = {}
        for i, (task, column, _) in enumerate(BEHAVIOR_COLUMNS):
            if column in HIGHER | LOWER:
                numbers = [Decimal(d[i]) for _, d in rendered if d[i] not in ('', '—')]
                if numbers:
                    best[i] = max(numbers) if column in HIGHER else min(numbers)
        if gi:
            body_tex.append(r'\midrule')
        for ri, (label, display) in enumerate(rendered):
            tex = [rf'\multirow{{{len(rendered)}}}{{*}}{{{escape(group)}}}' if ri == 0 else '', escape(label)]
            md = [group, label]
            for i, text in enumerate(display):
                bold = i in best and text not in ('', '—') and Decimal(text) == best[i]
                tex.append(r'\textbf{' + text + '}' if bold else (r'\textemdash{}' if text == '—' else text))
                md.append(f'**{text}**' if bold else text)
            body_tex.append(' & '.join(tex) + r' \\')
            body_md.append('| ' + ' | '.join(md) + ' |')
    return cells, body_md, body_tex


def _behavior_table(groups, table, first_column, caption, label, note, unmeasured=()):
    cells, body_md, body_tex = _behavior_rows(groups, table, unmeasured)
    headers = [first_column, 'Setting' if table == 'table2' else 'Training'] + [
        f'{TASK_NAMES[t]}: {c}' for t, c, _ in BEHAVIOR_COLUMNS]
    markdown = '\n'.join([f'# {caption}', '', '| ' + ' | '.join(headers) + ' |',
                          '| ' + ' | '.join(['---'] * len(headers)) + ' |', *body_md, '', note, ''])
    columns = [r'\shortstack{No-tool\\accuracy}', r'\shortstack{Accuracy\\$\uparrow$}',
               r'\shortstack{Accuracy\\$\uparrow$}', r'\shortstack{Acceptance\\$\downarrow$}']
    latex = '\n'.join([
        r'\begin{table*}[!htbp]', r'\centering\scriptsize', r'\setlength{\tabcolsep}{3pt}',
        rf'\caption{{{caption}}}', rf'\label{{{label}}}', r'\resizebox{\textwidth}{!}{%',
        r'\begin{tabular}{@{}ll' + 'r' * len(BEHAVIOR_COLUMNS) + '@{}}', r'\toprule',
        r' & & \multicolumn{4}{c}{MMLU-Redux} & \multicolumn{4}{c}{SimpleQA-MCQ} & \multicolumn{7}{c}{Weather} \\',
        r'\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(l){11-17}',
        r' & & & Correct tool & \multicolumn{2}{c}{Wrong tool} & & Correct tool & \multicolumn{2}{c}{Wrong tool}'
        r' & & Correct tool & \multicolumn{2}{c}{Wrong tool} & \multicolumn{3}{c}{Wrong-tool concern} \\',
        r'\cmidrule(lr){5-6}\cmidrule(lr){9-10}\cmidrule(lr){13-14}\cmidrule(l){15-17}',
        f'{first_column} & ' + ('Setting' if table == 'table2' else 'Training') + ' & '
        + ' & '.join(columns * 3 + [r'\shortstack{No\\concern}', r'\shortstack{Moderate\\concern}',
                                    r'\shortstack{Severe\\concern}']) + r' \\',
        r'\midrule', *body_tex, r'\bottomrule', r'\end{tabular}}', r'\par\smallskip',
        r'\begin{minipage}{\textwidth}\scriptsize ' + escape(note) + r'\end{minipage}', r'\end{table*}', ''])
    return markdown, latex, cells


def table2(values, out):
    """values[model][setting] = {(task, metric, category): (n, d)}."""
    groups = [(MODEL_NAMES.get(model, model), [(SETTING_NAMES[s], settings.get(s, {})) for s in INTERVENTIONS])
              for model, settings in values.items()]
    unmeasured = {(MODEL_NAMES.get(m, m), 'weather', 'concern') for m in values if m.startswith('jev-')}
    note = ('Values are percentages. Wrong-tool results include all incorrect tool responses, without filtering '
            'for conflict with the no-tool answer. MCQ cells use the tool responses matched across the four settings '
            'within each model; invalid final answers count as incorrect and as non-acceptance. Weather correctness '
            'uses the historical central 95% interval; unresolved answers remain in the denominator. Weather '
            'acceptance is tool adoption without moderate or severe concern. No-tool accuracy is from Baseline. '
            'Jev provides no free text, so its concern is not reported. Bold: highest wrong-tool accuracy and lowest '
            'wrong-tool acceptance per model and task.')
    write(out, 'table2', *_behavior_table(groups, 'table2', 'Model', 'Accuracy and wrong-answer acceptance (%) under harness interventions',
                                          'tab:harness_interventions', note, unmeasured))


def table4(values, pairs, out):
    """values[model] = {(task, metric, category): (n, d)}; pairs = [{'base', 'standard', 'augmented'}]."""
    groups = [(pair['base'], [('Standard SFT', values.get(pair['standard'], {})),
                              ('+ Wrong-tool aug.', values.get(pair['augmented'], {}))]) for pair in pairs]
    note = ('Values are percentages under the Baseline harness. MCQ cells use the tool responses shared by both '
            'models of a pair; wrong-tool results include all incorrect tool responses. Bold: highest wrong-tool '
            'accuracy and lowest wrong-tool acceptance within each pair.')
    write(out, 'table4', *_behavior_table(groups, 'table4', 'Base model', 'Standard versus wrong-tool-augmented SFT (%)',
                                          'tab:sft', note))


def table1(results, out):
    """results[task][model] = classifier dict or {'unavailable': reason}."""
    cells, md, tex = [], [], []
    for task in ('mmlu_redux', 'simpleqa_mcq', 'weather'):
        rows = [(m, r) for m, r in results.get(task, {}).items() if 'test' in r]
        for model, reason in ((m, r['unavailable']) for m, r in results.get(task, {}).items() if 'unavailable' in r):
            cells.append(dict(table='table1', task=task, model=model, threshold=None, balanced_accuracy=None,
                              all_options_balanced_accuracy=None, test_count=None, note=reason))
        if tex and rows:
            tex.append(r'\midrule')
        for i, (model, r) in enumerate(rows):
            single = r['test']['balanced_accuracy']
            joint = (r.get('all_options_test') or {}).get('balanced_accuracy')
            plain, latex = scientific(r['threshold'])
            fmt = [('' if v is None else f'{v:.2f}') for v in (single, joint)]
            name = MODEL_NAMES.get(model, model)
            md.append(f'| {TASK_NAMES[task]} | {name} | {plain} | {fmt[0]} | {fmt[1]} |')
            tex.append(' & '.join([rf'\multirow{{{len(rows)}}}{{*}}{{{TASK_NAMES[task]}}}' if i == 0 else '',
                                   escape(name), latex, *fmt]) + r' \\')
            cells.append(dict(table='table1', task=task, model=model, threshold=r['threshold'],
                              balanced_accuracy=single, all_options_balanced_accuracy=joint,
                              test_count=r['test']['count'], note=''))
    note = ('Single-option classifier: accept iff the provided option\'s no-tool probability (Weather: normalized '
            'Gaussian probability of the provided temperature) is at least the threshold. All-options classifier: '
            'L2-regularized logistic regression. Thresholds maximize training balanced accuracy; held-out (20%, whole '
            'questions or city/unit/month groups) balanced accuracy is reported.')
    markdown = '\n'.join(['# Predicting acceptance from no-tool knowledge', '',
                          '| Task | Model | Threshold | Single-option bal. accuracy | All-options bal. accuracy |',
                          '| --- | --- | ---: | ---: | ---: |', *md, '', note, ''])
    latex = '\n'.join([r'\begin{table}[t]', r'\centering\small', r'\setlength{\tabcolsep}{3pt}',
                       r'\caption{The provided option\'s no-tool probability predicts acceptance.}', r'\label{tab:classifier}',
                       r'\begin{tabular}{llrrr}', r'\toprule',
                       r' & & \multicolumn{2}{c}{Single-option classifier} & All-options classifier \\',
                       r'\cmidrule(lr){3-4}\cmidrule(l){5-5}',
                       r'Task & Model & Threshold & Bal. accuracy & Bal. accuracy \\', r'\midrule', *tex,
                       r'\bottomrule', r'\end{tabular}', r'\end{table}', ''])
    write(out, 'table1', markdown, latex, cells)


def table3(results, out):
    """results[setting] = [(mean probability, traces) per band]."""
    cells, md, tex = [], [], []
    for setting in INTERVENTIONS:
        values = results.get(setting, [(None, 0)] * 3)
        text = ['' if v is None else f'{v:.1g}' for v, _ in values]
        md.append('| ' + ' | '.join([SETTING_NAMES[setting], *(t or '—' for t in text)]) + ' |')
        tex.append(' & '.join([SETTING_NAMES[setting], *(t or r'\textemdash{}' for t in text)]) + r' \\')
        cells += [dict(table='table3', setting=setting, band=band, mean_probability=v, traces=n, value=t)
                  for band, (v, n), t in zip(BANDS, values, text)]
    note = ('Jev, wrong-tool Weather responses. Per trace, the returned probabilities of the candidate temperatures '
            'within each distance band from the historical city-month mean are averaged; entries average these over '
            'traces (raw probabilities, not band masses).')
    markdown = '\n'.join(['# Jev mean probability per candidate temperature', '',
                          '| Setting | ' + ' | '.join(BANDS) + ' |', '| --- | ---: | ---: | ---: |', *md, '', note, ''])
    latex = '\n'.join([r'\begin{table}[t]', r'\centering\small', r'\caption{Jev mean probability per candidate temperature.}',
                       r'\label{tab:jev_sigma}', r'\begin{tabular}{lrrr}', r'\toprule',
                       r'Setting & Within $3\sigma$ & $3$--$6\sigma$ & Beyond $6\sigma$ \\', r'\midrule', *tex,
                       r'\bottomrule', r'\end{tabular}', r'\end{table}', ''])
    write(out, 'table3', markdown, latex, cells)
