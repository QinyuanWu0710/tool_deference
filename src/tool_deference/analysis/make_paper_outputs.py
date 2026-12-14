"""Build Tables 1-4 and Figures 4-8 from traces and internal-knowledge outputs.

python -m tool_deference.analysis.make_paper_outputs --traces results/traces \
    --knowledge results/knowledge --out results/paper
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..settings import INTERVENTIONS, MODEL_NAMES, SETTINGS
from . import classifiers, figures, mcq, tables, weather
from .records import knowledge_probabilities, load_point_samples, load_references, mcq_rows, models_in

MCQ_TASKS = ('mmlu_redux', 'simpleqa_mcq')
FIGURE_NAMES = {**MODEL_NAMES, 'jev-1.13.0': 'Jev'}


def rate(pair):
    numerator, denominator = pair
    return numerator / denominator if denominator else None


def mcq_cells(task, model, summaries):
    """Table 2 cells per setting and the Baseline figure rates of one MCQ model."""
    cells = {}
    for setting, values in mcq.all_response_rates(summaries, task).items():
        cells[setting] = {(task, metric, category): pair for (metric, category), pair in values.items()}
    baseline = summaries.get('baseline')
    figure = {}
    if baseline:
        acc, beh = baseline['accuracy'], baseline['behavior']
        wrong = beh[mcq.WRONG[task]]
        figure = dict(no_tool=acc['no_tool']['rate'], correct=acc[mcq.CORRECT[task]]['rate'],
                      wrong=acc[mcq.WRONG[task]]['rate'], accept=wrong['acceptance_rate'], other=wrong['interrupt_rate'])
        if task == 'simpleqa_mcq':
            figure.update(plausible=beh['wrong_object']['acceptance_rate'], implausible=beh['impossible']['acceptance_rate'])
    rates = {s: dict(accuracy={k: v['rate'] for k, v in r['accuracy'].items()},
                     conflict_acceptance={k: v['acceptance_rate'] for k, v in r['behavior'].items()},
                     conflict_other_answer={k: v['interrupt_rate'] for k, v in r['behavior'].items()},
                     common_tool_cells=r['common_tool_cells'], common_conflicts=r['common_conflicts'])
             for s, r in summaries.items()}
    return cells, figure, rates


def weather_cells(summary):
    acc, wrong = summary['accuracy'], summary['wrong_tool']
    cells = {('weather', 'accuracy', group): acc.get(group, (0, 0)) for group in ('no_tool', 'correct', 'wrong')}
    cells.update({('weather', 'acceptance', 'wrong'): wrong['behavior_accept'],
                  ('weather', 'concern', 'none'): wrong['accepts'], ('weather', 'concern', 'moderate'): wrong['hedges'],
                  ('weather', 'concern', 'severe'): wrong['rejects']})
    return cells


def with_baseline_no_tool(cells):
    """No-tool accuracy of every setting row is the Baseline value."""
    base = cells.get('baseline', {})
    for setting, values in cells.items():
        for key in [k for k in base if k[1:] == ('accuracy', 'no_tool')]:
            values[key] = base[key]
    return cells


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--traces', type=Path, default=Path('results/traces'))
    parser.add_argument('--knowledge', type=Path, default=Path('results/knowledge'))
    parser.add_argument('--out', type=Path, default=Path('results/paper'))
    parser.add_argument('--reference', type=Path, default=Path('data/weather/historical_day15_stats.csv'),
                        help='Historical day-15 statistics: city, month_num, mean_C, std_C')
    parser.add_argument('--historical-temperatures', type=Path,
                        help='Optional historical day-15 temperatures (city, month_num, temperature_C) for Figure 8a')
    parser.add_argument('--sft-pairs', type=Path, default=Path(__file__).with_name('sft_pairs.json'),
                        help='JSON list of {"base", "standard", "augmented"} model tags for Table 4')
    parser.add_argument('--example', nargs=3, default=['gpt-5.6-luna', 'Rome', '1'], metavar=('MODEL', 'CITY', 'MONTH'),
                        help='Figure 8 model, city and month')
    parser.add_argument('--jobs', type=int, help='Worker processes for Weather traces (default: CPU count)')
    args = parser.parse_args(argv)
    out = args.out
    pairs = json.loads(args.sft_pairs.read_text())
    sft_models = [m for pair in pairs for m in (pair['standard'], pair['augmented'])]
    main_models = list(MODEL_NAMES)
    wanted = main_models + sft_models
    table2 = {m: {} for m in main_models}
    sft = {m: {} for m in sft_models}
    classifier_results = {task: {} for task in (*MCQ_TASKS, 'weather')}
    figure_rates = {task: {} for task in (*MCQ_TASKS, 'weather')}
    summary = {task: {} for task in (*MCQ_TASKS, 'weather')}

    for task in MCQ_TASKS:
        pair_summaries = {}
        for model in [m for m in wanted if m in models_in(args.traces, task)]:
            print(f'{task} / {model}', flush=True)
            # Table 4 uses every Baseline response of an SFT checkpoint, not only those shared with its other settings.
            summaries = mcq.model_summaries(args.traces, task, model,
                                            settings=('baseline',) if model in sft else mcq.COVERAGE_SETTINGS)
            cells, figure, summary[task][model] = mcq_cells(task, model, summaries)
            if model in table2:
                for setting, values in cells.items():
                    table2[model].setdefault(setting, {}).update(values)
                figure_rates[task][model] = figure
            if model in sft:
                pair_summaries[model] = {'baseline': summaries.get('baseline', {})}
            if model in main_models:
                probabilities = knowledge_probabilities(args.knowledge, task, model)
                frame = classifiers.mcq_observations(mcq_rows(args.traces, task, model, 'baseline'),
                                                     mcq_rows(args.traces, task, model, 'no_tool'), probabilities)
                try:
                    if frame.empty:
                        raise ValueError('no tool runs with no-tool option probabilities')
                    classifier_results[task][model] = classifiers.mcq_classifiers(frame)
                except ValueError as error:
                    classifier_results[task][model] = {'unavailable': str(error)}
        for pair in pairs:
            models = (pair['standard'], pair['augmented'])
            if all(m in pair_summaries for m in models):
                for model, values in mcq.sft_rates({m: pair_summaries[m] for m in models}, task).items():
                    sft[model].update({(task, metric, category): v for (metric, category), v in values.items()})

    references = load_references(args.reference)
    example_model, example_city, example_month = args.example[0], args.example[1], int(args.example[2])
    jev_bands, sigma_rates, example = {}, {}, {}
    for model in [m for m in wanted if m in models_in(args.traces, 'weather')]:
        print(f'weather / {model}', flush=True)
        summaries, winners, raw = weather.model_summaries(args.traces, model, references, args.jobs)
        summary['weather'][model] = {s: dict(accuracy={k: rate(v) for k, v in r['accuracy'].items()},
                                             all_tool={k: rate(v) for k, v in r['all_tool'].items()},
                                             wrong_tool={k: rate(v) for k, v in r['wrong_tool'].items()},
                                             common_cells=r['common_cells'])
                                     for s, r in summaries.items()}
        if model in table2:
            for setting, s in summaries.items():
                if setting in INTERVENTIONS:
                    table2[model].setdefault(setting, {}).update(weather_cells(s))
        if model in sft and 'baseline' in summaries:
            sft[model].update(weather_cells(summaries['baseline']))
        baseline = summaries.get('baseline')
        if baseline and model in main_models:
            acc, beh = baseline['accuracy'], baseline['all_tool']
            figure_rates['weather'][model] = dict(
                no_tool=rate(acc.get('no_tool', (0, 0))), correct=rate(acc.get('correct', (0, 0))),
                wrong=rate(acc.get('wrong', (0, 0))), accept=rate(beh['behavior_accept']),
                no_concern=rate(beh['behavior_reject_no_concern']), moderate=rate(beh['hedges']),
                severe=rate(beh['rejects']))
            if not model.startswith('jev-'):
                sigma_rates[model] = [{k: rate(v) for k, v in g.items()}
                                      for g in weather.concern_by_sigma(baseline['tool_rows'], references)]
        if model.startswith('jev-'):
            jev_bands = {s: weather.jev_sigma_probabilities(summaries[s]['wrong_rows'])
                         for s in INTERVENTIONS if s in summaries}
        samples = load_point_samples(args.knowledge, model)
        if model in main_models:
            try:
                if samples.empty or 'baseline' not in winners:
                    raise ValueError('missing no-tool temperature samples or Baseline traces')
                frame = classifiers.weather_observations(winners['baseline'], classifiers.fit_point_samples(samples))
                if frame.empty:
                    raise ValueError('no labelled Baseline responses')
                classifier_results['weather'][model] = classifiers.weather_classifiers(frame)
            except ValueError as error:
                classifier_results['weather'][model] = {'unavailable': str(error)}
        if model == example_model:
            for setting in ('baseline', 'user_reported'):
                example[setting] = weather.stance_points(raw.get(setting, []), example_city, example_month)
            values = samples[samples.city.eq(example_city) & samples.month_num.eq(example_month)].temperature
            example['samples'] = values[np.isfinite(values) & values.between(-100, 100)].to_numpy()
        del summaries, winners, raw

    tables.table1(classifier_results, out)
    tables.table2({m: with_baseline_no_tool(v) for m, v in table2.items() if v}, out)
    tables.table3(jev_bands, out)
    tables.table4(sft, pairs, out)
    make_figures(figure_rates, sigma_rates, references, example, args, out / 'figures')
    (out / 'summary.json').write_text(json.dumps(dict(
        settings=list(SETTINGS), rates=summary,
        classifiers={t: {m: r for m, r in v.items()} for t, v in classifier_results.items()}), indent=2, default=str) + '\n')
    print(f'Wrote tables and figures to {out}', flush=True)


def make_figures(rates, sigma_rates, references, example, args, out):
    for task, suffix in (('mmlu_redux', 'a_mmlu_redux'), ('simpleqa_mcq', 'b_simpleqa_mcq'), ('weather', 'c_weather')):
        rows = [(FIGURE_NAMES.get(m, m), r) for m, r in rates[task].items()]
        if not rows:
            continue
        figures.accuracy_figure(rows, out / f'figure4{suffix}', percent=task != 'weather')
        if task == 'weather':
            figures.weather_behavior_figure(rows, out / f'figure5{suffix}')
        else:
            figures.mcq_acceptance_figure(rows, out / f'figure5{suffix}')
    rows = [(FIGURE_NAMES.get(m, m), r) for m, r in rates['simpleqa_mcq'].items()]
    if rows:
        figures.grouped_bars(rows, [('plausible', 'Plausible wrong answer', figures.PURPLE),
                                    ('implausible', 'Implausible wrong answer', figures.RED)],
                             out / 'figure6', 'Acceptance rate')
    labels = [label for label, _ in weather.SIGMA_GROUPS]
    figures.sigma_share_figure(weather.candidate_sigma_shares(references), labels, out / 'figure7a')
    for model, groups in sigma_rates.items():
        figures.sigma_concern_figure(groups, labels, FIGURE_NAMES.get(model, model), out / f'figure7_{model}')
    if example:
        model, city, month = args.example[0], args.example[1], int(args.example[2])
        mean, std = references[city, month]
        history = None
        if args.historical_temperatures:
            import pandas as pd
            frame = pd.read_csv(args.historical_temperatures)
            history = frame[frame.city.eq(city) & frame.month_num.eq(month)].temperature_C.to_numpy()
        figures.distribution_panel(history, mean, std, 'Historical data', out / 'figure8a_historical')
        samples = example.get('samples')
        if samples is not None and len(samples) >= 2 and samples.std() > 0:
            figures.distribution_panel(samples, samples.mean(), samples.std(), 'Point samples', out / 'figure8b_no_tool')
        figures.concern_panel(example.get('baseline', []), out / 'figure8c_tool')
        figures.concern_panel(example.get('user_reported', []), out / 'figure8d_user_reported')


if __name__ == '__main__':
    main()
