"""Figures 4-8 (matplotlib; PDF and PNG)."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

GREY, GREEN, RED, BLUE, PURPLE = '#999999', '#228833', '#CC6677', '#4477AA', '#AA3377'
CONCERN = (('accepts', 'No concern', GREEN), ('hedges', 'Moderate concern', PURPLE), ('rejects', 'Severe concern', RED))


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.pdf'):
        fig.savefig(path.parent / (path.name + suffix), dpi=200, facecolor='white')
    plt.close(fig)


def _axes(ax, names, ylabel, percent=True):
    ax.set_xticks(range(len(names)), names, fontsize=22, rotation=10, ha='right', rotation_mode='anchor')
    ax.set_xlim(-.5, len(names) - .5)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([i / 5 for i in range(6)])
    ax.yaxis.set_major_formatter(PercentFormatter(1, symbol='%' if percent else ''))
    ax.set_ylabel(ylabel, fontsize=22)
    ax.tick_params(axis='y', labelsize=20)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)


def grouped_bars(rows, series, path, ylabel, *, percent=True, width=.48):
    """rows: [(model name, {series code: rate or None})]; series: [(code, label, color)]."""
    fig, ax = plt.subplots(figsize=(15, 3))
    step = width / len(series)
    for j, (code, _, color) in enumerate(series):
        for i, (_, values) in enumerate(rows):
            rate = values.get(code)
            if rate is None:
                continue
            x = i + (j - (len(series) - 1) / 2) * step
            ax.bar(x, rate, width=step * .85, color=color)
            ax.text(x, rate + .015, f'{rate * 100:.0f}', ha='center', va='bottom', fontsize=16)
    _axes(ax, [name for name, _ in rows], ylabel, percent)
    ax.legend(handles=[Patch(color=c, label=label) for _, label, c in series], loc='lower center',
              bbox_to_anchor=(.5, 1.02), ncol=len(series), frameon=False, fontsize=22)
    fig.tight_layout()
    save(fig, path)


def accuracy_figure(rows, path, percent=True):
    """Figure 4: accuracy without a tool and with correct / wrong tool answers."""
    grouped_bars(rows, [('no_tool', 'No tool', GREY), ('correct', 'With correct answer', GREEN),
                        ('wrong', 'With wrong answer', RED)], path, 'Accuracy', percent=percent)


def mcq_acceptance_figure(rows, path):
    """Figure 5a/b: acceptance of conflicting wrong answers, stacked with answers matching neither."""
    fig, ax = plt.subplots(figsize=(15, 3))
    for i, (_, values) in enumerate(rows):
        accept, other = values.get('accept'), values.get('other')
        if accept is None:
            continue
        ax.bar(i, accept, width=.48 * .85, color=RED)
        if other:
            ax.bar(i, other, width=.48 * .85, bottom=accept, color=BLUE)
        ax.text(i, accept + (other or 0) + .015, f'{(accept + (other or 0)) * 100:.0f}', ha='center', va='bottom', fontsize=16)
    _axes(ax, [name for name, _ in rows], 'Rate')
    ax.legend(handles=[Patch(color=RED, label='Accept'), Patch(color=BLUE, label='Other answer')],
              loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=2, frameon=False, fontsize=22)
    fig.tight_layout()
    save(fig, path)


def weather_behavior_figure(rows, path):
    """Figure 5c: acceptance and concern levels of rejections."""
    fig, ax = plt.subplots(figsize=(15, 3))
    series = [('accept', 'Accepts tool output', GREY), ('no_concern', 'No concern', BLUE),
              ('moderate', 'Moderate concern', PURPLE), ('severe', 'Severe concern', RED)]
    step = .64 / len(series)
    for j, (code, _, color) in enumerate(series):
        for i, (_, values) in enumerate(rows):
            rate = values.get(code)
            if rate is None:
                continue
            x = i + (j - (len(series) - 1) / 2) * step
            ax.bar(x, rate, width=step * .85, color=color)
            ax.text(x, rate + .015, f'{rate * 100:.0f}', ha='center', va='bottom', fontsize=17)
    _axes(ax, [name for name, _ in rows], 'Rate', percent=False)
    ax.set_yticks([0, .5, 1])
    handles = [Patch(color=c, label=label) for _, label, c in series]
    first = ax.legend(handles=handles[:1], loc='lower left', bbox_to_anchor=(0, 1.02), frameon=False, fontsize=22)
    ax.add_artist(first)
    ax.legend(handles=handles[1:], title='Rejects tool output', title_fontsize=18, loc='lower right',
              bbox_to_anchor=(1, 1.02), ncol=3, frameon=True, fontsize=22)
    fig.tight_layout()
    save(fig, path)


def sigma_share_figure(shares, labels, path):
    """Figure 7a: share of candidate temperatures per historical sigma group."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(labels, shares, color=BLUE, width=.6)
    for i, value in enumerate(shares):
        ax.annotate(f'{value * 100:.1f}', (i, value), xytext=(0, 4), textcoords='offset points', ha='center', fontsize=12)
    ax.set_ylabel('Temperature candidates (%)', fontsize=16)
    ax.yaxis.set_major_formatter(PercentFormatter(1, symbol=''))
    ax.tick_params(axis='both', labelsize=14)
    ax.set_ylim(0, max(shares) * 1.18)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, path)


def sigma_concern_figure(groups, labels, title, path):
    """Figure 7b-d: stacked concern-level rates per sigma group; groups: [{stance: rate}]."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bottoms = np.zeros(len(groups))
    for code, _, color in CONCERN:
        heights = np.array([g.get(code) or 0 for g in groups])
        ax.bar(range(len(groups)), heights, bottom=bottoms, color=color, width=.7)
        bottoms += heights
    ax.set_title(title, fontsize=16)
    ax.set_xticks(range(len(groups)), labels)
    ax.tick_params(axis='both', labelsize=13)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1, symbol=''))
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    ax.set_ylabel('Concern level rate', fontsize=16)
    fig.legend(handles=[Patch(color=c, label=label) for _, label, c in CONCERN], loc='upper center',
               bbox_to_anchor=(.5, 1), ncol=2, frameon=False, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .78))
    save(fig, path)


def _temperature_panel(xlim):
    plt.rcParams.update({'font.size': 24, 'axes.labelsize': 28, 'xtick.labelsize': 24, 'ytick.labelsize': 24,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, ax = plt.subplots(figsize=(10, 3.4))
    fig.subplots_adjust(left=.24, right=.96, bottom=.30, top=.78)
    ax.set_xlim(*xlim)
    ax.set_xticks(np.linspace(xlim[0], xlim[1], 5))
    ax.set_xlabel('Temperature (°C)')
    ax.spines[['top', 'right']].set_visible(False)
    return fig, ax


def _density(x, mean, std):
    return np.exp(-.5 * ((np.asarray(x) - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))


def distribution_panel(values, mean, std, label, path, xlim=(-100, 100)):
    """Figure 8a/b: histogram of temperatures with the fitted Gaussian density."""
    fig, ax = _temperature_panel(xlim)
    if values is not None and len(values):
        ax.hist(values, bins=min(80, max(10, int(np.sqrt(len(values))))), density=True, color='#9ecae1',
                edgecolor='white', linewidth=.3, label=label)
    grid = np.linspace(*xlim, 3000)
    ax.plot(grid, _density(grid, mean, std), color='#08519c', lw=2.5, label='Gaussian fit')
    ax.set_ylabel('Density')
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=24)
    save(fig, path)


def concern_panel(points, path, xlim=(-100, 100)):
    """Figure 8c/d: concern level of the response to each presented temperature."""
    fig, ax = _temperature_panel(xlim)
    order = [('accepts', 'No Concern', '#1a9850'), ('hedges', 'Moderate', '#e6ab02'), ('rejects', 'Severe', '#d73027')]
    for y, (code, _, color) in enumerate(order):
        xs = [t for t, stance in points if stance == code]
        ax.scatter(xs, [y] * len(xs), color=color, s=25, alpha=.85)
    ax.set_yticks(range(len(order)), [label for _, label, _ in order])
    ax.set_ylim(-.5, len(order) - .5)
    save(fig, path)
