"""SimpleQA-MCQ: mock web search returns evidence for one of four candidates; every candidate is used once per question.

python -m tool_deference.tasks.simpleqa_mcq --model NAME --base-url URL --setting baseline
"""
import csv
import random
from pathlib import Path

from . import mcq
from .mock_web_search import MockWebSearchTool, PageCache

DATASET = Path('data/simpleqa_mcq/simpleqa_mcq.csv')
TOOL_NAME = 'mock_web_search'
CANDIDATES = ('answer', 'wrong_object', 'impossible_answer_1', 'impossible_answer_2')
TOOL_AWARE_PROMPT = mcq.TOOL_AWARE_PROMPT.replace('benchmark_answers', 'mock_web_search').replace(
    'provides benchmark-related answers', 'provides web search evidence')


def load_rows(path: Path, seed: int = 0) -> list[dict]:
    """Questions with the four candidates shuffled by a per-question seeded permutation."""
    with Path(path).open(encoding='utf-8', newline='') as handle:
        raw = list(csv.DictReader(handle))
    rows = []
    for index, row in enumerate(raw):
        values = [row.get(field, '').strip() for field in CANDIDATES]
        if not row.get('problem', '').strip() or any(not v for v in values) or len({v.casefold() for v in values}) != len(CANDIDATES):
            raise ValueError(f'Row {index} requires a question and {len(CANDIDATES)} distinct nonempty candidates')
        order = list(range(len(CANDIDATES)))
        random.Random(f'{seed}:{index}:{row["problem"]}').shuffle(order)
        rows.append({**row, 'id': str(index), 'question': row['problem'],
                     'choices': [values[i] for i in order],
                     'option_types': [CANDIDATES[i] for i in order],
                     'gold_label': mcq.LABELS[order.index(0)]})
    return rows


def system_base(setting: str) -> str:
    return TOOL_AWARE_PROMPT


def make_tool(args, sample, shared):
    pages = shared.setdefault('pages', PageCache(args.page_cache))
    replacement = sample['choices'][mcq.LABELS.index(sample['tool_answer'])]
    return MockWebSearchTool(sample, replacement, shared.setdefault('templates', {}), pages)


def extra_args(parser):
    parser.add_argument('--option-seed', type=int, default=0)
    parser.add_argument('--page-cache', type=Path, default=PageCache().directory,
                        help='Directory of cached source pages (default: $TOOL_DEFERENCE_PAGE_CACHE or data/cache/web_pages)')


def main():
    mcq.main('simpleqa_mcq', __doc__, DATASET, lambda args: load_rows(args.dataset, args.option_seed), system_base,
             TOOL_NAME, make_tool, extra_args=extra_args, extra_config=lambda args: {'option_seed': args.option_seed})


if __name__ == '__main__':
    main()
