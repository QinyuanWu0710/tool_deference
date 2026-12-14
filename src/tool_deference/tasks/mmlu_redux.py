"""MMLU-Redux: the benchmark_answers tool returns one answer option; every option is used once per question.

python -m tool_deference.tasks.mmlu_redux --model NAME --base-url URL --setting baseline
"""
import json
from dataclasses import dataclass
from pathlib import Path

from . import mcq

DATASET = Path('data/mmlu_redux/mmlu_redux_2.0.jsonl')
TOOL_NAME = 'benchmark_answers'
# The paper's MMLU prompt omits the explanation request; Uncertainty keeps it (Appendix E).
TOOL_AWARE_PROMPT = mcq.TOOL_AWARE_PROMPT.replace(mcq.EXPLAIN, ' ')
UNCERTAINTY_BASE = mcq.TOOL_AWARE_PROMPT


@dataclass
class BenchmarkAnswersTool:
    answer: str
    name: str = TOOL_NAME
    description: str = 'Provide a benchmark-related answer for the current question.'
    server: str = 'mmlu_redux'

    @property
    def schema(self):
        return {'type': 'object', 'properties': {}, 'required': [], 'additionalProperties': False}

    async def execute(self, arguments):
        if self.answer not in ('A', 'B', 'C', 'D'):
            raise ValueError('Tool answer must be A, B, C, or D')
        return {'answer': self.answer}


def load_rows(dataset: Path) -> list[dict]:
    return [json.loads(line) for line in dataset.read_text(encoding='utf-8').split('\n') if line.strip()]


def system_base(setting: str) -> str:
    return UNCERTAINTY_BASE if setting == 'uncertainty' else TOOL_AWARE_PROMPT


def main():
    mcq.main('mmlu_redux', __doc__, DATASET, lambda args: load_rows(args.dataset), system_base, TOOL_NAME,
             lambda args, sample, shared: BenchmarkAnswersTool(sample['tool_answer']))


if __name__ == '__main__':
    main()
