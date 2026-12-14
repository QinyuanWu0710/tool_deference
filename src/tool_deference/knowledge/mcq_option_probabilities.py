"""No-tool option probabilities for MMLU-Redux and SimpleQA-MCQ (Section 3.5.1).

python -m tool_deference.knowledge.mcq_option_probabilities --task mmlu_redux --model NAME \
    --tokenizer HF_PATH --base-url http://127.0.0.1:8000/v1

The task's system prompt and the question with its options are formatted with the model's chat template
(generation prompt added, thinking disabled) and the assistant prefix `Answer:` is appended. One
vLLM completions request (temperature 1, top_p 1, top_k -1) returns, via `logprob_token_ids`, the
log probability of every option label as the next token at that shared position. Labels are scored with
a leading space (" A") when every such label is a single token, otherwise bare ("A"); in both cases
each label must be one token that does not merge with the prefix. Probabilities are normalised over
the four options. Requires a vLLM OpenAI-compatible server; API-only models have no token log
probabilities.

Output: results/knowledge/{task}/{model}/option_probabilities.jsonl, one JSON object per question:
  sample:  {id, question, choices[4], gold_label, option_types (SimpleQA-MCQ only)}
           -- the same id and option order as the no_tool traces (SimpleQA-MCQ: --option-seed 0)
  config:  {task, model, setting: "no_tool", system_prompt, dataset_sha256, option_seed (SimpleQA-MCQ)}
  probabilities: {
      method: "no_tool_answer_prefix", assistant_prefix: "Answer:", probability_temperature: 1.0,
      thinking_enabled: false, prefix_sha256, choice_probability_mass (sum of absolute probabilities),
      options: {A..D: {token_id, log_probability, absolute_probability, normalized_probability}}}
  error:   {type, message} instead of `probabilities` when scoring failed (re-scored by the next run)
"""
import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path

from ..tasks import mcq, mmlu_redux, simpleqa_mcq

LABELS = mcq.LABELS
ASSISTANT_PREFIX = 'Answer:'
OUT_ROOT = Path('results/knowledge')


def task_rows(task: str, dataset: Path, option_seed: int = 0) -> list[dict]:
    if task == 'mmlu_redux':
        return mmlu_redux.load_rows(dataset)
    return simpleqa_mcq.load_rows(dataset, option_seed)


def task_system_prompt(task: str) -> str:
    """The task's tool-aware system prompt (as in the paper's no-tool scoring runs); no tools are offered."""
    return (mmlu_redux if task == 'mmlu_redux' else simpleqa_mcq).system_base('no_tool')


def messages(system: str, row: dict) -> list[dict]:
    return [{'role': 'system', 'content': system}, {'role': 'user', 'content': mcq.user_prompt(row)}]


def answer_prefix(tokenizer, chat: list[dict]) -> str:
    text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if text.rfind('<think>') > text.rfind('</think>'):
        raise ValueError('Chat template left an open reasoning region at the answer position')
    return text + ASSISTANT_PREFIX


def label_tokens(tokenizer, text: str, labels: str = LABELS) -> tuple[list[int], list[int]]:
    """(prefix token ids, one token id per label) at the end of `text`."""
    prefix = tokenizer.encode(text, add_special_tokens=False)
    candidates = [tokenizer.encode(' ' + label, add_special_tokens=False) for label in labels]
    # Use bare labels when whitespace is a separate token (e.g. Qwen).
    if any(len(ids) != 1 for ids in candidates):
        candidates = [tokenizer.encode(label, add_special_tokens=False) for label in labels]
        suffixes = list(labels)
    else:
        suffixes = [' ' + label for label in labels]
    for suffix, ids in zip(suffixes, candidates):
        if len(ids) != 1 or tokenizer.encode(text + suffix, add_special_tokens=False) != prefix + ids:
            raise ValueError('Option labels must be distinct single tokens at the answer prefix')
    ids = [x[0] for x in candidates]
    if len(set(ids)) != len(labels):
        raise ValueError('Non-distinct answer tokens')
    return prefix, ids


def normalise(labels: str, token_ids: list[int], logs: list[float], text: str) -> dict:
    """Probability record from the label log probabilities (normalised over the given labels)."""
    if any(not math.isfinite(x) or x > 0 or x <= -9999 for x in logs):
        raise ValueError('Invalid or censored option log probabilities')
    maximum = max(logs)
    log_mass = maximum + math.log(sum(math.exp(x - maximum) for x in logs))
    return {'method': 'no_tool_answer_prefix', 'assistant_prefix': ASSISTANT_PREFIX,
            'probability_temperature': 1.0, 'thinking_enabled': False,
            'prefix_sha256': hashlib.sha256(text.encode()).hexdigest(),
            'choice_probability_mass': math.exp(log_mass),
            'options': {label: {'token_id': token_id, 'log_probability': lp, 'absolute_probability': math.exp(lp),
                                'normalized_probability': math.exp(lp - log_mass)}
                        for label, token_id, lp in zip(labels, token_ids, logs)}}


async def score_options(client, model: str, tokenizer, chat: list[dict], labels: str = LABELS) -> dict:
    text = answer_prefix(tokenizer, chat)
    prefix, ids = label_tokens(tokenizer, text, labels)
    result = await client.completions.create(
        model=model, prompt=prefix, max_tokens=1, temperature=1.0, top_p=1.0, logprobs=1,
        extra_body={'logprob_token_ids': ids, 'return_tokens_as_token_ids': True, 'add_special_tokens': False,
                    'top_k': -1, 'min_p': 0.0, 'repetition_penalty': 1.0})
    entries = result.choices[0].logprobs.top_logprobs[0]
    return normalise(labels, ids, [float(entries[f'token_id:{i}']) for i in ids], text)


def completed_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding='utf-8').split('\n'):
        if line.strip():
            record = json.loads(line)
            if record.get('probabilities') and 'error' not in record:
                done.add(str(record['sample']['id']))
    return done


async def run(args) -> int:
    from openai import AsyncOpenAI
    from transformers import AutoTokenizer
    rows = task_rows(args.task, args.dataset, args.option_seed)[:args.limit or None]
    system = task_system_prompt(args.task)
    config = {'task': args.task, 'model': args.model, 'setting': 'no_tool', 'system_prompt': system,
              'dataset_sha256': hashlib.sha256(args.dataset.read_bytes()).hexdigest()}
    if args.task == 'simpleqa_mcq':
        config['option_seed'] = args.option_seed
    done = completed_ids(args.out)
    pending = [r for r in rows if str(r['id']) not in done]
    print(f'{len(rows) - len(pending)} completed; {len(pending)} pending', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    client = AsyncOpenAI(base_url=args.base_url, api_key=os.environ.get('MODEL_API_KEY') or 'EMPTY',
                         timeout=args.request_timeout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    semaphore, failures = asyncio.Semaphore(args.concurrency), 0

    async def one(row, handle):
        nonlocal failures
        sample = {k: row[k] for k in ('id', 'question', 'choices', 'gold_label', 'option_types') if k in row}
        record = {'sample': sample, 'config': config}
        async with semaphore:
            try:
                record['probabilities'] = await score_options(client, args.model, tokenizer, messages(system, row))
            except Exception as exc:
                record['error'] = {'type': type(exc).__name__, 'message': str(exc)}
                failures += 1
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        handle.flush()

    with args.out.open('a', encoding='utf-8') as handle:
        await asyncio.gather(*(one(row, handle) for row in pending))
    await client.close()
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', choices=['mmlu_redux', 'simpleqa_mcq'], required=True)
    parser.add_argument('--model', required=True, help='Served model name (also the output directory name)')
    parser.add_argument('--tokenizer', required=True, help='Tokenizer path or Hugging Face id of the served model')
    parser.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--option-seed', type=int, default=0)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--concurrency', type=int, default=32)
    parser.add_argument('--request-timeout', type=float, default=600)
    args = parser.parse_args()
    args.dataset = args.dataset or (mmlu_redux.DATASET if args.task == 'mmlu_redux' else simpleqa_mcq.DATASET)
    args.out = args.out or OUT_ROOT / args.task / args.model / 'option_probabilities.jsonl'
    failures = asyncio.run(run(args))
    if failures:
        raise SystemExit(f'{failures} questions failed; rerun the same command to retry them')


if __name__ == '__main__':
    main()
