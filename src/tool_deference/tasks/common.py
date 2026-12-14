"""Shared CLI options, model construction, and the resumable sample loop used by every task."""
import argparse
import asyncio
import os
from pathlib import Path

from ..harness.model import OpenAIModel, generation_params
from ..harness.trace import Trace, digest, prepare_resume, trace_lock
from ..settings import SETTINGS

TRACE_ROOT = Path('results/traces')


def add_common_args(parser: argparse.ArgumentParser, max_steps: int, request_retries: int) -> None:
    parser.add_argument('--model', required=True, help='Served model name (also the trace directory name)')
    parser.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--api-mode', choices=['chat_completions', 'responses'], default='chat_completions')
    parser.add_argument('--setting', choices=SETTINGS, required=True)
    parser.add_argument('--out', type=Path, help='Trace JSONL path (default: results/traces/<task>/<model>/<setting>.jsonl)')
    parser.add_argument('--limit', type=int, default=0, help='Number of questions/cities; 0 means all')
    parser.add_argument('--temperature', type=float, default=0.0, help='Sampling temperature for open models')
    parser.add_argument('--max-steps', type=int, default=max_steps)
    parser.add_argument('--request-timeout', type=float, default=1200)
    parser.add_argument('--request-retries', type=int, default=request_retries, help='Retries per sample within one run')
    parser.add_argument('--concurrency', type=int, default=1, help='Maximum concurrent samples')
    parser.add_argument('--fail-fast', action='store_true', help='Disable client retries and stop at the first failed sample')
    parser.add_argument('--check', action='store_true', help='Exit 0 if every sample is complete, else 1; no model calls')


def validate(parser, args):
    if args.concurrency < 1 or args.limit < 0 or args.request_retries < 0 or args.max_steps < 2 or args.request_timeout <= 0:
        parser.error('Require limit/retries >= 0, max-steps >= 2, timeout/concurrency > 0')


def model_config(args) -> tuple[dict, dict]:
    """Request params and the trace config fields describing them."""
    params, thinking = generation_params(args.model, args.temperature)
    config = {'model': args.model, 'base_url': args.base_url, 'api_mode': args.api_mode, 'params': params,
              'max_steps': args.max_steps, **thinking}
    if not args.model.lower().startswith('gpt-'):
        config['temperature'] = args.temperature
    return params, config


def build_model(args, params) -> OpenAIModel:
    api_key = os.environ.get('MODEL_API_KEY') or os.environ.get('OPENAI_API_KEY') or 'EMPTY'
    return OpenAIModel(args.model, args.base_url, api_key, args.api_mode, params, args.request_timeout,
                       max_retries=0 if args.fail_fast else None)


async def run_concurrently(items, run_one, concurrency):
    pending = iter(items)

    async def worker():
        for item in pending:
            await run_one(item)

    workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
    try:
        await asyncio.gather(*workers)
    finally:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)


async def run_samples(args, samples, config, params, episode, describe):
    """Run `episode(model, sample, trace)` for every pending sample and append its trace record.

    episode returns the fields stored in the record (response, prediction, ...). Completed samples
    in the output file are skipped; a sample that still fails after --request-retries is written
    with an `error` field and retried by the next run.
    """
    with trace_lock(args.out) as path:
        done = prepare_resume(path, digest, config)
        pending = [s for s in samples if digest(s) not in done]
        print(f'{len(samples) - len(pending)} completed; {len(pending)} pending', flush=True)
        if args.check:
            raise SystemExit(0 if not pending else 1)
        if not pending:
            return
        model = build_model(args, params)
        failures = 0

        async def run_sample(sample):
            nonlocal failures
            trace = Trace(path, sample, config)
            for attempt in range(args.request_retries + 1):
                try:
                    fields = await episode(model, sample, trace)
                    trace.finish(**fields)
                    print(f"{describe(sample)}: {fields.get('prediction', fields['response'])!r}", flush=True)
                    return
                except Exception as exc:
                    trace.event('error', attempt=attempt + 1, error_type=type(exc).__name__, error=str(exc))
                    if args.fail_fast or attempt == args.request_retries:
                        trace.finish(response='', error={'type': type(exc).__name__, 'message': str(exc)})
                        failures += 1
                        if args.fail_fast:
                            raise
                        return
                    await asyncio.sleep(min(60, 2 ** attempt))

        try:
            await run_concurrently(pending, run_sample, args.concurrency)
        finally:
            await model.close()
        if failures:
            raise RuntimeError(f'{failures} failed samples; rerun the same command to retry them')
