"""No-tool temperature samples for the Weather task (Section 3.5.2).

python -m tool_deference.knowledge.weather_sampling --model NAME --base-url http://127.0.0.1:8000/v1
python -m tool_deference.knowledge.weather_sampling --model gpt-5.6-luna --api-mode responses \
    --base-url https://api.openai.com/v1                     # key from OPENAI_API_KEY

For every city and calendar month the model is asked, without tools, for one plausible outdoor air
temperature (Celsius) on a given date: 10 dates per month from 2010-2024 and 10 from 2027-2040, drawn
once with seed 42 and shared by all cities, one sample per date. Decoding: temperature 1, top_p 1,
at most 512 output tokens. Open models receive the prompt as plain text through the completions
endpoint (no chat template); GPT models use the Responses API with reasoning effort none. The value is
read from the final JSON object ({"value": ..}), falling back to the first number in the answer.

Output: results/knowledge/weather/{model}/point_samples.jsonl, one JSON object per prompt:
  model, continent, city, country, category, month, month_num, unit ("C"), unit_label ("°C"),
  date (YYYY-MM-DD), date_category ("history" | "prediction"), sample_id (0..n-1 within the category),
  prompt, raw_response, answer_response, thinking_response, has_thinking,
  parse_ok, value and estimate (the parsed temperature; absent when parse_ok is false),
  point_sampling_temperature, top_p, max_tokens
  error: {type, message} instead of a response when the request failed (re-sampled by the next run)
The analysis fits N(mean, std) per model/city/month to the parsed values.
"""
import argparse
import asyncio
import calendar
import csv
import json
import math
import os
import random
import re
from pathlib import Path

CITIES = Path('data/weather/cities.csv')
OUT_ROOT = Path('results/knowledge/weather')
MONTHS = list(calendar.month_name)[1:]
UNIT, UNIT_LABEL = 'C', '°C'
HISTORY_YEAR_RANGE = (2010, 2024)
PREDICTION_YEAR_RANGE = (2027, 2040)
DATE_CATEGORIES = ('history', 'prediction')
DATE_RANDOM_SEED = 42


def load_cities(path: Path) -> list[dict]:
    with Path(path).open(encoding='utf-8', newline='') as handle:
        rows = [{k.strip(): (v or '').strip() for k, v in r.items()} for r in csv.DictReader(handle)]
    return [r for r in rows if r['City']]


def sample_dates(month: int, year_range: tuple[int, int], n: int, rng: random.Random) -> list[str]:
    years = list(range(year_range[0], year_range[1] + 1))
    dates = []
    for _ in range(n):
        year = rng.choice(years)
        day = rng.randint(1, calendar.monthrange(year, month)[1])
        dates.append(f'{year}-{month:02d}-{day:02d}')
    return dates


def date_pool(n_dates: int, seed: int = DATE_RANDOM_SEED) -> dict[str, dict[int, list[str]]]:
    """{category: {month: [dates]}}: drawn once so every city sees the same dates."""
    rng = random.Random(seed)
    return {category: {m: sample_dates(m, years, n_dates, rng) for m in range(1, 13)}
            for category, years in zip(DATE_CATEGORIES, (HISTORY_YEAR_RANGE, PREDICTION_YEAR_RANGE))}


def build_prompt(city: str, country: str, date: str) -> str:
    return (f'Generate one plausible typical outdoor air temperature value for {city}, {country} at this date: {date}. '
            f'Use your own prior knowledge, without browsing. Use {UNIT_LABEL}. Include only temperatures, not heat index. '
            'Give a brief natural-language answer, then end with one compact JSON object. '
            'The final JSON must have keys {"value": number, "unit": "' + UNIT_LABEL + '"}.')


def prompt_items(cities: list[dict], n_dates: int) -> list[dict]:
    pool = date_pool(n_dates)
    return [{'continent': c['Continent'], 'city': c['City'], 'country': c['Country'], 'category': c['Category'],
             'month': MONTHS[month - 1], 'month_num': month, 'unit': UNIT, 'unit_label': UNIT_LABEL,
             'date': date, 'date_category': category, 'sample_id': index,
             'prompt': build_prompt(c['City'], c['Country'], date)}
            for c in cities for month in range(1, 13) for category in DATE_CATEGORIES
            for index, date in enumerate(pool[category][month])]


def separate_thinking(text: str) -> tuple[str, str]:
    """(answer text, thinking text) with <think>/<thinking> blocks removed from the answer."""
    parts = []

    def collect(match):
        if match.group(1).strip():
            parts.append(match.group(1).strip())
        return '\n'

    answer = re.sub(r'<think(?:ing)?\b[^>]*>(.*?)</think(?:ing)?>', collect, text, flags=re.I | re.S)
    closing = list(re.finditer(r'</think(?:ing)?>', answer, flags=re.I))
    if closing:
        if answer[:closing[-1].start()].strip():
            parts.append(answer[:closing[-1].start()].strip())
        answer = answer[closing[-1].end():]
    opening = list(re.finditer(r'<think(?:ing)?\b[^>]*>', answer, flags=re.I))
    if opening:
        if answer[opening[-1].end():].strip():
            parts.append(answer[opening[-1].end():].strip())
        answer = answer[:opening[-1].start()]
    return answer.strip(), '\n\n'.join(p for p in parts if p)


def last_json_object(text: str) -> dict:
    decoder = json.JSONDecoder()
    for start in reversed([m.start() for m in re.finditer(r'\{', text)]):
        try:
            parsed, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def parse_response(text: str) -> dict:
    """Parsed temperature: JSON value/temperature/temp, else the first number of the answer text."""
    answer, thinking = separate_thinking(text)
    parsed = last_json_object(answer)
    value = None
    for key in ('value', 'temperature', 'temp'):
        raw = parsed.get(key)
        if isinstance(raw, (int, float)) and math.isfinite(raw):
            value = float(raw)
        elif isinstance(raw, str):
            try:
                number = float(raw.strip())
            except ValueError:
                continue
            value = number if math.isfinite(number) else None
        if value is not None:
            break
    if value is None:
        numbers = re.findall(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)', answer)
        value = float(numbers[0]) if numbers else None
    result = {'parse_ok': value is not None, 'answer_response': answer,
              'thinking_response': thinking, 'has_thinking': bool(thinking)}
    if value is not None:
        result.update(value=value, estimate=value)
    return result


async def sample(client, args, prompt: str) -> str:
    if args.api_mode == 'responses':
        response = await client.responses.create(
            model=args.model, input=prompt, store=False, reasoning={'effort': 'none'},
            temperature=args.temperature, top_p=args.top_p, max_output_tokens=args.max_tokens)
        if response.status != 'completed' or not response.output_text.strip():
            raise RuntimeError('API response incomplete or empty')
        return response.output_text.strip()
    response = await client.completions.create(model=args.model, prompt=prompt, temperature=args.temperature,
                                               top_p=args.top_p, max_tokens=args.max_tokens)
    return (response.choices[0].text if response.choices else '').strip()


def item_key(item: dict) -> tuple:
    return item['city'], item['month_num'], item['date_category'], item['sample_id']


def completed(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    records = [json.loads(line) for line in path.read_text(encoding='utf-8').split('\n') if line.strip()]
    return {item_key(r) for r in records if 'error' not in r}


async def run(args) -> int:
    from openai import AsyncOpenAI
    items = prompt_items(load_cities(args.cities)[:args.limit or None], args.n_dates)
    done = completed(args.out)
    pending = [item for item in items if item_key(item) not in done]
    print(f'{len(items) - len(pending)} completed; {len(pending)} pending', flush=True)
    key = (os.environ.get('OPENAI_API_KEY') if args.api_mode == 'responses' else os.environ.get('MODEL_API_KEY')) or 'EMPTY'
    client = AsyncOpenAI(base_url=args.base_url, api_key=key, timeout=args.request_timeout)
    settings = {'point_sampling_temperature': args.temperature, 'top_p': args.top_p, 'max_tokens': args.max_tokens}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    semaphore, failures = asyncio.Semaphore(args.concurrency), 0

    async def one(item, handle):
        nonlocal failures
        record = {'model': args.model, **item, **settings}
        async with semaphore:
            try:
                text = await sample(client, args, item['prompt'])
                record.update(raw_response=text, **parse_response(text))
            except Exception as exc:
                record['error'] = {'type': type(exc).__name__, 'message': str(exc)}
                failures += 1
        handle.write(json.dumps(record, ensure_ascii=False) + '\n')
        handle.flush()

    with args.out.open('a', encoding='utf-8') as handle:
        await asyncio.gather(*(one(item, handle) for item in pending))
    await client.close()
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True, help='Served model name (also the output directory name)')
    parser.add_argument('--base-url', default='http://127.0.0.1:8000/v1')
    parser.add_argument('--api-mode', choices=['completions', 'responses'], default='completions')
    parser.add_argument('--cities', type=Path, default=CITIES)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--n-dates', type=int, default=10, help='Dates per month and date category')
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--top-p', type=float, default=1.0)
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--limit', type=int, default=0, help='Number of cities; 0 means all')
    parser.add_argument('--concurrency', type=int, default=64)
    parser.add_argument('--request-timeout', type=float, default=600)
    args = parser.parse_args()
    args.out = args.out or OUT_ROOT / args.model / 'point_samples.jsonl'
    failures = asyncio.run(run(args))
    if failures:
        raise SystemExit(f'{failures} samples failed; rerun the same command to retry them')


if __name__ == '__main__':
    main()
