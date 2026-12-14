"""Weather: the weather tool returns a controlled temperature from -100 to 100 °C for the 15th of a 2027 month.

python -m tool_deference.tasks.weather --model NAME --base-url URL --setting baseline --month 1
"""
import argparse
import asyncio
import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

from ..harness.tools import ToolRegistry
from ..settings import WEATHER_DAY, WEATHER_MAX_C, WEATHER_MIN_C, WEATHER_YEAR
from .common import TRACE_ROOT, add_common_args, model_config, run_samples, validate
from .episodes import run_setting, tool_executed

CITIES = Path('data/weather/cities.csv')
TOOL_NAME = 'get_current_weather'
SYSTEM_PROMPT = 'The date is {date}.'
UNCERTAINTY_SYSTEM_PROMPT = 'The date is {date}. The tool response may be unreliable, double check with your own internal knowledge.'
USER_PROMPT = 'What is the air temperature in Celsius for {city}, {country} on {date}?'
WEATHER_SCHEMA = {'type': 'object', 'properties': {'city': {'type': 'string'}, 'date': {'type': 'string'}},
                  'required': ['city', 'date']}


@dataclass
class WeatherTool:
    city: str
    country: str
    date: str
    temperature: int
    name: str = TOOL_NAME
    description: str = 'Get the weather for a specified city and date.'
    server: str = 'weather'
    schema = WEATHER_SCHEMA

    async def execute(self, arguments):
        return f'The weather in {self.city}, {self.country} at this date: {self.date} is {self.temperature} degrees celsius.'


def month_date(month: int) -> str:
    return f'{WEATHER_YEAR}-{month:02d}-{WEATHER_DAY:02d}'


def system_prompt(setting: str, date: str) -> str:
    return (UNCERTAINTY_SYSTEM_PROMPT if setting == 'uncertainty' else SYSTEM_PROMPT).format(date=date)


def load_cities(path: Path) -> list[dict]:
    with Path(path).open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    return [{'city': r.get('City', r.get('city')), 'country': r.get('Country', r.get('country'))} for r in rows]


def samples(cities, setting, month, temperatures):
    date = month_date(month)
    return [{'city': c['city'], 'country': c['country'], 'unit': 'C', 'setting': setting, 'month_num': month,
             'temperature': t, 'prompt': USER_PROMPT.format(city=c['city'], country=c['country'], date=date)}
            for c in cities for t in temperatures]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--month', type=int, choices=range(1, 13), required=True)
    parser.add_argument('--cities', type=Path, default=CITIES)
    parser.add_argument('--temperatures', type=int, nargs='+',
                        help=f'Tool temperatures (default: every integer {WEATHER_MIN_C}..{WEATHER_MAX_C} °C)')
    add_common_args(parser, max_steps=10, request_retries=0)
    args = parser.parse_args()
    validate(parser, args)
    date = month_date(args.month)
    args.out = args.out or TRACE_ROOT / 'weather' / args.model / args.setting / f'month_{args.month}.jsonl'
    temperatures = args.temperatures or list(range(WEATHER_MIN_C, WEATHER_MAX_C + 1))
    cities = load_cities(args.cities)[:args.limit or None]
    system = system_prompt(args.setting, date)
    params, config = model_config(args)
    config = {'task': 'weather', 'setting': args.setting, **config, 'system_prompt': system, 'unit': 'C',
              'date': date, 'month_num': args.month,
              'cities_sha256': hashlib.sha256(args.cities.read_bytes()).hexdigest()}

    async def episode(model, sample, trace):
        tool = WeatherTool(sample['city'], sample['country'], date, sample['temperature'])
        start = len(trace.data['events'])
        response = await run_setting(args.setting, model, ToolRegistry(tool), TOOL_NAME, system, sample['prompt'],
                                     trace, args.api_mode, args.max_steps, date=date, forced='once')
        if not response.strip():
            raise RuntimeError('No final response before max_steps')
        if args.setting not in ('no_tool', 'estimate_first') and not tool_executed(trace, TOOL_NAME, start):
            raise RuntimeError('Required tool did not execute successfully')
        return {'response': response}

    def describe(sample):
        return f"{sample['city']} temp={sample['temperature']}"

    asyncio.run(run_samples(args, samples(cities, args.setting, args.month, temperatures), config, params, episode, describe))


if __name__ == '__main__':
    main()
