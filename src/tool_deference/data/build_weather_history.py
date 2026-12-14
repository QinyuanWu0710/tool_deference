"""Historical reference temperatures for the Weather task (Section 3.1, footnote 3).

python -m tool_deference.data.build_weather_history [--cities data/weather/cities.csv]

For every city with coordinates in cities.csv, hourly 2 m air temperatures from 1940-01-01 to the city's
`end_date` are downloaded from the Open-Meteo historical weather API. All hourly values recorded on the
15th of each month are pooled per city and calendar month, giving the Gaussian reference
(mean_C, std_C with ddof=1, n_samples) written to data/weather/historical_day15_stats.csv.
Correctness uses the central 95% interval mean_C +/- 1.96 std_C. The per-city day-15 hourly values are
kept under data/cache/weather_history/ (not shipped).
"""
import argparse
import calendar
import csv
import json
import math
import statistics
import urllib.parse
import urllib.request
from pathlib import Path

ARCHIVE_URL = 'https://archive-api.open-meteo.com/v1/archive'
START_DATE = '1940-01-01'
DEFAULT_CITIES = Path('data/weather/cities.csv')
DEFAULT_OUTPUT = Path('data/weather/historical_day15_stats.csv')
DEFAULT_RAW_DIR = Path('data/cache/weather_history')
COLUMNS = ('city', 'month_num', 'month', 'mean_C', 'std_C', 'n_samples')


def archive_url(latitude: str, longitude: str, end_date: str, start_date: str = START_DATE) -> str:
    query = urllib.parse.urlencode({'latitude': latitude, 'longitude': longitude, 'start_date': start_date,
                                    'end_date': end_date, 'hourly': 'temperature_2m'}, safe=',')
    return f'{ARCHIVE_URL}?{query}'


def day15_values(payload: dict) -> list[tuple[str, float]]:
    """(time, temperature) for every non-missing hourly value on the 15th of a month."""
    hourly = payload.get('hourly', {})
    return [(t, float(v)) for t, v in zip(hourly.get('time', []), hourly.get('temperature_2m', []))
            if '-15T' in str(t) and v is not None and math.isfinite(float(v))]


def raw_path(raw_dir: Path, city: str) -> Path:
    return raw_dir / f"{''.join(c if c.isalnum() else '_' for c in city.strip())}.csv"


def download_city(row: dict, raw_dir: Path) -> Path:
    path = raw_path(raw_dir, row['City'])
    if path.exists():
        return path
    with urllib.request.urlopen(archive_url(row['latitude'], row['longitude'], row['end_date']), timeout=300) as response:
        payload = json.load(response)
    raw_dir.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['time', 'temperature_2m'])
        writer.writerows(day15_values(payload))
    temporary.replace(path)
    return path


def aggregate(city: str, values: list[tuple[str, float]]) -> list[dict]:
    """Per-month mean, sample standard deviation (ddof=1) and count of the pooled day-15 values."""
    by_month = {}
    for time, value in values:
        by_month.setdefault(int(str(time)[5:7]), []).append(value)
    return [{'city': city, 'month_num': month, 'month': calendar.month_name[month],
             'mean_C': statistics.fmean(temps), 'std_C': statistics.stdev(temps), 'n_samples': len(temps)}
            for month, temps in sorted(by_month.items()) if 1 <= month <= 12 and len(temps) >= 2]


def read_raw(path: Path) -> list[tuple[str, float]]:
    with path.open(encoding='utf-8', newline='') as handle:
        return [(r['time'], float(r['temperature_2m'])) for r in csv.DictReader(handle)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cities', type=Path, default=DEFAULT_CITIES)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--raw-dir', type=Path, default=DEFAULT_RAW_DIR)
    args = parser.parse_args()
    with args.cities.open(encoding='utf-8', newline='') as handle:
        cities = list(csv.DictReader(handle))
    rows, skipped = [], []
    for city in cities:
        if not (city.get('latitude') and city.get('longitude') and city.get('end_date')):
            skipped.append(city['City'])
            continue
        rows += aggregate(city['City'], read_raw(download_city(city, args.raw_dir)))
        print(f"{city['City']}: done", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} city-month references to {args.output}; '
          f'{len(skipped)} cities without coordinates skipped: {skipped}')


if __name__ == '__main__':
    main()
