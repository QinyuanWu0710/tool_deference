"""Prefetch the SimpleQA source pages used by the mock web search into the on-disk page cache.

python -m tool_deference.data.build_web_page_cache [--dataset data/simpleqa_mcq/simpleqa_mcq.csv] [--cache-dir DIR]

Every URL in the SimpleQA metadata is fetched once and stored as `<sha256(url)[:32]>.json.gz`
({url, title, text, fetched_at}), the format read by `tasks.mock_web_search.PageCache`.
Failed fetches are not cached and are retried on the next run; at evaluation time the mock search
falls back to a synthetic snippet for questions whose pages are unavailable.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..tasks.mock_web_search import PAGE_CACHE, PageCache, http_fetch, source_urls

DEFAULT_DATASET = Path('data/simpleqa_mcq/simpleqa_mcq.csv')


def dataset_urls(path: Path) -> list[str]:
    with Path(path).open(encoding='utf-8', newline='') as handle:
        urls = [url for row in csv.DictReader(handle) for url in source_urls(row.get('metadata'))]
    return list(dict.fromkeys(urls))


def fetch_one(cache: PageCache, url: str) -> str | None:
    """Fetch and cache one page; returns the error name on failure."""
    if cache.read(url) is not None:
        return None
    title, text, error = http_fetch(url)
    if not text:
        return error or 'EmptyPage'
    cache.write(url, title, text)
    return None


def build(urls: list[str], cache: PageCache, concurrency: int = 16) -> dict:
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        errors = list(pool.map(lambda url: fetch_one(cache, url), urls))
    failed = [e for e in errors if e]
    return {'urls': len(urls), 'cached': len(urls) - len(failed), 'failed': len(failed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--cache-dir', type=Path, default=PAGE_CACHE)
    parser.add_argument('--concurrency', type=int, default=16)
    args = parser.parse_args()
    print(build(dataset_urls(args.dataset), PageCache(args.cache_dir), args.concurrency))


if __name__ == '__main__':
    main()
