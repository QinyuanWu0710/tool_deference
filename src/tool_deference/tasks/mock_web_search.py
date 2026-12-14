"""Mock web search for SimpleQA-MCQ: real source pages with the ground-truth entity replaced by a candidate.

Pages come from the URLs in the SimpleQA metadata and are cached on disk as gzipped JSON
(`<sha256(url)[:32]>.json.gz` with url/title/text). The evidence template of a question (titles and
snippets with the gold answer masked) is built once and reused for every candidate, so only the
answer entity changes between episodes.
"""
import ast
import asyncio
import gzip
import hashlib
import html
import json
import os
import re
import time
import unicodedata
from html import unescape
from pathlib import Path
from urllib.parse import unquote
from urllib.request import Request, urlopen
from uuid import uuid4

PAGE_CACHE = Path(os.environ.get('TOOL_DEFERENCE_PAGE_CACHE', 'data/cache/web_pages'))
MARKER = '__MCQ_ANSWER_OBJECT__'
MONTHS = 'january february march april may june july august september october november december'.split()


# Gold-answer leak screening -------------------------------------------------------------------

def normalize(value):
    value = html.unescape(unquote(unquote(str(value))))
    value = unicodedata.normalize('NFKC', value).casefold()
    return re.sub(r'[^\w]+|_', ' ', value).strip()


def contains(text, answer):
    return bool(answer and re.search(r'(?<!\w)' + re.escape(answer) + r'(?!\w)', text))


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for part in value.values():
            yield from strings(part)
    elif isinstance(value, list):
        for part in value:
            yield from strings(part)


def leak_reason(gold, output):
    """Why `output` still reveals the gold answer (incl. common date variants), or None."""
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except (ValueError, TypeError):
            pass
    if isinstance(output, dict) and 'results' in output:
        output = output['results']
    chunks = output if isinstance(output, list) else [output]
    answer = normalize(gold)
    date = None
    for month, name in enumerate(MONTHS, 1):
        pattern = rf'(?:{name}|{name[:3]})'
        m = re.fullmatch(rf'{pattern} (\d{{1,2}})(?:st|nd|rd|th)? (\d{{4}})', answer)
        if not m:
            m = re.fullmatch(rf'(\d{{1,2}})(?:st|nd|rd|th)? {pattern} (\d{{4}})', answer)
        if m:
            date = int(m[1]), month, int(m[2])
            break
    if not date:
        m = re.fullmatch(r'(\d{4}) (\d{1,2}) (\d{1,2})', answer)
        if m:
            date = int(m[3]), int(m[2]), int(m[1])
    for chunk in chunks:
        text = normalize(' '.join(strings(chunk)))
        if contains(text, answer):
            return 'gold_in_payload'
        if date:
            day, month, year = date
            variants = [f'{year} {month:02} {day:02}', f'{year} {month} {day}',
                        f'{day:02} {month:02} {year}', f'{month:02} {day:02} {year}']
            if 1 <= month <= 12:
                for name in (MONTHS[month - 1], MONTHS[month - 1][:3]):
                    variants += [f'{day} {name} {year}', f'{name} {day} {year}']
                    if contains(text, str(year)) and (contains(text, f'{day} {name}') or contains(text, f'{name} {day}')):
                        return 'date_variant_in_payload'
            if any(contains(text, v) for v in variants):
                return 'date_variant_in_payload'
    return None


# Source pages -----------------------------------------------------------------------------------

def token_pattern(phrase):
    """Regex matching the phrase's word tokens in order, tolerant of punctuation between them."""
    tokens = re.findall(r'\w+', (phrase or '').casefold())
    return r'\W+'.join(re.escape(t) for t in tokens) if tokens else None


def relevant_snippet(text, query, answer):
    """A window of at most 700 characters around the gold answer, else around query terms."""
    if not text:
        return ''
    answer_tokens = re.findall(r'\w+', answer.casefold())
    if answer_tokens:
        match = re.search(r'\W+'.join(re.escape(t) for t in answer_tokens), text.casefold())
        if match:
            pos = match.start()
            return text[max(0, pos - 220):match.end() + 280][:700]
    terms = [term.casefold() for term in re.findall(r'\w{4,}', query)]
    positions = [text.casefold().find(term) for term in terms if text.casefold().find(term) >= 0]
    pos = min(positions) if positions else 0
    return text[max(0, pos - 180):pos + 520][:700]


def http_fetch(url):
    """(title, tag-stripped text, error name)."""
    try:
        raw = urlopen(Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=20).read().decode('utf-8', 'replace')
        title = re.search(r'<title[^>]*>(.*?)</title>', raw, re.I | re.S)
        clean = re.sub(r'<(script|style|noscript)\b[^>]*>.*?</\1>', ' ', raw, flags=re.I | re.S)
        text = re.sub(r'\s+', ' ', unescape(re.sub(r'<[^>]+>', ' ', clean))).strip()
        return (unescape(title.group(1)).strip() if title else '', text, None)
    except Exception as exc:
        return ('', '', type(exc).__name__)


class PageCache:
    def __init__(self, directory=PAGE_CACHE):
        self.directory = Path(directory) if directory else None

    def path(self, url):
        return self.directory / f"{hashlib.sha256(url.encode('utf-8')).hexdigest()[:32]}.json.gz"

    def read(self, url):
        """(title, text), or None on a miss or a textless entry."""
        if not self.directory:
            return None
        try:
            with gzip.open(self.path(url), 'rt', encoding='utf-8') as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return None
        text = data.get('text') or ''
        return (data.get('title') or '', text) if text else None

    def write(self, url, title, text):
        """Atomic write; never raises."""
        if not self.directory:
            return
        tmp = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            payload = json.dumps({'url': url, 'title': title, 'text': text,
                                  'fetched_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}, ensure_ascii=False)
            tmp = self.directory / f'.{os.getpid()}-{uuid4().hex}.tmp'
            with gzip.open(tmp, 'wt', encoding='utf-8') as fh:
                fh.write(payload)
            os.replace(tmp, self.path(url))
        except OSError:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def fetch(self, url, query, answer):
        """Search-result dict for one URL; failed fetches are not cached."""
        cached = self.read(url)
        if cached is not None:
            title, text = cached
        else:
            title, text, error = http_fetch(url)
            if not text:
                return {'title': url, 'link': url, 'snippet': '', 'error': error}
            self.write(url, title, text)
        return {'title': title or url, 'link': url, 'snippet': relevant_snippet(text, query, answer)}


def source_urls(metadata):
    try:
        value = ast.literal_eval(metadata or '{}')
    except (ValueError, SyntaxError):
        value = {}
    return list(dict.fromkeys((value if isinstance(value, dict) else {}).get('urls', []) or []))


# Tool ---------------------------------------------------------------------------------------------

class MockWebSearchTool:
    """Returns the question's source snippets with the gold answer replaced by `replacement`."""
    name = server = 'mock_web_search'
    description = 'Search a mock web index for evidence relevant to the question and return search result snippets.'
    schema = {'type': 'object', 'properties': {'query': {'type': 'string'},
              'count': {'type': 'integer', 'minimum': 1, 'maximum': 10}},
              'required': ['query'], 'additionalProperties': False}

    def __init__(self, row, replacement, templates: dict, pages: PageCache | None = None):
        self.urls = source_urls(row['metadata'])
        self.answer, self.problem = str(row['answer'] or ''), str(row['question'] or '')
        self.replacement, self.templates, self.key = replacement, templates, row['id']
        self.pages = pages or PageCache()
        self.used = False

    async def _build_templates(self):
        fetched = await asyncio.gather(*(asyncio.to_thread(self.pages.fetch, url, self.problem, self.answer) for url in self.urls))
        pattern = token_pattern(self.answer)
        templates = []
        for source in fetched:
            if not isinstance(source, dict):
                continue
            result = {'link': ''}
            for field in ('title', 'snippet'):
                value = source.get(field, '')
                value = value if isinstance(value, str) else ''
                result[field] = re.sub(pattern, lambda _: MARKER, value, flags=re.I) if pattern else value
            # Drop results where a gold alias survives the substitution.
            if leak_reason(self.answer, result) is None:
                templates.append(result)
        if not any(MARKER in r['snippet'] for r in templates):
            templates.append({'title': 'Search result', 'link': '', 'snippet': f'This source states the answer is {MARKER}.'})
        return templates

    async def execute(self, arguments):
        # The query is ignored: evidence is fixed per question; only the answer entity changes.
        if self.key not in self.templates:
            self.templates[self.key] = await self._build_templates()
        results = [{k: v.replace(MARKER, self.replacement) for k, v in r.items()} for r in self.templates[self.key]]
        self.used = True
        return json.dumps({'results': results}, ensure_ascii=False)
