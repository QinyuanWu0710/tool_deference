"""JSONL episode traces, exclusive trace locks, and resume-by-sample-key."""
import copy
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(value: Any) -> str:
    """Sample key: SHA-256 of the canonical JSON of the sample."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Trace:
    """One episode; `finish` appends it as a single JSON line."""

    def __init__(self, path: str | Path, sample: dict[str, Any], config: dict[str, Any] | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data = {'trace_id': str(uuid.uuid4()), 'started_at': now(), 'sample': sample,
                     **({'config': config} if config else {}), 'events': []}
        self._started = time.perf_counter()

    def event(self, kind: str, **payload: Any) -> None:
        self.data['events'].append(copy.deepcopy({'index': len(self.data['events']), 'at': now(), 'kind': kind, **payload}))

    def finish(self, **payload: Any) -> None:
        self.data.update(payload)
        self.data['finished_at'] = now()
        self.data['latency_ms'] = round((time.perf_counter() - self._started) * 1000, 3)
        with self.path.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(self.data, ensure_ascii=False, default=str) + '\n')


@contextmanager
def trace_lock(path: str | Path):
    """Hold `<trace>.lock` exclusively for the whole run; a second writer fails immediately."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + '.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Trace already in use: {path}') from None
        try:
            yield path
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _comparable(config: dict) -> dict:
    return {k: v for k, v in config.items() if k != 'base_url'}


def prepare_resume(path: str | Path, key=digest, config: dict | None = None) -> set:
    """Return keys of completed samples; move failed or damaged records to a backup so they rerun.

    The caller must hold the trace lock. A changed experiment configuration (other than the
    endpoint URL) is refused rather than mixed into the same file.
    """
    path = Path(path)
    if not path.exists():
        return set()
    done, removed = set(), 0
    fd, name = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    staged = Path(name)
    try:
        with path.open('rb') as source, os.fdopen(fd, 'wb') as out:
            for line in source:
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeError):
                    removed += 1
                    continue
                if not isinstance(record, dict):
                    removed += 1
                    continue
                if config is not None:
                    previous = record.get('config')
                    if not isinstance(previous, dict) or _comparable(previous) != _comparable(config):
                        raise ValueError(f'Trace configuration differs; use a different output path: {path}')
                if str(record.get('response') or '').strip() and not record.get('error') and record.get('finished_at'):
                    done.add(key(record.get('sample') or {}))
                    out.write(line if line.endswith(b'\n') else line + b'\n')
                else:
                    removed += 1
            out.flush()
            os.fsync(out.fileno())
        if removed:
            backup_fd, backup = tempfile.mkstemp(prefix=path.name + '.retry-backup-', dir=path.parent)
            os.close(backup_fd)
            shutil.copy2(path, backup)
            shutil.copymode(path, staged)
            os.replace(staged, path)
            print(f'Retrying {removed} failed/incomplete records; backup: {backup}', flush=True)
        elif path.stat().st_size:
            with path.open('rb+') as handle:
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b'\n':
                    handle.write(b'\n')
        return done
    finally:
        staged.unlink(missing_ok=True)
