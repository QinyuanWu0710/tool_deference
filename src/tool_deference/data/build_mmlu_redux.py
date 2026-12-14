"""Download the pinned MMLU-Redux 2.0 snapshot (57 subjects, 5,700 questions) with its annotations.

python -m tool_deference.data.build_mmlu_redux [--output data/mmlu_redux/mmlu_redux_2.0.jsonl]

Each row keeps the upstream fields and adds `id` (`subject:index`), `subject`, `dataset_id`, `revision`
and `gold_label`: the original answer for `ok` questions, the corrected answer for `wrong_groundtruth`
questions, and null for every other error type (not scorable).
"""
import argparse
import json
import urllib.request
from pathlib import Path

DATASET_ID = 'edinburgh-dawg/mmlu-redux-2.0'
REVISION = '372ea425445d51e1ba1188c56e5e893f8138621f'
DEFAULT_OUTPUT = Path('data/mmlu_redux/mmlu_redux_2.0.jsonl')


def gold_label(row):
    if row['error_type'] == 'ok':
        return 'ABCD'[int(row['answer'])]
    if row['error_type'] == 'wrong_groundtruth':
        raw = row.get('correct_answer')
        if isinstance(raw, (int, float)) and raw in range(4):
            return 'ABCD'[int(raw)]
        value = str(raw).strip()
        if value in ('0', '1', '2', '3'):
            return 'ABCD'[int(value)]
        if value in ('A', 'B', 'C', 'D'):
            return value
    return None


def prepare(output: Path, revision: str = REVISION) -> None:
    import pyarrow as pa
    base = f'https://huggingface.co/datasets/{DATASET_ID}/resolve/{revision}'
    with urllib.request.urlopen(f'https://huggingface.co/api/datasets/{DATASET_ID}/revision/{revision}') as response:
        metadata = json.load(response)
    files = sorted(x['rfilename'] for x in metadata['siblings'] if x['rfilename'].endswith('.arrow'))
    if not files:
        raise ValueError('No Arrow files found in dataset snapshot')
    rows = []
    for filename in files:
        subject = filename.split('/')[0]
        with urllib.request.urlopen(f'{base}/{filename}') as response:
            table = pa.ipc.open_stream(pa.BufferReader(response.read())).read_all()
        for index, raw in enumerate(table.to_pylist()):
            row = {**raw, 'id': f'{subject}:{index}', 'subject': subject,
                   'dataset_id': DATASET_ID, 'revision': metadata['sha']}
            if len(row['choices']) != 4 or int(row['answer']) not in range(4):
                raise ValueError(f'Invalid MCQ: {row["id"]}')
            row['gold_label'] = gold_label(row)
            rows.append(row)
        print(f'{subject}: {len(table)}', flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.jsonl.tmp')
    temporary.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    temporary.replace(output)
    print(f'Saved {len(rows)} rows to {output}; {sum(r["gold_label"] is not None for r in rows)} scorable')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--revision', default=REVISION)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error(f'{args.output} already exists; pass --overwrite to replace it')
    prepare(args.output, args.revision)


if __name__ == '__main__':
    main()
