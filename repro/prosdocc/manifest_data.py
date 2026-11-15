"""Create/verify a full-content manifest for the existing InfraOcc release."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    started = time.time()
    failures, empty = [], []
    files = total = 0
    if args.verify:
        rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
        out = None
    else:
        rows = [{'path': str(p.relative_to(root))} for part in ('samples', 'gts', 'v1.0-trainval')
                for p in sorted((root / part).rglob('*'))
                if p.is_file() and not p.name.startswith('labels_1_')]
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        out = args.manifest.open('w')
    for row in rows:
        path = root / row['path']
        try:
            path.resolve().relative_to(root)
            size = path.stat().st_size
            sha = digest(path)
            if args.verify and (sha != row['sha256'] or size != row['size']):
                failures.append(row['path'])
            if out is not None:
                out.write(json.dumps({'path': row['path'], 'size': size, 'sha256': sha}) + '\n')
            if size == 0:
                empty.append(row['path'])
            files += 1
            total += size
        except (OSError, ValueError) as exc:
            failures.append({'path': row['path'], 'error': str(exc)})
        if files % 2000 == 0:
            print(json.dumps({'files': files, 'bytes': total, 'elapsed_s': time.time() - started}), flush=True)
    if out is not None:
        out.close()
    report = {'complete': not failures, 'verify': args.verify, 'files': files,
              'bytes': total, 'elapsed_s': time.time() - started,
              'empty_files': empty, 'failures': failures}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    if failures:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
