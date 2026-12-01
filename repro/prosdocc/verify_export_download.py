"""Verify the locally downloaded checkpoint-verification export and write a receipt.

Checks, without extracting anything to disk:
  * every <name>.tar.gz matches archives.sha256 computed on the cluster;
  * every member of every archive matches <name>.files.sha256 (same file set);
  * generated_data.tar.gz (cluster-generated files under data/infraocc) matches its hash
    and generated_data.files.sha256 member by member;
  * the mirrored shared run root matches run_root_files.sha256 and run_root_symlinks.txt.
The receipt is what cleanup_checkpoint_verification.py requires before deleting.
"""
import argparse
import hashlib
import json
import os
import tarfile
from pathlib import Path

RUN_ID = 'prosd_20261115T015944Z'


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def read_sums(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        digest, name = line.split(None, 1)
        out[name.lstrip('*').removeprefix('./')] = digest
    return out


def check_archive(path, expected_sha, expected_members):
    """Hash the archive and every member while streaming; returns (files, bytes)."""
    assert sha256_file(path) == expected_sha, f'archive hash mismatch: {path.name}'
    seen, total = {}, 0
    with tarfile.open(path, 'r|gz') as tar:
        for info in tar:
            assert not (info.issym() or info.islnk()), f'link in archive: {info.name}'
            if not info.isfile():
                continue
            h = hashlib.sha256()
            src = tar.extractfile(info)
            while block := src.read(1 << 22):
                h.update(block)
            seen[info.name] = h.hexdigest()
            total += info.size
    assert seen == expected_members, f'member mismatch in {path.name}'
    return len(seen), total


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--export', type=Path, required=True, help='local copy of RUN_ROOT/export_verify')
    p.add_argument('--run-root', type=Path, required=True, help='local mirror of RUN_ROOT (without export_verify)')
    p.add_argument('--receipt', type=Path, required=True)
    args = p.parse_args()

    dirs = args.export.joinpath('dirs.txt').read_text().split()
    archives = read_sums(args.export / 'archives.sha256')
    names = sorted(d.replace('/', '__') + '.tar.gz' for d in dirs)
    assert sorted(archives) == names, (sorted(archives), names)
    total_bytes, members = 0, 0
    for name in names:
        expected = read_sums(args.export / name.replace('.tar.gz', '.files.sha256'))
        n, size = check_archive(args.export / name, archives[name], expected)
        members, total_bytes = members + n, total_bytes + size
        print(f'ok {name}: {n} files')

    listed = args.export.joinpath('generated_data.list').read_text().splitlines()
    gen_members = read_sums(args.export / 'generated_data.files.sha256')
    assert sorted(gen_members) == sorted(listed), 'generated_data list/manifest differ'
    gen_sha = read_sums(args.export / 'generated_data.tar.gz.sha256')['generated_data.tar.gz']
    gen_files, gen_bytes = check_archive(args.export / 'generated_data.tar.gz', gen_sha, gen_members)
    print(f'ok generated_data.tar.gz: {gen_files} files, {gen_bytes} bytes')

    tree = read_sums(args.export / 'run_root_files.sha256')
    for rel, digest in tree.items():
        assert sha256_file(args.run_root / rel) == digest, f'run root mismatch: {rel}'
    local_links = sorted(f'./{p.relative_to(args.run_root)} -> {os.readlink(p)}'
                         for p in args.run_root.rglob('*') if p.is_symlink())
    remote_links = sorted(args.export.joinpath('run_root_symlinks.txt').read_text().splitlines())
    assert local_links == remote_links, (local_links, remote_links)

    receipt = dict(complete=True, run_id=RUN_ID, archives=archives, archive_members=members,
                   uncompressed_bytes=total_bytes, run_root_files=len(tree), run_root_symlinks=len(local_links),
                   archives_manifest_sha256=sha256_file(args.export / 'archives.sha256'),
                   run_root_manifest_sha256=sha256_file(args.export / 'run_root_files.sha256'),
                   dirs_sha256=sha256_file(args.export / 'dirs.txt'),
                   generated_data_files=gen_files, generated_data_bytes=gen_bytes,
                   generated_data_archive_sha256=gen_sha,
                   generated_data_manifest_sha256=sha256_file(args.export / 'generated_data.files.sha256'),
                   generated_data_list_sha256=sha256_file(args.export / 'generated_data.list'),
                   local_export=str(args.export.resolve()), local_run_root=str(args.run_root.resolve()))
    args.receipt.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'archives'}))


if __name__ == '__main__':
    main()
