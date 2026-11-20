"""Resume the official MFInstSeg download using bounded HTTP byte ranges."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile

URL = ('https://drive.usercontent.google.com/download?'
       'id=1T2sHlL-4qlsXTxu3AMBB4h-N1I5VqNky&export=download&confirm=t')
SIZE = 1_801_353_969


def download(target: Path, workers: int, chunk_size: int) -> None:
    if target.exists():
        if target.stat().st_size != SIZE:
            raise ValueError(f'Existing archive has the wrong size: {target}')
        with ZipFile(target) as archive:
            print(f'{target}: {len(archive.infolist())} archive entries')
        return
    parts = target.with_name(target.name + '.ranges')
    parts.mkdir(parents=True, exist_ok=True)
    ranges = [(i, min(i + chunk_size, SIZE) - 1) for i in range(0, SIZE, chunk_size)]

    def fetch(start, end):
        count = end - start + 1
        part = parts / f'{start:012d}-{end:012d}.bin'
        if part.exists() and part.stat().st_size == count:
            return part
        pending = part.with_suffix('.partial')
        response = subprocess.run([
            'curl', '--fail', '--location', '--silent', '--show-error', '--retry', '3',
            '--connect-timeout', '15', '--max-time', '120', '--max-filesize', str(count),
            '--range', f'{start}-{end}', '--dump-header', '-', '--output', str(pending), URL,
        ], check=True, capture_output=True, text=True)
        matches = re.findall(r'^Content-Range:\s*bytes\s+(\d+)-(\d+)/(\d+)', response.stdout, re.I | re.M)
        if not matches or tuple(map(int, matches[-1])) != (start, end, SIZE) or pending.stat().st_size != count:
            raise RuntimeError(f'Server returned an unexpected response for bytes {start}-{end}')
        pending.replace(part)
        return part

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, start, end) for start, end in ranges]
        for index, future in enumerate(as_completed(futures), start=1):
            future.result()
            if index % 5 == 0 or index == len(futures):
                print(f'{index}/{len(futures)} ranges verified', flush=True)

    assembling = target.with_suffix('.assembling')
    with assembling.open('wb') as output:
        for start, end in ranges:
            with (parts / f'{start:012d}-{end:012d}.bin').open('rb') as source:
                shutil.copyfileobj(source, output, 1024 * 1024)
    with ZipFile(assembling) as archive:
        print(f'{len(archive.infolist())} entries in the ZIP directory', flush=True)
    if assembling.stat().st_size != SIZE:
        raise RuntimeError('Incorrect assembled archive size')
    assembling.replace(target)
    print(f'Completed {target}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--chunk-mib', type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16 or not 1 <= args.chunk_mib <= 32:
        parser.error('Use 1-16 workers and 1-32 MiB ranges')
    download(args.output, args.workers, args.chunk_mib * 1024 * 1024)
