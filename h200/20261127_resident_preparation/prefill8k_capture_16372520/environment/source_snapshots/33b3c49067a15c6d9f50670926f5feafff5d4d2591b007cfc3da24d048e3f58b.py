#!/usr/bin/env python3
"""Fail before expensive GPU initialization when scratch file headroom is unsafe."""
import argparse
import datetime
import json
import os
import re
import subprocess
from pathlib import Path


def parse_quota(output, mount):
    tokens = output.split()
    try:
        offset = tokens.index(mount)
    except ValueError as error:
        raise ValueError('requested filesystem quota row missing') from error
    values = tokens[offset + 1:offset + 9]
    if len(values) != 8:
        raise ValueError('incomplete quota row')
    def count(value):
        if not re.fullmatch(r'[0-9]+\*?', value):
            raise ValueError('invalid quota counter: ' + value)
        return int(value.rstrip('*'))
    used, soft, hard = map(count, values[4:7])
    # Zero means unlimited, never a reason to ignore a finite alternate limit.
    limits = [v for v in (soft, hard) if v]
    if not limits:
        raise ValueError('finite inode quota not reported')
    return dict(files_used=used, files_limit=min(limits),
                files_available=min(limits)-used)


def evaluate(output, mount, minimum):
    if minimum < 10000:
        raise ValueError('minimum below reviewed 10000-file campaign floor')
    result = parse_quota(output, mount)
    result.update(minimum_files=minimum,
                  status='passed' if result['files_available'] >= minimum else 'rejected')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mount', default='/storage/scratch1')
    parser.add_argument('--minimum-files', type=int, default=10000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  uid=os.getuid(), mount=args.mount,
                  scope='Storage admission only; no GPU, correctness or performance qualification')
    code = 1
    try:
        observed = subprocess.run(['lfs','quota','-u',str(os.getuid()),args.mount],
                                  capture_output=True, text=True, timeout=30, check=True)
        result['raw_quota'] = observed.stdout
        result.update(evaluate(observed.stdout, args.mount, args.minimum_files))
        code = 0 if result['status'] == 'passed' else 1
    except Exception as error:
        result.update(status='rejected', error=repr(error))
    # Caller uses /tmp so quota exhaustion cannot prevent recording rejection.
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)
    raise SystemExit(code)


if __name__ == '__main__':
    main()
