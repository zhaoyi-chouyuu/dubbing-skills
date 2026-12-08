"""Supplement canonical V26 validator; strict text, source parsing and actual gaps. Read-only."""
import argparse
import json
import sys
from srt_audit import digest, load_protections, read_srt, save_report, scan

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('original')
    p.add_argument('aligned')
    p.add_argument('--encoding', default='utf-8-sig')
    p.add_argument('--protected', help='evidence bound to aligned SRT hash; no geometry exemptions')
    p.add_argument('--output')
    args = p.parse_args()
    try:
        hashes = [digest(args.original), digest(args.aligned)]
        o = read_srt(args.original, args.encoding)
        a = read_srt(args.aligned, args.encoding)
        failures = []
        if len(o) != len(a):
            failures.append({'gate': 'COUNT', 'original': len(o), 'aligned': len(a)})
        for x, y in zip(o, a):
            if x.lines != y.lines:
                failures.append({'gate': 'EXACT_TEXT_AND_LINE_BREAKS', 'id': x.id})
        for c in a:
            if c.end - c.start < 398:
                failures.append({'gate': 'DUR', 'id': c.id, 'ms': c.end - c.start})
        for left, right in zip(a, a[1:]):
            gap = right.start - left.end
            if gap < 31:
                failures.append({'gate': 'GAP', 'ids': [left.id, right.id], 'ms': gap})
        raw = __import__('pathlib').Path(args.aligned).read_bytes()
        if not raw.startswith(b'\xef\xbb\xbf') or b'\r' in raw:
            failures.append({'gate': 'ENCODING_LF', 'detail': 'V26 final must be UTF-8 BOM with LF'})
        protections = load_protections(args.protected, a, hashes[1])
        records = scan(a, protections)
        pending = [r['id'] for r in records if r['status'] in {'needs_review', 'protected_review'}]
        report = {'original': args.original, 'aligned': args.aligned, 'sha256': hashes,
                  'read_only': True, 'failures': failures, 'pending_ids': pending, 'residue_scan': records,
                  'scope': 'Sequential dialogue alignment only. Does not validate audio, source mappings or mixed on-screen/overlap assembly.'}
        save_report(report, args.output, [args.original, args.aligned, args.protected])
        if hashes != [digest(args.original), digest(args.aligned)]:
            raise ValueError('input changed during check; report invalid')
        print(json.dumps({'failures': failures, 'pending_ids': pending, 'output': args.output}, ensure_ascii=False))
        return 1 if failures or pending else 0
    except (OSError, ValueError, TypeError, LookupError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2

if __name__ == '__main__':
    sys.exit(main())
