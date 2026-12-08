"""Read-only SRT residue candidates; never proves speech absence or modifies subtitles."""
import argparse
import json
import sys
from srt_audit import digest, load_protections, read_srt, save_report, scan

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input')
    p.add_argument('--encoding', default='utf-8-sig')
    p.add_argument('--max-ms', type=int, default=800)
    p.add_argument('--abut-ms', type=int, default=120)
    p.add_argument('--protected', help='hash-bound evidence JSON; does not bypass review')
    p.add_argument('--output', help='JSON report; must not alias any input')
    args = p.parse_args()
    try:
        h = digest(args.input)
        cues = read_srt(args.input, args.encoding)
        protections = load_protections(args.protected, cues, h)
        records = scan(cues, protections, args.max_ms, args.abut_ms)
        pending = [r['id'] for r in records if r['status'] in {'needs_review', 'protected_review'}]
        report = {'input': args.input, 'input_sha256': h, 'cue_count': len(cues),
                  'max_ms': args.max_ms, 'abut_ms': args.abut_ms, 'read_only': True,
                  'pending_ids': pending, 'records': records,
                  'limitation': 'No audio/reference comparison; no deletion decisions. Short unknowns still require normal full-text review.'}
        save_report(report, args.output, [args.input, args.protected])
        if digest(args.input) != h:
            raise ValueError('input changed during scan; report invalid')
        print(json.dumps({'cue_count': len(cues), 'records': len(records), 'pending_ids': pending, 'output': args.output}, ensure_ascii=False))
        if not args.output:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1 if pending else 0
    except (OSError, ValueError, TypeError, LookupError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2

if __name__ == '__main__':
    sys.exit(main())
