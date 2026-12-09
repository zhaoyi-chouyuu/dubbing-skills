"""Read-only SRT reprint scan and occurrence/range ownership validation.

This checks assembly of frozen text, not recognition, speakers, or sound timing.
"""
import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(text):
    # Only layout whitespace and '- ' speaker separators; never fold kana,
    # punctuation, case, numbers, or real lexical repetitions.
    text = re.sub(r'(^|\s)-[ \t]+', r'\1', text)
    return re.sub(r'\s+', '', text)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_srt(path):
    text = path.read_text(encoding='utf-8-sig').replace('\r\n', '\n')
    rows = []
    pattern = r'(\d{2,}):(\d{2}):(\d{2}),(\d{3})'
    for block in re.split(r'\n\s*\n', text.strip()):
        lines = block.splitlines()
        if len(lines) < 3 or not lines[0].isdigit():
            raise ValueError('Malformed or empty SRT cue')
        match = re.fullmatch(pattern + ' --> ' + pattern, lines[1])
        if not match:
            raise ValueError('Invalid timestamp line: ' + lines[1])
        values = list(map(int, match.groups()))
        for offset in (0, 4):
            if values[offset + 1] >= 60 or values[offset + 2] >= 60:
                raise ValueError('Invalid minutes/seconds')
        def ms(v):
            return ((v[0] * 60 + v[1]) * 60 + v[2]) * 1000 + v[3]
        start, end = ms(values[:4]), ms(values[4:])
        body = '\n'.join(lines[2:])
        if start >= end or not canonical(body):
            raise ValueError('Nonpositive duration or empty payload')
        rows.append(dict(id=int(lines[0]), start=start, end=end, text=body,
                         payload=canonical(body)))
    if [r['id'] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError('Cue numbering must be sequential from 1')
    if any(a['start'] > b['start'] for a, b in zip(rows, rows[1:])):
        raise ValueError('Cue start times are out of order')
    return rows


def scan(rows, neighbours=3, max_gap=6000):
    flags = []
    for i, a in enumerate(rows):
        for b in rows[i + 1:i + 1 + neighbours]:
            if b['start'] - a['end'] > max_gap:
                continue
            x, y = a['payload'], b['payload']
            kind = None
            if x == y:
                kind = 'same_text'
            elif min(len(x), len(y)) >= 2 and (x in y or y in x):
                kind = 'short_inside_long'
            elif (min(len(re.sub(r'[^\wー]', '', x)), len(re.sub(r'[^\wー]', '', y))) >= 2 and
                  (re.sub(r'[^\wー]', '', x) in re.sub(r'[^\wー]', '', y) or
                   re.sub(r'[^\wー]', '', y) in re.sub(r'[^\wー]', '', x))):
                # Candidate search only: catch e.g. メイド服？ / メイド服が...
                # Ownership comparison above still retains every punctuation mark.
                kind = 'short_inside_long'
            elif any(x[-k:] == y[:k] for k in range(4, min(len(x), len(y)) + 1)):
                kind = 'suffix_prefix'
            if kind:
                flags.append(dict(key=f'{kind}:{a["id"]}:{b["id"]}', kind=kind,
                                  cue_ids=[a['id'], b['id']], text=[a['text'], b['text']]))
        lines = [canonical(x) for x in a['text'].splitlines()]
        if any(x and x == y for x, y in zip(lines, lines[1:])):
            flags.append(dict(key=f'internal_same_line:{a["id"]}',
                              kind='internal_same_line', cue_ids=[a['id']], text=[a['text']]))
    return flags


def validate_ownership(rows, inventory, ledger):
    failures, continuations = [], []
    frame_ms = inventory.get('frame_duration_ms', 0)
    if type(frame_ms) not in (int, float) or not math.isfinite(frame_ms) or not 0 <= frame_ms <= 1000:
        raise ValueError('frame_duration_ms must be a finite measured frame duration')
    units = {}
    for unit in inventory['units']:
        if not isinstance(unit['id'], str) or unit['id'] in units or not canonical(unit['text']):
            raise ValueError('Empty or duplicate source occurrence ID/text')
        if not isinstance(unit.get('source_ref'), str) or not unit['source_ref'].strip():
            raise ValueError('Each frozen occurrence requires a source_ref')
        units[unit['id']] = canonical(unit['text'])
    if not units:
        raise ValueError('Empty frozen source inventory')
    cue_map = {}
    for cue in ledger['cues']:
        if type(cue['cue_id']) is not int or cue['cue_id'] in cue_map:
            raise ValueError('Duplicate/invalid ledger cue ID')
        cue_map[cue['cue_id']] = cue['parts']
    if set(cue_map) != {r['id'] for r in rows}:
        failures.append(dict(kind='ledger_cue_set_mismatch'))
    counts = {u: Counter() for u in units}
    seen_parts, last_end = {}, {}
    for row in rows:
        parts = cue_map.get(row['id'], [])
        rendered = []
        if not parts:
            failures.append(dict(kind='unowned_output', cue_id=row['id']))
        for index, part in enumerate(parts):
            unit, start, end = part['unit_id'], part['start'], part['end']
            if unit not in units or type(start) is not int or type(end) is not int:
                raise ValueError('Unknown source or noninteger range')
            if not 0 <= start < end <= len(units[unit]):
                raise ValueError('Source range outside canonical occurrence text')
            rendered.append(units[unit][start:end])
            signature = (unit, start, end)
            reference = part.get('continuation_of')
            if reference is not None:
                if (not isinstance(reference, list) or len(reference) != 2 or
                        any(type(v) is not int for v in reference)):
                    raise ValueError('continuation_of must be [cue_id, part_index]')
                prior = seen_parts.get(tuple(reference))
                # At most one declared video frame of layout gap, never an
                # arbitrary scene gap. Every continuation still needs review.
                if (reference[0] != row['id'] - 1 or prior != signature or
                        not -2 <= row['start'] - rows[reference[0] - 1]['end'] <= frame_ms + 2):
                    failures.append(dict(kind='invalid_continuation', cue_id=row['id'], part_index=index))
                continuations.append(dict(key=f'continuation:{row["id"]}:{index}',
                                          kind='continuation', cue_ids=[reference[0], row['id']],
                                          source_id=unit, range=[start, end]))
            else:
                counts[unit].update(range(start, end))
                if start < last_end.get(unit, 0):
                    failures.append(dict(kind='source_order_or_reuse', source_id=unit, cue_id=row['id']))
                last_end[unit] = end
            seen_parts[(row['id'], index)] = signature
        if ''.join(rendered) != row['payload']:
            failures.append(dict(kind='output_reconstruction_mismatch', cue_id=row['id']))
    for unit, text in units.items():
        missing = [i for i in range(len(text)) if counts[unit][i] == 0]
        reused = [i for i in range(len(text)) if counts[unit][i] > 1]
        if missing or reused:
            failures.append(dict(kind='source_character_consumption', source_id=unit,
                                 missing_count=len(missing), reused_count=len(reused),
                                 missing_indices=missing[:40], reused_indices=reused[:40]))
    return failures, continuations, len(units)


def audit(srt, units=None, ledger=None, reviews=None, require_ledger=False):
    rows = read_srt(srt)
    report = dict(input=str(srt), input_sha256=sha(srt), cue_count=len(rows), read_only=True,
                  scope='frozen_text_assembly_only_not_audio', failures=[], flags=[], source_count=None)
    if (units is None) != (ledger is None):
        raise ValueError('--units and --ledger must be supplied together')
    if require_ledger and ledger is None:
        report['failures'].append(dict(kind='missing_ownership_proof'))
    flags = scan(rows)
    if ledger:
        data = read_json(ledger)
        if data.get('srt_sha256') != report['input_sha256'] or data.get('units_sha256') != sha(units):
            report['failures'].append(dict(kind='stale_proof_hash'))
        else:
            failures, continued, count = validate_ownership(rows, read_json(units), data)
            report['failures'].extend(failures)
            flags.extend(continued)
            report['source_count'] = count
        report['units_sha256'] = sha(units)
        report['ledger_sha256'] = sha(ledger)
    decisions = {}
    if reviews:
        review = read_json(reviews)
        if (review.get('srt_sha256') != report['input_sha256'] or
                (ledger and (review.get('units_sha256') != report['units_sha256'] or
                             review.get('ledger_sha256') != report['ledger_sha256']))):
            report['failures'].append(dict(kind='stale_review_hash'))
        else:
            for item in review['decisions']:
                if item['key'] in decisions:
                    raise ValueError('Duplicate review key')
                decisions[item['key']] = item
    continuation_pairs = {tuple(x['cue_ids']) for x in flags if x['kind'] == 'continuation'}
    for flag in flags:
        decision = decisions.get(flag['key'], {})
        allowed = {'distinct_utterances', 'true_repetition'}
        if flag['kind'] == 'continuation':
            allowed = {'verified_display_continuation'}
        elif tuple(flag['cue_ids']) in continuation_pairs:
            allowed.add('verified_display_continuation')
        reviewed = (decision.get('decision') in allowed and
                    isinstance(decision.get('evidence'), str) and
                    len(decision['evidence'].strip()) >= 8 and
                    decision['evidence'].strip().casefold() not in
                    {'already reviewed', 'confirmed', 'reviewed', 'verified', 'todo', '已核对确认无误'})
        flag['status'] = 'reviewed_text_evidence' if reviewed else 'needs_review'
        if reviewed:
            flag['review'] = decision
    report['flags'] = flags
    report['pending_keys'] = [x['key'] for x in flags if x['status'] == 'needs_review']
    report['unused_review_keys'] = sorted(set(decisions) - {x['key'] for x in flags})
    report['status'] = ('failed' if report['failures'] else
                        'needs_review' if report['pending_keys'] else
                        'text_checks_passed' if ledger else 'scan_only_no_flags')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('srt', type=Path)
    parser.add_argument('--units', type=Path)
    parser.add_argument('--ledger', type=Path)
    parser.add_argument('--reviews', type=Path)
    parser.add_argument('--require-ledger', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inputs = [x.resolve() for x in (args.srt, args.units, args.ledger, args.reviews) if x]
    if args.output.resolve() in inputs:
        parser.error('Report must not overwrite any input')
    try:
        report = audit(args.srt, args.units, args.ledger, args.reviews, args.require_ledger)
    except (ValueError, KeyError, TypeError, IndexError, OSError) as error:
        report = dict(status='failed', read_only=True, failures=[dict(kind='invalid_input', detail=str(error))])
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(status=report['status'], failures=len(report['failures']),
                          pending=len(report.get('pending_keys', []))), ensure_ascii=False))
    return 2 if report['failures'] else 1 if report.get('pending_keys') else 0


if __name__ == '__main__':
    raise SystemExit(main())
