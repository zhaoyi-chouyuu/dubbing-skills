"""Strict, read-only primitives for host SRT checks. No model/media inference."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

TS = re.compile(r'(\d{2,3}):([0-5]\d):([0-5]\d),(\d{3}) --> (\d{2,3}):([0-5]\d):([0-5]\d),(\d{3})')

@dataclass(frozen=True)
class Cue:
    id: int
    start: int
    end: int
    lines: tuple[str, ...]

    def record(self):
        return {'id': self.id, 'start_ms': self.start, 'end_ms': self.end,
                'duration_ms': self.end - self.start, 'lines': list(self.lines)}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_srt(path, encoding='utf-8-sig'):
    raw = Path(path).read_bytes()
    text = raw.decode(encoding, errors='strict').replace('\r\n', '\n').replace('\r', '\n')
    if not text.strip():
        raise ValueError('empty SRT')
    entries = []
    for n, block in enumerate(re.split(r'\n[ \t]*\n(?:[ \t]*\n)*', text.strip('\n')), 1):
        lines = block.split('\n')
        if len(lines) < 3 or lines[0] != str(n):
            raise ValueError(f'block {n}: missing/nonsequential index or empty text')
        m = TS.fullmatch(lines[1])
        if not m or any('-->' in ln or not ln.strip() for ln in lines[2:]):
            raise ValueError(f'block {n}: invalid timecode, merged block or empty text line')
        v = [int(x) for x in m.groups()]
        start = ((v[0] * 60 + v[1]) * 60 + v[2]) * 1000 + v[3]
        end = ((v[4] * 60 + v[5]) * 60 + v[6]) * 1000 + v[7]
        if end <= start:
            raise ValueError(f'block {n}: nonpositive duration')
        if entries and start < entries[-1].start:
            raise ValueError(f'block {n}: start order reversed')
        entries.append(Cue(n, start, end, tuple(lines[2:])))
    return entries

def normal(line):
    # No punctuation, kana, speaker-label or Unicode compatibility folding.
    return re.sub(r'\s+', '', line)

def load_protections(path, cues, input_sha256):
    if not path:
        return {}
    data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict) or data.get('input_sha256') != input_sha256:
        raise ValueError('protection manifest hash must match current input')
    if not isinstance(data.get('cues'), list):
        raise ValueError('protection manifest cues must be a list')
    result = {}
    for item in data['cues']:
        if not isinstance(item, dict):
            raise ValueError('invalid protection entry')
        i = item.get('id')
        if type(i) is not int or not 1 <= i <= len(cues) or i in result:
            raise ValueError('invalid/duplicate protected cue ID')
        if item.get('kind') not in {'real_repetition', 'overlap', 'screen', 'independent'}:
            raise ValueError(f'#{i}: invalid protection kind')
        if any(not isinstance(item.get(k), str) or not item[k].strip() for k in ['reason', 'evidence']):
            raise ValueError(f'#{i}: protection requires reason and evidence')
        result[i] = item
    return result

def scan(cues, protections=None, max_ms=800, abut_ms=120):
    if max_ms <= 0 or abut_ms < 0:
        raise ValueError('thresholds must be positive max-ms and nonnegative abut-ms')
    protections = protections or {}
    records = []
    for pos, c in enumerate(cues):
        prev = cues[pos - 1] if pos else None
        nxt = cues[pos + 1] if pos + 1 < len(cues) else None
        short = c.end - c.start <= max_ms
        keys = [normal(x.lstrip('-').strip()) for x in c.lines]
        same_lines = any(a == b for a, b in zip(keys, keys[1:]))
        dual = len(c.lines) >= 2 and all(re.match(r'^\s*-\s+', ln) for ln in c.lines)
        overlap = bool((prev and prev.end > c.start) or (nxt and c.end > nxt.start))
        repeated_neighbor = bool((prev and c.lines == prev.lines) or (nxt and c.lines == nxt.lines))
        if not (short or same_lines or dual or overlap or repeated_neighbor or c.id in protections):
            continue
        reasons = []
        if same_lines:
            reasons.append('adjacent_same_lines_engine_dedup_risk')
        if dual:
            reasons.append('explicit_two_speaker_layout')
        if overlap:
            reasons.append('overlapping_interval_possible_simultaneous_speech')
        if repeated_neighbor:
            reasons.append('repeated_neighbor_possible_real_repetition')
        bridge = bool(short and len(c.lines) == 2 and prev and nxt and
                      normal(c.lines[0]) == normal(prev.lines[-1]) and
                      normal(c.lines[1]) == normal(nxt.lines[0]) and
                      0 <= c.start - prev.end <= abut_ms and
                      0 <= nxt.start - c.end <= abut_ms)
        if bridge:
            reasons.append('directional_neighbor_covered_bridge_not_speech_proof')
        if c.id in protections:
            status = 'protected_confirmed'
            reasons.append('explicit_evidence_manifest')
        elif same_lines or dual or overlap or repeated_neighbor:
            status = 'protected_review'
        elif bridge:
            status = 'needs_review'
        else:
            status = 'short_independent_or_unknown'
            reasons.append('short_duration_alone_does_not_authorize_deletion')
        records.append({**c.record(), 'status': status, 'reasons': reasons,
                        'previous': prev.record() if prev else None,
                        'next': nxt.record() if nxt else None,
                        'protection': protections.get(c.id)})
    return records

def save_report(report, output, inputs):
    if output:
        dest = Path(output).resolve()
        for p in inputs:
            if p:
                source = Path(p).resolve()
                if dest == source or (dest.exists() and dest.samefile(source)):
                    raise ValueError('report path aliases an input; refused')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
