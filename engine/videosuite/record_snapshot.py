"""Validated immutable facts transport; no probing or cache access."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

from videosuite.record import FACTS_VERSION, record_id, validate_record

SCHEMA = 'videosuite-record-snapshot/1'
MAX_BYTES = 20 * 1024 * 1024


def _finite(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError('snapshot contains non-finite number')
    if isinstance(value, dict):
        for item in value.values():
            _finite(item)
    elif isinstance(value, list):
        for item in value:
            _finite(item)


def _validate(records, candidates, require_full):
    if not isinstance(records, list) or not isinstance(candidates, list):
        raise ValueError('records and candidates must be lists')
    _finite([records, candidates])
    ids, paths, names = set(), set(), set()
    by_path = {}
    for r in records:
        problems = validate_record(r)
        if problems or r.get('facts_version') != FACTS_VERSION:
            raise ValueError('invalid record: ' + ', '.join(problems or ['facts version']))
        src = r['source']
        p = src.get('path')
        if not p or not os.path.isabs(p) or os.path.abspath(p) != p:
            raise ValueError('record path must be canonical absolute path')
        if require_full and (src.get('partial') or src.get('probe_coverage') != 'full'):
            raise ValueError('Full requires full records, not partial input')
        if not require_full and src.get('probe_coverage') != 'full' and not src.get('partial'):
            raise ValueError('detached partial record must explicitly say partial')
        if src.get('probe_coverage') not in ('full', 'head', 'head_tail', 'failed'):
            raise ValueError('invalid probe coverage')
        if r['hdr']['dolby_vision'].get('status') not in ('ok', 'absent', 'no_dv', 'rpu_missing', 'unknown', 'not_scanned', 'error'):
            raise ValueError('invalid Dolby Vision status')
        if r['id'] in ids or p in by_path:
            raise ValueError('duplicate record ID/path')
        ids.add(r['id'])
        by_path[p] = r
    matched = set()
    for c in candidates:
        if not isinstance(c, dict) or set(c) != {'path', 'id', 'status', 'reason', 'size', 'mtime_ns'}:
            raise ValueError('invalid candidate fields')
        p = c['path']
        if not isinstance(p, str) or not os.path.isabs(p) or os.path.abspath(p) != p:
            raise ValueError('candidate path must be canonical absolute path')
        name = os.path.normcase(os.path.basename(p))
        key = os.path.normcase(p)
        if key in paths or name in names:
            raise ValueError('duplicate candidate path/name')
        paths.add(key)
        names.add(name)
        for field in ('size', 'mtime_ns'):
            v = c[field]
            if v is not None and (type(v) is not int or v < 0):
                raise ValueError('invalid candidate stat')
        if c['status'] == 'ready':
            r = by_path.get(p)
            if r is None or r['id'] != c['id'] or c['reason'] is not None:
                raise ValueError('candidate correspondence mismatch')
            if c['size'] is None or c['mtime_ns'] is None:
                raise ValueError('missing candidate stat')
            if not r['source'].get('partial') and (r['id'] != record_id(p, c['size'], c['mtime_ns']) or r['container']['size_bytes'] != c['size']):
                raise ValueError('record identity/stat mismatch')
            matched.add(p)
        elif c['status'] == 'unreadable':
            if c['id'] is not None or p in by_path or not isinstance(c['reason'], str) or not c['reason']:
                raise ValueError('invalid unreadable candidate')
        else:
            raise ValueError('invalid candidate status')
    if matched != set(by_path):
        raise ValueError('unexpected record/candidate correspondence')


def make_record_snapshot(records: List[dict], candidates: List[dict], *, require_full: bool = True) -> Dict[str, Any]:
    _validate(records, candidates, require_full)
    body = copy.deepcopy(dict(facts_version=FACTS_VERSION, records=records, candidates=candidates))
    data = json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
    if len(data) > MAX_BYTES:
        raise ValueError('snapshot exceeds 20 MiB')
    return dict(schema=SCHEMA, records_digest=hashlib.sha256(data).hexdigest(), **body)


def read_record_snapshot(path: Path, paths: Sequence[str], *, require_full: bool = True) -> Dict[str, Any]:
    try:
        with Path(path).open('rb') as stream:
            data = stream.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError('snapshot exceeds 20 MiB')
        doc = json.loads(data)
        if not isinstance(doc, dict) or doc.get('schema') != SCHEMA or doc.get('facts_version') != FACTS_VERSION:
            raise ValueError('invalid snapshot schema/facts version')
        expected = make_record_snapshot(doc['records'], doc['candidates'], require_full=require_full)
        if doc.get('records_digest') != expected['records_digest']:
            raise ValueError('snapshot digest mismatch')
        actual_paths = [c['path'] for c in doc['candidates']]
        if list(paths) != actual_paths:
            raise ValueError('snapshot submitted paths mismatch')
        partial = {r['source']['path'] for r in doc['records'] if r['source'].get('partial')}
        for c in doc['candidates']:
            if not require_full and c['path'] in partial:
                continue  # detached partial evidence never establishes a current full-file identity
            try:
                st = os.stat(c['path'])
            except OSError:
                if c['status'] == 'ready' or c['size'] is not None:
                    raise ValueError('source stat changed')
                continue
            if (st.st_size, st.st_mtime_ns) != (c['size'], c['mtime_ns']):
                raise ValueError('source stat changed')
        return doc
    except (OSError, KeyError, TypeError, UnicodeError) as exc:
        raise ValueError(f'invalid snapshot: {exc}') from exc
