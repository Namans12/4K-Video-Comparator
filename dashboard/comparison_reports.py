"""Opaque per-run registry. Serve verified bytes from an opened file, never a generic path."""
from __future__ import annotations

import ctypes
import hashlib
import html as _html
import json
import math
import ntpath
import os
import re
import stat
import threading
from pathlib import Path
from typing import List, Sequence
from urllib.parse import quote

from fastapi import HTTPException
from starlette.responses import Response

_lock = threading.RLock()
_registry = {}
_ID = re.compile(r'[A-Za-z0-9_-]{1,128}')
_KINDS = {'.json': 'json', '.txt': 'text', '.html': 'html', '.log': 'log'}
_CSP = ("sandbox; default-src 'none'; script-src 'none'; connect-src 'none'; "
        "style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'self'")


def forget_run(run_id: str) -> None:
    with _lock:
        for key in [key for key in _registry if key[0] == run_id]:
            del _registry[key]


def _refuse():
    raise HTTPException(404, 'Report unavailable or changed.')


def _plain(path: Path) -> Path:
    # Inspect raw ancestors BEFORE resolve: junctions must never disappear in canonicalization.
    if (not path.is_absolute() or '..' in path.parts or ':' in str(path)[2:] or
            str(path).startswith(('\\\\', '//'))):
        _refuse()
    for ancestor in (path, *path.parents):
        info = ancestor.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            _refuse()
    return path.resolve(strict=True)


def _identity(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _handle_path(stream):
    """Verify the actual Windows opened handle, closing the check/open path-swap race."""
    import msvcrt
    from ctypes import wintypes as w
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    fn = api.GetFinalPathNameByHandleW
    fn.argtypes = [w.HANDLE, w.LPWSTR, w.DWORD, w.DWORD]
    fn.restype = w.DWORD
    buf = ctypes.create_unicode_buffer(32768)
    count = fn(msvcrt.get_osfhandle(stream.fileno()), buf, len(buf), 0)
    if not count or count >= len(buf):
        _refuse()
    text = buf.value
    return Path(text[4:] if text.startswith('\\\\?\\') else text)


def _read(path, root, expected=None):
    try:
        canonical_root, canonical = _plain(root), _plain(path)
        if canonical.parent != canonical_root:
            _refuse()
        with open(path, 'rb') as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                _refuse()
            if os.name == 'nt' and ntpath.normcase(str(_handle_path(stream))) != ntpath.normcase(str(canonical)):
                _refuse()
            if expected is not None and _identity(before) != tuple(expected['identity']):
                _refuse()
            data = stream.read()
            after = os.fstat(stream.fileno())
            if (_identity(before) != _identity(after) or _identity(path.stat()) != _identity(after)
                    or _plain(path) != canonical or _plain(root) != canonical_root):
                _refuse()
        digest = hashlib.sha256(data).hexdigest()
        if expected is not None and digest != expected['sha256']:
            _refuse()
        return data, digest, _identity(after)
    except (OSError, ValueError, RuntimeError):
        _refuse()


def register_reports(run_id: str, reports_dir: Path, known_outputs: Sequence[Path]) -> List[dict]:
    if not _ID.fullmatch(run_id):
        _refuse()
    root = Path(reports_dir)
    refs = []
    for raw in known_outputs:
        path = Path(raw)
        if path.suffix.lower() not in _KINDS or any(ord(c) < 32 for c in path.name):
            _refuse()
        _, digest, identity = _read(path, root)
        rid = hashlib.sha256(f'{run_id}:{path.name}'.encode('utf-8')).hexdigest()[:16]
        entry = dict(path=path, root=root, identity=identity, sha256=digest, name=path.name, kind=_KINDS[path.suffix.lower()])
        with _lock:
            existing = _registry.get((run_id, rid))
            if existing and existing != entry:
                _refuse()
            _registry[(run_id, rid)] = entry
        refs.append(dict(report_id=rid, name=path.name, kind=entry['kind'],
                         url=f'/comparison/runs/{run_id}/reports/{rid}', sha256=digest))
    return refs


def _entry(run_id, report_id):
    if not _ID.fullmatch(run_id) or not _ID.fullmatch(report_id):
        _refuse()
    with _lock:
        entry = _registry.get((run_id, report_id))
        if entry is None:
            _refuse()
        return dict(entry)


def resolve_report(run_id: str, report_id: str) -> Path:
    entry = _entry(run_id, report_id)
    _read(entry['path'], entry['root'], entry)
    return entry['path']


THEMES = ('dark', 'light')
_HTML_OPEN = re.compile(rb'<html(?=[\s>])([^>]*)>', re.IGNORECASE)
_HEAD_CLOSE = re.compile(rb'</head\s*>', re.IGNORECASE)
_NO_TOGGLE = b'<style>.theme-toggle,canvas{display:none!important}</style>'
# N16: the preview frame runs no scripts, so it never carries any. Whatever the report's script is marked with, every
# <script> element, every inline on* handler and every javascript: address is removed from the PREVIEW bytes only.
_SCRIPT = re.compile(rb'<script\b[^>]*>(?:.*?</script\s*>|.*\Z)', re.IGNORECASE | re.DOTALL)
_STRAY_SCRIPT_CLOSE = re.compile(rb'</script\s*>', re.IGNORECASE)
_TAG = re.compile(rb'<[A-Za-z][^\s>/]*(?:"[^"]*"|\'[^\']*\'|[^>"\'])*>')
_TAG_HEAD = re.compile(rb'<[A-Za-z][^\s>/]*')
_ATTRIBUTE = re.compile(rb'\s*([^\s"\'<>/=]+)(?:\s*=\s*("[^"]*"|\'[^\']*\'|[^\s"\'>]+))?|\s*/|\s*["\'<]')
_JS_URL = re.compile(rb'^["\']?\s*javascript:', re.IGNORECASE)
_COMMENT = re.compile(rb'<!--.*?(?:-->|\Z)', re.DOTALL)
_INVISIBLE = re.compile(r'[\x00-\x20\x7f]+')


def _is_js_url(value: bytes) -> bool:
    """A javascript: address however it is written: quoted, entity-encoded (java&#115;cript:) or split by tabs and newlines."""
    if _JS_URL.match(value):
        return True
    text = _html.unescape(value.decode('latin-1').strip('"\''))
    return _INVISIBLE.sub('', text).lower().startswith('javascript:')


def _clean_tag(match: 're.Match[bytes]') -> bytes:
    tag = match.group(0)
    head = _TAG_HEAD.match(tag)
    body_start, closing = head.end(), tag.endswith(b'/>')
    inner = tag[body_start:-2] if closing else tag[body_start:-1]
    kept, dropped = [], False
    pos = 0
    while pos < len(inner):
        m = _ATTRIBUTE.match(inner, pos)
        if m is None or m.end() == pos:
            kept.append(inner[pos:])
            break
        name, value = m.group(1), m.group(2)
        if name is not None and (name.lower().startswith(b'on') or (value is not None and _is_js_url(value))):
            dropped = True
        else:
            kept.append(m.group(0))
        pos = m.end()
    if not dropped:
        return tag
    return tag[:body_start] + b''.join(kept) + (b'/>' if closing else b'>')


def strip_active_content(data: bytes) -> bytes:
    """Remove comments, script elements, inline event handlers and javascript: addresses (a static, script-free page).
    Comments go first, so a "<script>" inside a comment cannot swallow the page text up to the next closing tag."""
    data = _COMMENT.sub(b'', data)
    data = _SCRIPT.sub(b'', data)
    data = _STRAY_SCRIPT_CLOSE.sub(b'', data)
    return _TAG.sub(_clean_tag, data)


def themed_preview(data: bytes, theme: str | None) -> bytes:
    """The bytes the in-app preview shows: the report page in the app's theme, without its dead theme button, scripts and empty chart boxes.

    The frame runs no scripts, so the report's own toggle cannot work. Only this response changes; the stored file,
    its hash and the Export download are never touched."""
    data = strip_active_content(data)
    html = _HTML_OPEN.search(data)
    if theme == 'dark' and html is not None and b'data-theme' not in html.group(1).lower():
        data = data[:html.end(1)] + b' data-theme="dark"' + data[html.end(1):]
    head = _HEAD_CLOSE.search(data)
    if head is not None:
        return data[:head.start()] + _NO_TOGGLE + data[head.start():]
    html = _HTML_OPEN.search(data)
    return data[:html.end()] + _NO_TOGGLE + data[html.end():] if html is not None else _NO_TOGGLE + data


def serve_report(run_id: str, report_id: str, *, download: bool = False, theme: str | None = None) -> Response:
    entry = _entry(run_id, report_id)
    data, _, _ = _read(entry['path'], entry['root'], entry)
    if entry['kind'] == 'html' and not download:
        data = themed_preview(data, theme)
    headers = {'Content-Security-Policy': _CSP, 'X-Content-Type-Options': 'nosniff',
               'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer',
               'Content-Disposition': ('attachment' if download else 'inline') +
               "; filename=report; filename*=UTF-8''" + quote(entry['name'], safe='')}
    return Response(data, media_type='text/html' if entry['kind'] == 'html' else 'text/plain', headers=headers)


# ── what a report says about its pair (QA round 4, P3, P8, R1) ─────────────────
# Read from the engine's own report and passed on as it is: nothing here decides or scores anything.

def _folders(path: str) -> List[str]:
    return [part for part in re.split(r'[\\/]+', path) if part]


def display_names(paths: Sequence[str]) -> List[str]:
    """The name of each file for people: its file name, and the nearest folder that differs when another file has the
    same name (capitals do not count). When no single folder tells it apart from every such file, the few that do
    ("Movie.mkv (in One, F1)"), and a number when even those read the same. Never a whole path. The same rule as ``fileTitle`` in src/ui/text.ts."""
    parts = [_folders(p) for p in paths]
    out = []
    for i, mine in enumerate(parts):
        same = [o for j, o in enumerate(parts) if j != i and o and mine and o[-1].lower() == mine[-1].lower()
                and [x.lower() for x in o] != [x.lower() for x in mine]]
        depths = range(2, len(mine) + 1) if same else ()
        alike = {d: [o for o in same if len(o) >= d and o[-d].lower() == mine[-d].lower()] for d in depths}
        chosen = next(([d] for d in depths if not alike[d]), None)
        if chosen is None:                            # no one folder does it: the nearest ones that do so together
            chosen, left = [], same
            for d in depths:
                still = [o for o in left if any(o is x for x in alike[d])]
                if len(still) < len(left):
                    chosen, left = [d, *chosen], still
        name = mine[-1] if mine else ''
        out.append((name, [mine[-d] for d in chosen or []], '/'.join(mine).lower()))
    read = [(name.lower(), [f.lower() for f in where]) for name, where, _ in out]
    titles = []
    for i, (name, where, path) in enumerate(out):
        twins = list(dict.fromkeys(o[2] for o, r in zip(out, read) if r == read[i]))
        extra = [*where, *([f'version {twins.index(path) + 1}'] if len(twins) > 1 else [])]
        titles.append(f"{name} ({'in ' if where else ''}{', '.join(extra)})" if extra else name)
    return titles


def _text(value) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _number(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _leans(comparison: dict) -> dict | None:
    leans = comparison.get('picture_leans')
    why = _text(leans.get('why')) if isinstance(leans, dict) else None
    if why is None:
        return None
    axes = {a.get('name'): _text(a.get('display_name')) for a in comparison.get('axis_results') or [] if isinstance(a, dict)}
    metrics = comparison.get('category_winners') or {}
    checks = []
    for kind in ('axis', 'metric'):
        for row in leans.get('axes' if kind == 'axis' else 'metrics') or []:
            better = {'video1': 0, 'video2': 1}.get(row.get('leader')) if isinstance(row, dict) else None
            label = (axes.get(row.get('axis')) or _text(row.get('label'))) if better is not None else None
            if label is None:
                continue
            shown = metrics.get(row.get('metric')) if kind == 'metric' else None
            checks.append(dict(kind=kind, label=label, better=better, values=[_number(row.get('v1')), _number(row.get('v2'))],
                               percent=_number(row.get('margin_pct')),
                               even=isinstance(shown, dict) and shown.get('display_even') is True))
    return dict(why=why, checks=checks) if checks else None


def _areas(comparison: dict) -> List[dict]:
    """The report's own result per picture area: its key, both scores and which file it calls better (None: the same). An
    area the report did not use (``active`` false) or did not score is left out."""
    out = []
    for row in comparison.get('axis_results') or []:
        key = _text(row.get('name')) if isinstance(row, dict) and row.get('active') is not False else None
        values = [_number(row.get('score_v1')), _number(row.get('score_v2'))] if key else [None]
        if None not in values and row.get('winner') in ('video1', 'video2', 'tie'):
            out.append(dict(key=key, values=values, better={'video1': 0, 'video2': 1}.get(row['winner'])))
    return out


def _seen(comparison: dict) -> dict:
    """More facts about the pair for the short answer, only those the report has: the average ``brightness`` of both pictures,
    what the ``hdr`` really is (the report's own verdicts) and the areas that were ``not_measured``."""
    facts, hdr = comparison.get('picture_facts'), comparison.get('hdr_assessment')
    light = facts.get('brightness') if isinstance(facts, dict) else None
    light = [_number(v) for v in light] if isinstance(light, list) and len(light) == 2 else [None]
    real = [_text(v.get('verdict')) if isinstance(v, dict) else None for v in (hdr.get('video1'), hdr.get('video2'))] if isinstance(hdr, dict) else [None]
    blank = [_text(r.get('name')) for r in comparison.get('axis_results') or []
             if isinstance(r, dict) and r.get('active') is False and str(r.get('inactive_reason') or '').startswith('Not measured')]
    out = dict(brightness=None if None in light else light, hdr=None if None in real else real, not_measured=[k for k in blank if k] or None)
    return {k: v for k, v in out.items() if v is not None}


def _standing(comparison: dict) -> dict:
    """This pair's own result, whatever the other files of the run did. ``clear`` is the ranking's clear win for two files (a
    hard win more than 4 points ahead). ``weak``: the frames matched badly, few of them could be read (a damaged file), or
    the report doubts it is the same film."""
    scores = [_number(comparison.get(k)) for k in ('video1_score', 'video2_score')]
    lead = {'video1': 0, 'video2': 1}.get(comparison.get('winner'))
    matched = _number(comparison.get('alignment_confidence'))
    notes = comparison.get('confidence_notes')
    doubt = any(isinstance(n, str) and (n.startswith('Content check:') or 'could be decoded' in n) for n in (notes if isinstance(notes, list) else []))
    return dict(lead=lead, clear=lead is not None and None not in scores and comparison.get('classification') == 'hard_win' and scores[lead] - scores[1 - lead] > 4,
                weak=matched is None or matched < 0.75 or doubt or bool(comparison.get('match_warning')) or comparison.get('confidence_basis') == 'picture_uncertain')


def read_pair(report_path: Path, labels: Sequence = ()) -> dict:
    """What the JSON report of one pair says: ``names`` (the report's own Video 1, Video 2 order, told apart by folder;
    None when unknown), ``folders``, ``leans`` (measured, not trusted enough to decide) and ``measured_at`` (the size
    note when the two pictures differ in size). ``labels`` are the names to use when the report cannot be read."""
    try:
        data = json.loads(Path(report_path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        data = None
    data = data if isinstance(data, dict) else {}
    videos = [v if isinstance(v, dict) else {} for v in (data.get('video1'), data.get('video2'))]
    plain = [(_folders(_text(v.get('filename')) or '') or [None])[-1] for v in videos]
    folders = [(_folders(_text(v.get('folder')) or '') or [None])[-1] for v in videos]
    if not all(plain):
        plain, folders = [(_folders(_text(x) or '') or [None])[-1] for x in labels], [None, None]
    names = None
    if len(plain) == 2 and all(plain):
        names = display_names([f'{f}/{n}' if f else n for f, n in zip(folders, plain)])
        names = [n if len(n) <= 255 else p for n, p in zip(names, plain)]
    comparison = data.get('comparison') if isinstance(data.get('comparison'), dict) else {}
    size = comparison.get('measured_at')
    return dict(names=names, files=list(zip(plain, folders)) if names else [], leans=_leans(comparison), areas=_areas(comparison), standing=_standing(comparison), seen=_seen(comparison),
                measured_at=_text(size.get('note')) if isinstance(size, dict) else None)


def pair_note(pair: dict, ids: Sequence[str] | None = None) -> dict | None:
    """The part of ``read_pair`` a screen shows, or None when the report has nothing to add."""
    if pair['names'] is None or not (pair['leans'] or pair['measured_at']):
        return None
    return dict(names=pair['names'], ids=list(ids) if ids else None, leans=pair['leans'], measured_at=pair['measured_at'])
