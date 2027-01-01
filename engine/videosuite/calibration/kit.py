"""Plan calibration media and publish complete kits under a folder OS lock."""
from __future__ import annotations

import copy
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import stat
import threading
import time
from typing import Any, Callable, Dict, List, Mapping

from videosuite.playback import audio_key
from .catalogue import predict, validate_catalogue
from .clips import ClipUnavailable, tools_for
from .excerpt import ExcerptUnavailable, MAX_EXCERPT_BYTES, excerpt_window, select_source


class _Test(dict):
    """Public response fields plus private, frozen build inputs (not JSON fields)."""


def safe_stem(test_id: str, label: str) -> str:
    return re.sub(r'[^A-Za-z0-9_-]+', '_', f'{test_id}_{label}').strip('_')[:50] or 'clip'


def kit_filename(test_id: str, player: str, label: str, ext: str) -> str:
    if ext not in {'.mkv', '.mp4', '.m4v'}:
        raise ValueError('Unsupported kit extension')
    return safe_stem(test_id, f'{player}_{label}') + ext


def _observable(test, prediction):
    value = next((o['value'] for o in test['outcomes'] if o['id'] == prediction['outcome']), None)
    return value.get('out') if isinstance(value, dict) and str(test.get('rule')).startswith('hdr_map.') else value


def _bind_stream(test, record):
    """Bind track-specific excerpts by preserved order, not a guessed player ID."""
    kind = 'audio' if test['id'] == 'T10' else 'subtitle'
    selector = test['source']['selector']
    tracks = record.get('audio' if kind == 'audio' else 'subtitles') or []
    for ordinal, track in enumerate(tracks, 1):
        matches = (audio_key(track) == selector['audio_codec'] and track.get('profile') == selector['profile']
                   if kind == 'audio' else track.get('format') == selector['subtitle_codec'])
        if not matches:
            continue
        stream = {'kind': kind, 'index': track.get('index'), 'ordinal': ordinal,
                  'codec': track.get('codec') if kind == 'audio' else track.get('format'),
                  'profile': track.get('profile'), 'language': track.get('lang'), 'title': track.get('title')}
        label = (f"Select {kind} track {ordinal} (counting {kind} tracks from 1; "
                 f"language {stream['language'] or 'unknown'}; title {stream['title'] or 'unavailable'}; "
                 f"codec {stream['codec']}" + (f", {stream['profile']}" if stream['profile'] else '') + "). ")
        test['instruction'] = (label + "If you cannot select this track, record Not sure. " + test['instruction'])
        # Resolve from this stream before predictions are computed.
        test['rule'] = 'audio.' + audio_key(track) if kind == 'audio' else 'subtitles.' + track['format']
        return stream
    raise ValueError('Selected source has no matching calibration stream')


def plan_kit(catalogue, profiles, records: List[dict], players: List[str], *, deep_dv: bool = False) -> Dict[str, Any]:
    errors = validate_catalogue(catalogue, profiles)
    if errors:
        raise ValueError('; '.join(errors))
    known = [p['id'] for p in profiles[catalogue['device']]['players']]
    requested = list(dict.fromkeys(players or known))
    if set(requested) - set(known):
        raise ValueError('Unknown calibration player')
    requested = ['builtin_usb'] + [p for p in requested if p != 'builtin_usb']
    result = {'catalogue_version': catalogue['version'], 'players': requested, 'tests': []}
    for original in catalogue['tests']:
        test = copy.deepcopy(original)
        test['device'] = catalogue['device']
        source = test['source']
        kind = source['kind']
        record, window, stream = None, None, None
        reason, status, estimate, file = None, 'ready', 0, None
        if kind == 'invented':
            estimate = 32 * 2**20  # conservative reservation for eight-second synthetic media
            missing = [tool for tool in tools_for(source['recipe']) + ['ffprobe'] if not shutil.which(tool)]
            if missing:
                status, reason = 'unavailable', 'Missing required tools: ' + ', '.join(missing)
        elif kind == 'excerpt':
            selector = copy.deepcopy(source['selector'])
            if test['id'] == 'T06' and not deep_dv:
                selector.pop('verify_el', None)
            usable = [r for r in records if isinstance((r.get('source') or {}).get('path'), str)
                      and Path(r['source']['path']).is_file() and excerpt_window(r) is not None]
            record = select_source(usable, selector)
            if test['id'] == 'T06' and record is None:
                selector.pop('verify_el', None)
                record = select_source(usable, selector)
            if record is not None:
                file = record['source']['path']
                window = excerpt_window(record)
                if test['id'] in ('T10', 'T11'):
                    stream = _bind_stream(test, record)
            if record is None or not window or not Path(file).is_file():
                status, reason, estimate = 'needs_real_file', 'No online matching source with known duration and bitrate', None
            else:
                estimate = min(MAX_EXCERPT_BYTES, int(window[1] * record['container']['overall_bitrate_kbps'] * 125))
            dv = ((record or {}).get('hdr') or {}).get('dolby_vision') or {}
            if status == 'ready':
                tools = ['ffmpeg', 'ffprobe']
                if (dv.get('profile') is not None or dv.get('status') == 'ok'
                        or 'dolby_vision' in ((record or {}).get('hdr') or {}).get('formats', [])):
                    tools.append('dovi_tool')
                missing = [tool for tool in tools if not shutil.which(tool)]
                if missing:
                    status, reason = 'unavailable', 'Missing required tools: ' + ', '.join(missing)
            if test['id'] == 'T06':
                if deep_dv and dv.get('status') == 'ok' and dv.get('el_type') in ('FEL', 'MEL'):
                    test['rule'] = 'hdr_map.dv_p7_' + dv['el_type'].lower()
                else:
                    test['class'], test['rule'] = 'informational', None
                    reason = 'layer type unknown' + ('; ' + reason if reason else '')
        manual = kind == 'manual'
        predictions = {p: predict(test, profiles, p) for p in requested if p in test['players']}
        base = _observable(test, predictions.get('builtin_usb', {'outcome': None}))
        selected = [p for p in predictions if p == 'builtin_usb' or _observable(test, predictions[p]) != base]
        public = _Test(test=test['id'], title=test['title'], **{'class': test['class']},
                       players=selected, manual=manual, instruction=test['instruction'], question=test['question'],
                       outcomes=[{'id': o['id'], 'text': o['text']} for o in test['outcomes']],
                       prediction={p: predictions[p] for p in selected},
                       source={'kind': kind, 'status': status, 'file': file, 'est_bytes': estimate, 'reason': reason})
        public.details = {'test': test, 'record': copy.deepcopy(record), 'window': window, 'stream': stream,
                          'source_folders': [r['source']['path'] for r in records if (r.get('source') or {}).get('path')]}
        result['tests'].append(public)
    return result


def _related(a, b):
    return a == b or a in b.parents or b in a.parents


def _linked(path):
    try:
        info = path.lstat()
        return path.is_symlink() or bool(getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    except FileNotFoundError:
        return False


def _safe_output(out, plan):
    raw = Path(os.path.abspath(out))
    if any(_linked(p) for p in (raw, *raw.parents)):
        raise ValueError('Unsafe output: symlink or junction ancestor')
    out = Path(os.path.realpath(raw))
    package = Path(__file__).resolve().parents[1]
    protected = [package, package.parent]
    for test in plan['tests']:
        paths = getattr(test, 'details', {}).get('source_folders', [])
        if test['source']['file']:
            paths = paths + [test['source']['file']]
        protected.extend(Path(os.path.realpath(p)).parent for p in paths)
    if any(_related(out, p) for p in protected) or any((p / 'videosuite' / '__init__.py').is_file() for p in (out, *out.parents)):
        raise ValueError('Unsafe output: repository, package or source folder')
    if '&' in str(out) or '%' in str(out):
        raise ValueError('Unsafe output: folder names cannot contain & or %')
    def inaccessible(error):
        raise ValueError(f'Unsafe output: cannot inspect folder: {error}')
    if out.is_dir():
        for folder, directories, _ in os.walk(out, followlinks=False, onerror=inaccessible):
            if (Path(folder) / 'videosuite' / '__init__.py').is_file():
                raise ValueError('Unsafe output: contains a repository root')
            directories[:] = [name for name in directories if not _linked(Path(folder) / name)]
    return out


@contextmanager
def _build_lock(out):
    """One stable lock inode; never unlink it or infer ownership from its age."""
    lock = out / '.build.lock'
    if _linked(lock):
        raise ValueError('Unsafe build lock')
    with lock.open('a+b') as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b'\0')
            handle.flush()
        end = time.monotonic() + 30
        while True:
            try:
                handle.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= end:
                    raise ValueError('Build output is locked by another build')
                time.sleep(.05)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, obj):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _publish(source, destination):
    if os.name == 'nt':
        # Windows rename refuses an existing destination, including on exFAT.
        os.rename(source, destination)
    else:
        # POSIX rename replaces destinations; link provides exclusive creation.
        os.link(source, destination)


def _recover(out, stage):
    if _linked(stage) or not stage.is_dir():
        raise ValueError('Unsafe abandoned stage')
    journal = stage / 'journal.json'
    if _linked(journal):
        raise ValueError('Unsafe stage journal')
    if journal.exists():
        try:
            data = json.loads(journal.read_text('utf-8'))
            entries = data['published']
            # The durable marker is authoritative. Also cover a kill immediately
            # after kit.json publication, before its marker could be written.
            complete = data.get('state') == 'committed'
            kit_entry = next((e for e in entries if e.get('name') == 'kit.json'), None)
            if not complete and kit_entry and not _linked(out / 'kit.json') and (out / 'kit.json').is_file():
                complete = _sha(out / 'kit.json') == kit_entry['sha256']
            if complete:
                shutil.rmtree(stage)
                return
            for entry in entries:
                name = entry['name']
                if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_-]+\.(?:mkv|mp4|m4v)|kit\.json', name):
                    raise ValueError('Unsafe journal name')
                path = out / name
                staged = stage / name
                owned = entry.get('linked', True)
                if not owned and entry.get('method') == 'rename' and not staged.exists():
                    owned = True
                if not owned and staged.is_file() and path.is_file() and not _linked(path):
                    owned = os.path.samefile(staged, path)
                if owned and not _linked(path) and path.is_file() and _sha(path) == entry['sha256']:
                    path.unlink()
        except (KeyError, TypeError, json.JSONDecodeError) as exc:
            raise ValueError('Unreadable abandoned build journal') from exc
    shutil.rmtree(stage)


def _jobs(plan):
    jobs = []
    for test in plan['tests']:
        if test['manual'] or test['source']['status'] != 'ready':
            continue
        details = getattr(test, 'details', None)
        if details is None:
            raise ValueError('Build requires the original plan_kit result')
        source = details['test']['source']
        recipe = source.get('recipe', test['test'])
        ext = '.mp4' if recipe.endswith('mp4') else '.mkv'
        if source['kind'] == 'excerpt':
            ext = Path(test['source']['file']).suffix.lower()
            if ext not in {'.mkv', '.mp4', '.m4v'}:
                ext = '.mkv'  # Other inputs are remuxed; C6 still verifies every copied stream.
        # One verified file can be played in every selected player.
        jobs.append((test, recipe, kit_filename(test['test'], 'all', test['title'], ext)))
    return jobs


def estimate_bytes(plan):
    sizes = [t['source']['est_bytes'] or 0 for t, _, _ in _jobs(plan)]
    return sum(sizes), max(sizes, default=0)


def _cap(test):
    return MAX_EXCERPT_BYTES if test['source']['kind'] == 'excerpt' else test['source']['est_bytes']


def _space_required(jobs):
    # Reserve every remaining file at its enforced cap, plus scratch/copy space
    # for the largest one (including DV extraction). Reuse this rule per file.
    caps = [_cap(test) for test, _, _ in jobs]
    return 1.1 * sum(caps) + 2 * max(caps, default=0)


def build_kit(plan: Dict[str, Any], out_dir: Path, *, builders: Mapping[str, Callable[[Path], Path]],
              cutters: Mapping[str, Callable[[Path], Path]], disk_free: Callable[[Path], int],
              log: Callable[[str], None] = print) -> Dict[str, Any]:
    out = _safe_output(out_dir, plan)
    out.mkdir(parents=True, exist_ok=True)
    with _build_lock(out):
        for abandoned in out.glob('.staging-*'):
            if re.fullmatch(r'\.staging-[0-9a-f]{12}', abandoned.name):
                _recover(out, abandoned)
        jobs = _jobs(plan)
        for name in ['kit.json'] + [name for _, _, name in jobs]:
            if os.path.lexists(out / name):
                raise ValueError(f'Output already exists: {name}')
        if disk_free(out) < _space_required(jobs):
            raise ValueError('Insufficient free space for calibration kit')
        build_id = secrets.token_hex(6)
        stage = out / ('.staging-' + build_id)
        stage.mkdir()
        journal = {'published': []}
        _write_json(stage / 'journal.json', journal)
        old_signal = None
        if threading.current_thread() is threading.main_thread():
            old_signal = signal.getsignal(signal.SIGTERM)
            def terminated(signum, frame):
                raise KeyboardInterrupt('Build terminated')
            signal.signal(signal.SIGTERM, terminated)
        try:
            descriptors, unavailable, files = [], [], {}
            for index, (test, recipe, name) in enumerate(jobs, 1):
                log(f'[{index}/{len(jobs)}] {test["test"]} {recipe}: writing')
                destination = stage / name
                try:
                    cap = _cap(test)
                    if disk_free(out) < _space_required(jobs[index - 1:]):
                        raise ValueError('Insufficient free space before file')
                    functions = builders if test['source']['kind'] == 'invented' else cutters
                    builder = functions.get(recipe) or functions.get(test['test'])
                    if builder is None:
                        raise ClipUnavailable('No available builder/cutter')
                    produced = Path(builder(destination))
                    if produced != destination or _linked(destination) or not destination.is_file():
                        raise ValueError('Builder must return its assigned staged file')
                    size = destination.stat().st_size
                    if not 0 < size <= cap:
                        raise ClipUnavailable('Generated file exceeds reserved byte cap or is empty')
                    files[test['test']] = (name, size, _sha(destination))
                except (ClipUnavailable, ExcerptUnavailable) as exc:
                    destination.unlink(missing_ok=True)
                    unavailable.append({'test': test['test'], 'reason': str(exc)})
            for test in plan['tests']:
                if not test['manual'] and test['test'] not in files:
                    if not any(u['test'] == test['test'] for u in unavailable):
                        unavailable.append({'test': test['test'], 'reason': test['source']['reason'] or 'Unavailable'})
                    continue
                original = test.details['test']
                file = files.get(test['test'])
                for player in test['players']:
                    descriptors.append({'test': test['test'], 'player': player, 'title': test['title'],
                        'class': test['class'], 'rule': original.get('rule'), 'instruction': test['instruction'],
                        'question': test['question'], 'outcomes': copy.deepcopy(original['outcomes']),
                        'conditions': list(original['conditions']), 'manual': test['manual'],
                        'file': file[0] if file else None,
                        'source': {'kind': test['source']['kind'], 'file': test['source']['file'],
                                   'verification': {'sha256': file[2], 'bytes': file[1], 'status': 'verified'} if file else None},
                        'prediction': copy.deepcopy(test['prediction'][player])})
                    if original.get('required_conditions'):
                        descriptors[-1]['required_conditions'] = copy.deepcopy(original['required_conditions'])
                    if test.details.get('stream'):
                        descriptors[-1]['source']['stream'] = copy.deepcopy(test.details['stream'])
            content_hash = hashlib.sha256(json.dumps(descriptors, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
            kit_id = build_id + '-' + content_hash
            document = {'id': kit_id, 'kit_id': kit_id, 'catalogue_version': plan['catalogue_version'],
                        'built_at': datetime.now(timezone.utc).isoformat(), 'out': str(out), 'descriptors': descriptors}
            for name in [f[0] for f in files.values()] + ['kit.json']:
                if name == 'kit.json':
                    for desc in descriptors:
                        if desc['file'] and _sha(out / desc['file']) != desc['source']['verification']['sha256']:
                            raise ValueError('Published media SHA256 hash mismatch')
                    _write_json(stage / 'kit.json', document)
                digest = _sha(stage / name)
                # Intent is durable BEFORE publication, covering a crash between link and journal update.
                journal['published'].append({'name': name, 'sha256': digest, 'linked': False,
                                             'method': 'rename' if os.name == 'nt' else 'link'})
                _write_json(stage / 'journal.json', journal)
                _publish(stage / name, out / name)
                journal['published'][-1]['linked'] = True
                if name != 'kit.json':
                    # Track our exclusive publication's actual bytes for rollback
                    # even if they changed since descriptor verification.
                    journal['published'][-1]['sha256'] = _sha(out / name)
                else:
                    journal['state'] = 'committed'
                _write_json(stage / 'journal.json', journal)
                (stage / name).unlink(missing_ok=True)
            try:
                shutil.rmtree(stage)
            except OSError as exc:
                log(f'Kit committed; staging cleanup deferred until next build: {exc}')
            return {'kit_id': kit_id, 'out': str(out), 'descriptor_path': str(out / 'kit.json'),
                    'total_bytes': sum(f[1] for f in files.values()), 'descriptors': descriptors, 'unavailable': unavailable}
        except BaseException:
            if stage.exists():
                try:
                    _recover(out, stage)
                except OSError:
                    pass  # Preserve the original error; retry can finish recovery.
            raise
        finally:
            if old_signal is not None:
                signal.signal(signal.SIGTERM, old_signal)
