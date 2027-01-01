"""Metadata-only recommendations with explicit unknowns and honest ties."""
from __future__ import annotations

import copy
import itertools
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from videosuite import __version__
from videosuite.facts import SDR_TRANSFERS
from videosuite.fusion import _tier, _VERDICT_RANK, _playback_for_rank
from videosuite.pipeline import picture_prior
from videosuite.playback import evaluate
from videosuite.record import FACTS_VERSION, validate_record

_DIMENSIONS = ('width', 'hdr', 'bitrate', 'lossless_audio')
_HDR = {'hdr10', 'hdr10plus', 'hlg', 'dolby_vision'}
WIDTH_TOLERANCE = 0.01     # 3840 and 3838 pixels wide are one size: a crop of a few pixels says nothing about the picture
BITRATE_TOLERANCE = 0.02   # video bitrates this close count as equal: a gap under measurement uncertainty decides nothing
ESTIMATED_BITRATE_TOLERANCE = 0.10   # wider when either rate is total minus audio: it keeps container overhead and subtitles
_FULL_TRACK_LIST = ('matroska', 'mp4')   # their header lists every track, so a partial download still shows all of them


def _metadata(r):
    problems = validate_record(r)
    if problems or r.get('facts_version') != FACTS_VERSION:
        raise ValueError('invalid Quick record: ' + ', '.join(problems or ['facts version']))
    # Validate facts used by the prior, including fields older validators tolerate.
    json.dumps(r, allow_nan=False)
    video, hdr, audio, source = r['video'], r['hdr'], r['audio'], r['source']
    for name in ('width', 'picture_width', 'height', 'picture_height', 'bitrate_kbps'):
        v = video.get(name)
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0):
            raise ValueError('invalid numeric video.' + name)
    if any(f not in _HDR for f in hdr.get('formats', [])):
        raise ValueError('invalid HDR format')
    if source.get('probe_coverage') not in ('full', 'head', 'head_tail', 'failed'):
        raise ValueError('invalid probe coverage')
    if source.get('probe_coverage') != 'full' and not source.get('partial'):
        raise ValueError('partial facts must explicitly say partial')
    width = video.get('picture_width') or video.get('width')
    bitrate = video.get('bitrate_kbps')
    # Facts represents SDR with no HDR formats. Non-HEVC skips the DV probe;
    # HEVC needs a conclusive DV status before its metadata prior is known.
    dv_known = (video.get('codec') != 'hevc' or
                hdr.get('dolby_vision', {}).get('status') in ('ok', 'absent', 'no_dv'))
    # A partial file is SDR only when its stream's transfer characteristic was actually read as SDR (never from a missing read).
    explicit_sdr = str(video.get('color_transfer') or '').lower() in SDR_TRANSFERS
    hdr_known = bool(video.get('codec')) and dv_known and (
        bool(hdr.get('formats')) or not source.get('partial') or explicit_sdr)
    tracks_ok = bool(audio) and all(a.get('codec') and type(a.get('lossless')) is bool for a in audio)
    full_list = not source.get('partial') or (r['container'].get('format') in _FULL_TRACK_LIST and
                                              source.get('probe_coverage') in ('head', 'head_tail'))
    known = dict(width=bool(width), hdr=hdr_known, bitrate=bool(bitrate),
                 lossless_audio=any(a.get('lossless') is True for a in audio) or
                 (full_list and (tracks_ok if source.get('partial') else
                                 all(a.get('codec') and type(a.get('lossless')) is bool for a in audio))))
    if source.get('probe_coverage') == 'failed':
        known = dict.fromkeys(_DIMENSIONS, False)
    limitations = ['unknown ' + k for k, v in known.items() if not v]
    limitations.extend(source.get('caveats') or [])
    for flag in r['verification'].get('flags', []):
        limitations.append(str(flag.get('detail') or flag.get('code')))
    if r['verification'].get('vetoes'):
        limitations.append('verification veto: ' + ', '.join(r['verification']['vetoes']))
    return dict(metadata=list(picture_prior(r)), known=known,
                observed=dict(width=width, hdr=list(hdr.get('formats') or []), bitrate=bitrate,
                              lossless_audio=[a.get('lossless') for a in audio]),
                verification=copy.deepcopy(r['verification'])), limitations


def _compare(a, b, estimated=False):
    """-1/0/1 for known ordering/tie; None means an earlier fact is unknown.

    ``estimated``: either video rate is an estimate (total minus audio), so the bitrate tolerance is wider."""
    if 'playback' in a:
        pa, pb = a['playback'], b['playback']
        ka = (_tier(pa), _VERDICT_RANK.get(pa['verdict'], 3), -_playback_for_rank(pa))
        kb = (_tier(pb), _VERDICT_RANK.get(pb['verdict'], 3), -_playback_for_rank(pb))
        if ka != kb:
            return -1 if ka < kb else 1
    for i, dim in enumerate(_DIMENSIONS):
        if not a['known'][dim] or not b['known'][dim]:
            return None
        x, y = a['metadata'][i], b['metadata'][i]
        tolerance = ESTIMATED_BITRATE_TOLERANCE if estimated else BITRATE_TOLERANCE
        if dim == 'width' and abs(x - y) <= WIDTH_TOLERANCE * max(x, y):
            continue
        if dim == 'bitrate' and abs(x - y) <= tolerance * max(abs(x), abs(y)):
            continue
        if x != y:
            return -1 if x > y else 1
    return 0


def _order(records, basis, limitations, failures):
    ids = [r['id'] for r in records]
    guessed = {r['id'] for r in records if r['video'].get('bitrate_source') == 'container_minus_audio'}

    def compare(a, b):
        return _compare(basis[a], basis[b], estimated=a in guessed or b in guessed)

    wont = [i for i in ids if basis[i].get('playback', {}).get('verdict') == 'WONT_PLAY']
    playable = [i for i in ids if i not in wont]
    beaten_by = {i: set() for i in playable}
    complete = not failures and bool(records)
    for a, b in itertools.combinations(playable, 2):
        cmp = compare(a, b)
        if cmp is None:
            complete = False
        elif cmp < 0:
            beaten_by[b].add(a)
        elif cmp > 0:
            beaten_by[a].add(b)
    groups = []
    remaining = set(playable)
    unresolved = set()
    rank = 1
    while remaining:
        layer = [i for i in playable if i in remaining and not (beaten_by[i] & remaining)]
        if not layer:  # defensive: never claim a winner if an ordering helper becomes inconsistent
            layer = [i for i in playable if i in remaining]
            complete = False
        sufficient = all(compare(a, b) == 0 for a, b in itertools.combinations(layer, 2))
        sufficient = sufficient and all(compare(a, b) is not None
                                        for a in layer for b in unresolved)
        # A lone unknown record still has inadequate evidence for an estimate.
        if len(ids) == 1 and not all(basis[layer[0]]['known'].values()):
            sufficient, complete = False, False
        status = ('tie' if len(layer) > 1 else 'estimated') if sufficient else 'insufficient'
        notes = list(dict.fromkeys(n for i in layer for n in limitations[i]))
        if not sufficient:
            unresolved.update(layer)
            notes.append('An earlier discriminating fact is unknown; no ordering is established within this group.')
        groups.append(dict(rank=rank if sufficient else None, ids=layer, status=status,
                           basis={i: basis[i] for i in layer}, limitations=notes))
        rank += len(layer)
        remaining.difference_update(layer)
    if wont:
        groups.append(dict(rank=None, ids=wont, status='insufficient', basis={i: basis[i] for i in wont},
                           limitations=list(dict.fromkeys(['WONT_PLAY: excluded from playable recommendations'] +
                                                          [n for i in wont for n in limitations[i]]))))
    winners = groups[0]['ids'] if complete and playable and groups[0]['status'] != 'insufficient' else []
    return dict(groups=groups, winner_ids=winners, coverage_complete=complete)


def recommend(records: List[dict], *, results: str, device: Optional[str] = None, player: Optional[str] = None,
              primary_player: Optional[str] = None, targets: Sequence[Tuple[dict, dict]] = (), fs: Optional[str] = None,
              lang: str = 'eng', failures: Sequence[dict] = ()) -> Dict[str, Any]:
    if results not in ('overall', 'device', 'both'):
        raise ValueError('invalid Quick results')
    recs = copy.deepcopy(records)
    basis, limitations = {}, {}
    names = set()
    for r in recs:
        metadata, notes = _metadata(r)
        if r['id'] in basis or r['source']['path'] in names:
            raise ValueError('duplicate Quick records')
        names.add(r['source']['path'])
        basis[r['id']], limitations[r['id']] = metadata, notes
    doc = dict(schema='videosuite-quick/1', tool_version=__version__, results=results, measurement='metadata', records=recs,
               overall=_order(recs, basis, limitations, failures) if results in ('overall', 'both') else None,
               devices={}, selected=dict(device=device if results != 'overall' else None,
                                         player=primary_player if results != 'overall' else None),
               alternatives=[], failures=list(copy.deepcopy(failures)), settings=None)
    if results != 'overall':
        if not targets:
            raise ValueError('Device/Both Quick requires evaluated targets')
        if primary_player is not None and (player not in ('all', primary_player) or
                not any(p['id'] == device and pl['id'] == primary_player for p, pl in targets)):
            raise ValueError('primary player must belong to the evaluated device/player selection')
        for prof, pl in targets:
            if device is not None and prof['id'] != device:
                raise ValueError('Quick target belongs to another device')
            key = prof['id'] + '/' + pl['id']
            if key in doc['devices']:
                raise ValueError('duplicate Quick target')
            device_basis = copy.deepcopy(basis)
            for r in recs:
                owner = prof.get('settings') or {}
                pb = evaluate(r, prof, pl, usb_filesystem=fs or owner.get('usb_filesystem'), lang=lang)
                pb['audio_output'] = owner.get('audio_output')
                pb['usb_filesystem'] = fs or owner.get('usb_filesystem')
                device_basis[r['id']]['playback'] = pb
            order = _order(recs, device_basis, limitations, failures)
            doc['devices'][key] = order
            if primary_player is not None and pl['id'] != primary_player:
                doc['alternatives'].append(dict(device=prof['id'], player=pl['id'], order=copy.deepcopy(order)))
    return doc
