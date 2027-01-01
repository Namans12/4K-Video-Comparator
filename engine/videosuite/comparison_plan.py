"""All-selected scheduling and CLI options, separate from legacy shortlist policy."""
from __future__ import annotations

import argparse
import copy
import itertools
import os
from typing import Any, Dict, List, Optional, Tuple

from videosuite import __version__
from videosuite.pipeline import estimate_pixel_minutes
from videosuite.record_snapshot import make_record_snapshot


def add_compare_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--all-candidates', action='store_true', help='accurate round robin of every readable input')
    parser.add_argument('--plan', action='store_true', help='emit facts and estimate without writing output or cache')
    parser.add_argument('--results', choices=('overall', 'device', 'both'), default='both')
    parser.add_argument('--records', metavar='FILE', help='validated immutable record snapshot')
    parser.add_argument('--audio-output', choices=('tv_speakers', 'soundbar', 'avr'))
    parser.add_argument('--primary-player', metavar='ID', help='chosen player, independent of --player all')


def load_run_targets(*, device: str, player: str, primary_player: Optional[str] = None,
                     fs: Optional[str], audio_output: Optional[str]) -> Tuple[List[Tuple[dict, dict]], Dict[str, Any]]:
    """Apply ephemeral conditions before calibration's existing condition enforcement."""
    from videosuite import cli
    profiles = cli.load_profiles()
    targets = cli._select_targets(profiles, device, player)
    if primary_player is not None:
        if device == 'all' or not any(p['id'] == device and pl['id'] == primary_player for p, pl in targets):
            raise cli.UsageError('--primary-player must belong to the specific --device and --player selection')
        if player not in ('all', primary_player):
            raise cli.UsageError('--player must be all or the primary player')
    if audio_output is not None and (audio_output not in cli.suite_settings.AUDIO_OUTPUTS or device == 'all'):
        raise cli.UsageError('--audio-output requires a specific device and valid output')
    selected = {p['id']: p for p, _ in targets}
    loaded = copy.deepcopy(cli.suite_settings.load_settings())
    # Ignore unselected devices' rules; evaluate only the requested device(s).
    data = loaded['data']
    data['devices'] = {k: v for k, v in data['devices'].items() if k in selected}
    data['rule_overrides'] = [e for e in data['rule_overrides'] if e['device'] in selected]
    if audio_output is not None:
        entry = data['devices'].setdefault(device, dict(usb_filesystem=None, audio_output=None, players={}))
        entry['audio_output'] = audio_output
    merged, report = cli.suite_settings.apply_settings(selected, loaded, cli_fs=fs)
    for error in report['errors']:
        print(f'videosuite: settings: {error}', file=cli.sys.stderr)
    return cli._select_targets(merged, device, player), report


def build_candidates(paths, records, failures=()):
    by_path = {r['source']['path']: r for r in records}
    reasons = {f['path']: f['reason'] for f in failures}
    candidates = []
    for p in paths:
        try:
            st = os.stat(p)
            size, mtime = st.st_size, st.st_mtime_ns
        except OSError:
            size, mtime = None, None
        r = by_path.get(p)
        candidates.append(dict(path=p, id=r['id'] if r else None, status='ready' if r else 'unreadable',
                               reason=None if r else reasons.get(p, 'not readable'), size=size, mtime_ns=mtime))
    return candidates


def plan_comparison(records: List[dict], candidates: List[dict], *, results: str, mode: str = 'accurate') -> Dict[str, Any]:
    if results not in ('overall', 'device', 'both') or mode != 'accurate':
        raise ValueError('all-selected comparison requires accurate mode and valid results')
    snapshot = make_record_snapshot(records, candidates)
    return dict(schema='videosuite-compare-plan/1', tool_version=__version__, results=results, selection='all', mode=mode,
                records=snapshot['records'], candidates=snapshot['candidates'], records_digest=snapshot['records_digest'],
                pairs=[dict(a=a['id'], b=b['id']) for a, b in itertools.combinations(records, 2)],
                estimate=estimate_pixel_minutes(len(records), mode, records),
                failures=[dict(path=c['path'], reason=c['reason']) for c in candidates if c['status'] != 'ready'])
