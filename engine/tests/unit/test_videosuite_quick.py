"""Metadata recommendations: real emitters, partial evidence and no pixels."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from videosuite import cli
from videosuite.pipeline import picture_prior
from videosuite.facts import mark_partial
from videosuite.record import validate_record
from test_videosuite_comparison_plan import fixed_records, PATHS, STATS


def emit_quick_documents(root, *, partial=False, include_alternatives=True):
    from videosuite.comparison_plan import build_candidates
    from videosuite.record_snapshot import make_record_snapshot
    root.mkdir(parents=True, exist_ok=True)
    records = fixed_records()
    records[0]['video']['width'] = records[0]['video']['picture_width'] = 3840
    if partial:
        for r in records:
            mark_partial(r, probed_bytes=512, real_size=r['container']['size_bytes'] * 10,
                         real_name=Path(r['source']['path']).name, coverage='head')
            r['video']['bitrate_kbps'] = None
    original_stat = os.stat
    def stat(p, *a, **kw):
        if str(p).startswith('C:\\plan4b-fixture-inputs'):
            assert not partial, 'detached partial paths must never be read'
            return STATS[str(p)]
        return original_stat(p, *a, **kw)
    # Candidate identities describe the retained partial source, not the real full file.
    candidates = [dict(path=p, id=r['id'], status='ready', reason=None, size=STATS[p].st_size,
                       mtime_ns=STATS[p].st_mtime_ns) for p, r in zip(PATHS, records)]
    transport = root / 'records.json'
    transport.write_text(json.dumps(make_record_snapshot(records, candidates, require_full=not partial)), encoding='utf-8')
    settings = root / 'settings.json'
    settings.write_text('{"schema":"videosuite-settings/1","devices":{},"rule_overrides":[]}', encoding='utf-8')
    documents = {}
    with patch('os.stat', stat), patch.dict(os.environ, VIDEOSUITE_SETTINGS=str(settings)):
        for result in ('overall', 'device', 'both'):
            out = io.StringIO()
            options = [] if result == 'overall' else ['--device', 'sony_bravia_8_ii', '--player',
                'all' if include_alternatives else 'just_player', '--primary-player', 'just_player']
            with contextlib.redirect_stdout(out):
                assert cli.main(['quick', '--records', str(transport), '--results', result, '--json', *options]) == 0
            doc = json.loads(out.getvalue())
            if doc['settings']:
                assert doc['settings']['path'] == str(settings)
                doc['settings']['path'] = '<SCRATCH>\\settings.json'
            documents[result] = doc
    return documents


def test_quick_overall_is_exact_picture_prior_with_tie_groups():
    from videosuite.quick import recommend
    records = fixed_records()
    records[0]['video']['width'] = records[0]['video']['picture_width'] = 3840
    before = copy.deepcopy(records)
    doc = recommend(records, results='overall')
    assert picture_prior(records[0]) > picture_prior(records[1]) == picture_prior(records[2])
    order = doc['overall']
    assert [g['ids'] for g in order['groups']] == [[records[0]['id']], [records[1]['id'], records[2]['id']]]
    assert order['groups'][1]['status'] == 'tie'
    assert order['winner_ids'] == [records[0]['id']]
    assert doc['devices'] == {} and doc['measurement'] == 'metadata'
    assert records == before


@pytest.mark.parametrize('codec,dv', [('h264', None), ('hevc', {'status': 'no_dv'})])
@pytest.mark.parametrize('results', ['overall', 'device'])
def test_real_sdr_probe_orders_bitrates_and_hdr_against_sdr(codec, dv, results):
    from videosuite.facts import record_from_probe
    from videosuite.quick import recommend
    from videosuite.comparison_plan import load_run_targets
    records = [record_from_probe(p, {'format_name': 'matroska', 'duration': 120.,
               'video': [{'codec': codec, 'width': 1920, 'height': 1080, 'color_transfer': 'bt709',
                          'bitrate_kbps': 20000. if i == 0 else 10000.}]}, dv=dv,
               size_bytes=STATS[p].st_size, mtime_ns=STATS[p].st_mtime_ns) for i, p in enumerate(PATHS[:2])]
    assert all(r['hdr']['formats'] == [] for r in records)
    assert fixed_records()[0]['hdr']['formats'] == records[0]['hdr']['formats']
    targets, _ = load_run_targets(device='sony_bravia_8_ii', player='just_player', primary_player='just_player', fs=None, audio_output=None)
    def order():
        doc = recommend(records, results=results, device='sony_bravia_8_ii', player='just_player',
                        primary_player='just_player', targets=targets)
        return doc['overall'] if results == 'overall' else doc['devices']['sony_bravia_8_ii/just_player']
    assert order()['winner_ids'] == [records[0]['id']]
    assert order()['coverage_complete']
    if results == 'overall':
        records[0]['hdr']['formats'] = ['hdr10']
        assert order()['winner_ids'] == [records[0]['id']]


@pytest.mark.parametrize('case', ['hevc_unknown', 'hevc_error', 'partial', 'no_video', 'failed'])
def test_empty_formats_stay_unknown_when_probe_cannot_establish_sdr(case):
    from videosuite.quick import recommend
    records = fixed_records()[:2]
    r = records[0]
    if case.startswith('hevc_'):
        r['video']['codec'] = 'hevc'
        r['hdr']['dolby_vision']['status'] = case.removeprefix('hevc_')
    elif case == 'partial':
        r['video'].pop('color_transfer', None)      # a transfer that was never read cannot make a partial file SDR (M07)
        mark_partial(r, probed_bytes=512, real_size=4096, real_name='A.mkv', coverage='head')
    elif case == 'no_video':
        r['video']['codec'] = None
    else:
        r['source']['probe_coverage'] = 'failed'
        r['source']['partial'] = True
    order = recommend(records, results='overall')['overall']
    assert not order['winner_ids'] and not order['coverage_complete']
    row = next(g['basis'][r['id']] for g in order['groups'] if r['id'] in g['ids'])
    assert row['known']['hdr'] is False


def test_later_layers_remain_insufficient_against_earlier_unresolved_members():
    from videosuite.quick import recommend
    records = fixed_records()
    records[0]['video']['picture_width'] = 3840
    records[2]['video']['picture_width'] = records[2]['video']['width'] = None
    groups = recommend(records, results='overall')['overall']['groups']
    assert [g['ids'] for g in groups] == [[records[0]['id'], records[2]['id']], [records[1]['id']]]
    assert all(g['status'] == 'insufficient' and g['rank'] is None for g in groups)


@pytest.mark.parametrize('field', ['width', 'hdr', 'bitrate', 'audio'])
def test_unknown_earlier_fact_makes_comparison_insufficient(field):
    from videosuite.quick import recommend
    records = fixed_records()
    r = records[0]
    r['source']['partial'] = True
    r['source']['probe_coverage'] = 'head'
    if field == 'width':
        r['video']['width'] = r['video']['picture_width'] = None
    elif field == 'hdr':
        r['hdr']['formats'] = []
    elif field == 'bitrate':
        r['video']['bitrate_kbps'] = None
    else:
        r['audio'] = []
    order = recommend(records, results='overall')['overall']
    assert order['winner_ids'] == []
    assert not order['coverage_complete']
    assert any(g['status'] == 'insufficient' for g in order['groups'])


def test_partial_missing_audio_or_bitrate_is_not_absence(tmp_path):
    docs = emit_quick_documents(tmp_path, partial=True)
    assert docs['overall']['overall']['winner_ids'] == []
    for group in docs['overall']['overall']['groups']:
        for row in group['basis'].values():
            assert row['known']['bitrate'] is False and row['known']['lossless_audio'] is False


@pytest.mark.parametrize('results', ['overall', 'device', 'both'])
def test_quick_never_runs_pixels_deep_dv_models_or_fusion(tmp_path, monkeypatch, results):
    def forbidden(*a, **kw):
        pytest.fail('Quick ran a forbidden stage')
    for name in ('run_pair', 'build_record', '_records', 'fuse', 'load_or_build_record', '_ffprobe_available'):
        monkeypatch.setattr(cli, name, forbidden)
    import videosuite.fusion
    monkeypatch.setattr(videosuite.fusion, 'fuse', forbidden)
    doc = emit_quick_documents(tmp_path)[results]
    assert doc['measurement'] == 'metadata'
    text = json.dumps(doc)
    assert 'quality_score' not in text and 'device_score' not in text


def test_quick_device_uses_playability_broken_tier_verdict_uncertainty_then_prior(monkeypatch):
    from videosuite import quick
    records = fixed_records()
    base = dict(verdict='PLAYS_WELL', score=90., score_range=[90., 90.], effective_hdr='SDR', effective_audio=None,
                evidence='inferred', issues=[])
    table = {r['id']: copy.deepcopy(base) for r in records}
    table[records[0]['id']].update(score=100., effective_hdr='wrong colours')
    table[records[1]['id']].update(score=95., score_range=[50., 100.])
    monkeypatch.setattr(quick, 'evaluate', lambda r, *a, **kw: table[r['id']])
    target = ({'id': 'tv', 'settings': {}}, {'id': 'player'})
    doc = quick.recommend(records, results='device', device='tv', player='player', primary_player='player', targets=[target])
    groups = doc['devices']['tv/player']['groups']
    assert [g['ids'][0] for g in groups] == [records[2]['id'], records[1]['id'], records[0]['id']]
    table[records[0]['id']]['verdict'] = 'WONT_PLAY'
    order = quick.recommend(records, results='device', targets=[target])['devices']['tv/player']
    assert order['groups'][-1]['rank'] is None
    assert order['groups'][-1]['basis'][records[0]['id']]['playback']['verdict'] == 'WONT_PLAY'


def test_quick_both_shares_records_and_keeps_requested_player(tmp_path, monkeypatch):
    from videosuite import quick
    seen = []
    actual = quick.evaluate
    def evaluate(r, prof, pl, **kw):
        seen.append((r['id'], prof['id'], pl['id']))
        return actual(r, prof, pl, **kw)
    monkeypatch.setattr(quick, 'evaluate', evaluate)
    docs = emit_quick_documents(tmp_path)
    assert len(seen) == 18 and len(set(seen)) == 9  # device and both each evaluate once
    assert docs['both']['selected']['player'] == 'just_player'
    assert docs['both']['records'] == docs['overall']['records']


def test_real_quick_just_player_plus_alternatives_partition(tmp_path):
    docs = emit_quick_documents(tmp_path)
    for key in ('device', 'both'):
        doc = docs[key]
        assert doc['selected'] == {'device': 'sony_bravia_8_ii', 'player': 'just_player'}
        assert list(doc['devices']) == ['sony_bravia_8_ii/' + p for p in ('builtin_usb', 'kodi', 'just_player')]
        assert [a['player'] for a in doc['alternatives']] == ['builtin_usb', 'kodi']
        for a in doc['alternatives']:
            assert a['device'] == 'sony_bravia_8_ii'
            assert a['order'] == doc['devices'][a['device'] + '/' + a['player']]
        assert all(not validate_record(r) for r in doc['records'])


@pytest.mark.parametrize('mutation', ['number', 'enum'])
def test_quick_contract_rejects_malformed_numeric_or_enum(mutation):
    from videosuite.quick import recommend
    records = fixed_records()
    records[0]['future_key'] = {'tolerated': True}
    assert recommend(records, results='overall')['records'][0]['future_key']
    if mutation == 'number':
        records[0]['video']['picture_width'] = 'bad'
    else:
        records[0]['hdr']['formats'] = ['imaginary_hdr']
    with pytest.raises(ValueError):
        recommend(records, results='overall')


def test_quick_imports_no_pixel_or_model_modules_in_fresh_process(tmp_path):
    import subprocess
    import sys
    code = ('import sys; from pathlib import Path; from test_videosuite_quick import emit_quick_documents; '
            'emit_quick_documents(Path(sys.argv[1]), partial=True); '
            'assert not any(n in sys.modules for n in ("videosuite.pixel","torch","cv2","neural_iqa"))')
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parent), PYTHONIOENCODING='utf-8')
    proc = subprocess.run([sys.executable, '-c', code, str(tmp_path / 'fresh')], env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize('dimension', ['hdr', 'bitrate', 'audio'])
def test_each_known_metadata_dimension_matches_unchanged_prior(dimension):
    from videosuite.quick import recommend
    records = fixed_records()
    if dimension == 'hdr':
        records[0]['hdr']['formats'] = ['hdr10']
    elif dimension == 'bitrate':
        records[0]['video']['bitrate_kbps'] = 20000.
    else:
        records[0]['audio'] = [dict(codec='flac', lossless=True)]
    assert picture_prior(records[0]) > picture_prior(records[1])
    assert recommend(records, results='overall')['overall']['winner_ids'] == [records[0]['id']]


def test_primary_is_not_replaced_by_alternative_and_single_evaluation_has_none(monkeypatch):
    from videosuite import quick
    from videosuite.comparison_plan import load_run_targets
    records = fixed_records()
    targets, _ = load_run_targets(device='sony_bravia_8_ii', player='all', primary_player='just_player', fs=None, audio_output=None)
    def evaluate(r, p, pl, **kw):
        preferred = records[0]['id'] if pl['id'] == 'just_player' else records[1]['id']
        return dict(verdict='PLAYS_WELL', score=99. if r['id'] == preferred else 50., score_range=[99., 99.] if r['id'] == preferred else [50., 50.],
                    effective_hdr='SDR', effective_audio=None, evidence='reviewed', issues=[])
    monkeypatch.setattr(quick, 'evaluate', evaluate)
    doc = quick.recommend(records, results='both', device='sony_bravia_8_ii', player='all', primary_player='just_player', targets=targets)
    assert doc['selected']['player'] == 'just_player'
    assert doc['devices']['sony_bravia_8_ii/just_player']['winner_ids'] == [records[0]['id']]
    assert doc['alternatives'][0]['order']['winner_ids'] == [records[1]['id']]
    assert doc['alternatives'][0]['order']['groups'][0]['basis'][records[1]['id']]['playback']['evidence'] == 'reviewed'
    single = quick.recommend(records, results='device', device='sony_bravia_8_ii', player='just_player', primary_player='just_player',
                             targets=[t for t in targets if t[1]['id'] == 'just_player'])
    assert single['alternatives'] == [] and len(single['devices']) == 1


def test_quick_overall_ignores_broken_profiles_settings_and_missing_candidates_prevent_winner(tmp_path, monkeypatch, capsys):
    from videosuite.quick import recommend
    records = fixed_records()
    order = recommend(records, results='overall', failures=[{'path': 'missing', 'reason': 'not found'}])['overall']
    assert not order['winner_ids'] and not order['coverage_complete']
    emit_quick_documents(tmp_path, partial=True)
    def forbidden(*a, **kw):
        pytest.fail('Overall consulted device state')
    monkeypatch.setattr(cli, 'load_profiles', forbidden)
    monkeypatch.setattr(cli.suite_settings, 'load_settings', forbidden)
    assert cli.main(['quick', '--records', str(tmp_path / 'records.json'), '--results', 'overall', '--json']) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc['devices'] == {} and doc['settings'] is None


# ---- QA round 2026-12-14 (E2) ----

def _row(bitrate, *, width=1920, lossless=False, partial=False, fmt='matroska', transfer='bt709', n=0):
    from vs_helpers import make_record
    rec = make_record(name=f'V{n}.mkv', codec='h264', container=fmt, width=width, height=1080, formats=[],
                      audio=[('eac3', 6, '', lossless, 'none')])
    rec['id'] = f'id{n}'
    rec['source']['path'] = f'C:\\qa\\V{n}.mkv'
    rec['video'].update({'bitrate_kbps': bitrate, 'bitrate_source': 'stream', 'color_transfer': transfer})
    if partial:
        mark_partial(rec, probed_bytes=512, real_size=10_000_000, real_name=f'V{n}.mkv', coverage='head')
        rec['video']['bitrate_kbps'] = bitrate
    return rec


def test_bitrates_within_two_percent_are_equal_and_decide_nothing():
    from videosuite.quick import recommend
    a, b = _row(24211, n=1), _row(24200, n=2)
    groups = recommend([a, b], results='overall')['overall']['groups']
    assert len(groups) == 1 and groups[0]['status'] == 'tie' and sorted(groups[0]['ids']) == ['id1', 'id2']
    c, d = _row(30000, n=3), _row(24200, n=4)
    groups = recommend([c, d], results='overall')['overall']['groups']
    assert [g['ids'] for g in groups] == [['id3'], ['id4']]


def test_bitrate_within_tolerance_falls_through_to_the_next_fact():
    from videosuite.quick import recommend
    # The lossless file has the LOWER rate: an exact compare would rank the other file first, the tolerance falls through.
    a, b = _row(24200, lossless=True, n=1), _row(24211, lossless=False, n=2)
    groups = recommend([a, b], results='overall')['overall']['groups']
    assert [g['ids'] for g in groups] == [['id1'], ['id2']]


def test_partial_mkv_and_mp4_track_lists_make_lossless_known():
    from videosuite.quick import recommend
    for fmt in ('matroska', 'mp4'):
        rows = [_row(24000, partial=True, fmt=fmt, n=1), _row(24000, partial=True, fmt=fmt, n=2)]
        order = recommend(rows, results='overall')['overall']
        assert all(g['basis'][i]['known']['lossless_audio'] for g in order['groups'] for i in g['ids'])
        assert order['groups'][0]['status'] == 'tie'
    for fmt in ('mpegts',):
        row = _row(24000, partial=True, fmt=fmt, n=3)
        g = recommend([row], results='overall')['overall']['groups'][0]
        assert g['basis']['id3']['known']['lossless_audio'] is False
    no_audio = _row(24000, partial=True, n=4)
    no_audio['audio'] = []
    g = recommend([no_audio], results='overall')['overall']['groups'][0]
    assert g['basis']['id4']['known']['lossless_audio'] is False


def test_partial_file_is_sdr_only_when_its_transfer_was_read_as_sdr():
    from videosuite.quick import recommend
    def hdr_known(transfer):
        r = _row(24000, partial=True, transfer=transfer, n=1)
        if transfer is None:
            r['video'].pop('color_transfer')
        return recommend([r], results='overall')['overall']['groups'][0]['basis']['id1']['known']['hdr']
    assert hdr_known('bt709') is True
    assert hdr_known(None) is False
    assert hdr_known('unknown') is False
    assert hdr_known('unspecified') is False


def test_an_estimated_rate_within_ten_percent_is_equal_to_an_exact_one():
    from videosuite.quick import recommend
    exact, guess = _row(40000, n=1), _row(41600, n=2)           # an M2TS total minus audio runs about 4% high
    guess['video']['bitrate_source'] = 'container_minus_audio'
    groups = recommend([exact, guess], results='overall')['overall']['groups']
    assert len(groups) == 1 and groups[0]['status'] == 'tie' and sorted(groups[0]['ids']) == ['id1', 'id2']
    far = _row(46000, n=3)
    far['video']['bitrate_source'] = 'container_minus_audio'
    groups = recommend([exact, far], results='overall')['overall']['groups']
    assert [g['ids'] for g in groups] == [['id3'], ['id1']]


def test_an_estimate_never_outranks_the_exact_value_of_the_same_video():
    from videosuite.quick import recommend
    for order in (False, True):
        mkv, m2ts = _row(40000, n=1), _row(41600, n=2)
        m2ts['video']['bitrate_source'] = 'container_minus_audio'
        rows = [m2ts, mkv] if order else [mkv, m2ts]
        doc = recommend(rows, results='overall')['overall']
        assert [g['rank'] for g in doc['groups']] == [1] and doc['groups'][0]['status'] == 'tie'
        assert sorted(doc['winner_ids']) == ['id1', 'id2']


def test_two_exact_rates_still_use_the_two_percent_tolerance():
    from videosuite.quick import recommend
    a, b = _row(40000, n=1), _row(41000, n=2)                    # 2.4% apart, both stream values
    groups = recommend([a, b], results='overall')['overall']['groups']
    assert [g['ids'] for g in groups] == [['id2'], ['id1']]
