"""Plan 4A C10: the read-only playback report of a kit (R13)."""
from __future__ import annotations

import copy
import hashlib
import json
import os

import pytest

from videosuite import cli
from videosuite import settings as st
from videosuite.calibration import apply as ap
from videosuite.calibration import report as rp
from videosuite.calibration.catalogue import load_catalogue
from videosuite.calibration.store import load_store, record_answer, set_session
from videosuite.device_profile import load_profiles
from vs_helpers import make_record

CAT = load_catalogue()
TESTS = {t['id']: t for t in CAT['tests']}
DEV = 'sony_bravia_8_ii'
KIT_A = 'aaaaaaaaaaaa-' + '1' * 64
KIT_B = 'bbbbbbbbbbbb-' + '2' * 64
HAND = {'device': DEV, 'player': 'kodi', 'rule': 'audio.dts', 'value': ['decode', 'inferred', 'my own note', 'inference'],
        'reason': 'hand written'}


def desc(tid, player='builtin_usb'):
    t = TESTS[tid]
    return {'test': tid, 'player': player, 'title': t['title'], 'class': t['class'], 'rule': t.get('rule'),
            'instruction': t['instruction'], 'question': t['question'], 'outcomes': copy.deepcopy(t['outcomes']),
            'conditions': list(t['conditions']), 'manual': False, 'file': f'{tid}.mkv',
            'source': {'kind': t['source']['kind'], 'file': None,
                       'verification': {'sha256': 'ab' * 32, 'bytes': 10, 'status': 'verified'}},
            'prediction': {'outcome': None, 'text': 'unknown', 'evidence': 'unknown'}}


@pytest.fixture
def env(tmp_path, monkeypatch):
    settings = tmp_path / 'suite' / 'settings.json'
    calibration = tmp_path / 'suite' / 'calibration.json'
    monkeypatch.setenv('VIDEOSUITE_SETTINGS', str(settings))
    monkeypatch.setenv('VIDEOSUITE_CALIBRATION', str(calibration))
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({'schema': 'videosuite-settings/1',
                                    'devices': {DEV: {'audio_output': 'tv_speakers', 'usb_filesystem': 'exfat'}},
                                    'rule_overrides': [HAND]}, indent=2), encoding='utf-8')
    media = tmp_path / 'media'
    media.mkdir()
    return {'settings': settings, 'store': calibration, 'tmp': tmp_path, 'media': media}


def make_kit(env, descriptors, kit_id=KIT_A):
    folder = env['tmp'] / ('kit-' + kit_id[:4])
    folder.mkdir(exist_ok=True)
    (folder / 'kit.json').write_text(json.dumps({'id': kit_id, 'kit_id': kit_id, 'catalogue_version': 1,
                                                 'built_at': '2026-10-17T09:00:00+00:00', 'out': str(folder),
                                                 'descriptors': descriptors}), encoding='utf-8')
    set_session(env['store'], folder / 'kit.json', tv_software='TV-1.0', audio_output='tv_speakers',
                usb_filesystem='exfat', now='2026-10-17T10:00:00+00:00')


def preview_revision(env, kit):
    raw = env['settings'].read_bytes()
    conditions = st.effective_conditions(st.parse_settings_bytes(raw, env['settings']), load_profiles())
    return ap.preview_apply(load_store(env['store'])['data'], CAT, load_profiles(), raw, conditions, kit)['revision']


def apply_atmos(env, kit=KIT_A, outcome='objects_rendered'):
    make_kit(env, [desc('T01')], kit)
    record_answer(env['store'], kit=kit, test='T01', player='builtin_usb', outcome=outcome, now='2026-10-17T10:30:00+00:00')
    return ap.apply_changes(env['settings'], env['store'], CAT, load_profiles(), kit, revision=preview_revision(env, kit),
                            confirm_veto=[], now='2026-10-17T11:00:00+00:00')


def media_file(env, name):
    path = env['media'] / name
    path.write_bytes(b'x')
    return str(path)


RECORDS = {'atmos.mkv': make_record('atmos.mkv', audio=[('eac3', 6, 'dolby atmos', False, 'atmos')]),
           'plain.mkv': make_record('plain.mkv', audio=[('aac', 2, '', False, 'none')])}


def build(path):
    rec = copy.deepcopy(RECORDS[os.path.basename(path)])
    rec['source']['path'] = path
    return rec


def run(capsys, *argv):
    code = cli.main(list(argv), build_fn=build)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def report_cli(env, capsys, kit=KIT_A, files=('atmos.mkv', 'plain.mkv'), extra=()):
    paths = [media_file(env, f) for f in files]
    return run(capsys, 'calibrate', 'report', '--kit', kit, *paths, '--device', DEV, '--json', *extra)


def snapshot(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob('*')) if p.is_file()}


def entry_of(doc, path, player='builtin_usb'):
    return next(f for f in doc['files'] if f['path'].endswith(path) and f['player'] == f'{DEV}/{player}')


def test_atmos_kit_raises_only_the_atmos_file(env, capsys):
    result = apply_atmos(env)
    assert result['applied'] is True
    code, out, err = report_cli(env, capsys)
    assert code == 0, err
    doc = json.loads(out)
    assert doc['schema'] == 'videosuite-calibrate-report/1' and doc['tool_version']
    assert doc['note'] == 'playback only, not a quality ranking' and doc['kit_active'] is True
    atmos, plain = entry_of(doc, 'atmos.mkv'), entry_of(doc, 'plain.mkv')
    assert atmos['changed'] is True and atmos['after']['score'] > atmos['before']['score']
    assert atmos['before']['effective_audio'] != atmos['after']['effective_audio']
    assert 'objects' in atmos['after']['effective_audio']
    assert plain['changed'] is False and plain['before'] == plain['after']
    assert set(atmos['before']) == {'verdict', 'score', 'evidence', 'effective_audio', 'effective_hdr'}


def test_before_is_the_state_without_the_kit(env, capsys):
    apply_atmos(env)
    atmos = entry_of(json.loads(report_cli(env, capsys)[1]), 'atmos.mkv')
    document = json.loads(env['settings'].read_text(encoding='utf-8'))
    document['rule_overrides'] = [o for o in document['rule_overrides'] if 'kit' not in o]
    env['settings'].write_text(json.dumps(document), encoding='utf-8')            # the kit entry removed by hand
    doc = json.loads(report_cli(env, capsys)[1])
    now = entry_of(doc, 'atmos.mkv')
    assert doc['kit_active'] is False and now['after'] == atmos['before'] and now['changed'] is False


def test_best_player_changes_are_listed_when_the_pick_moves():
    profiles = load_profiles()
    record = make_record('film.mkv')
    base = {'path': '', 'loaded': True, 'errors': [], 'data': {'devices': {}, 'rule_overrides': []}}
    worse = copy.deepcopy(base)
    worse['data']['rule_overrides'] = [{'index': 0, 'device': DEV, 'player': 'builtin_usb', 'rule': 'video_codecs.hevc',
                                        'value': ['unsupported', 'owner', 'tested', 'owner_test'], 'reason': 'x',
                                        'owner_statement': True, 'when': None}]
    body = rp.rescore_diff([record], profiles, base, worse, fs=None, lang='eng')
    moved = [c for c in body['best_player_changes'] if c['device'] == DEV]
    assert moved and set(moved[0]) == {'path', 'device', 'before', 'after'}
    assert moved[0]['before']['player'] != moved[0]['after']['player']


def test_evaluations_use_private_copies_and_inputs_stay_untouched(monkeypatch):
    profiles = load_profiles()
    record = make_record('atmos.mkv', audio=[('eac3', 6, 'dolby atmos', False, 'atmos')])
    frozen_record, frozen_profiles = copy.deepcopy(record), copy.deepcopy(profiles)
    base = st.parse_settings_bytes(None, 'x')
    seen = []
    original = rp.evaluate

    def spy(rec, *args, **kwargs):
        seen.append(id(rec))
        return original(rec, *args, **kwargs)
    monkeypatch.setattr(rp, 'evaluate', spy)
    rp.rescore_diff([record], profiles, base, base, fs='exfat', lang='eng')
    assert record == frozen_record and profiles == frozen_profiles
    assert seen and id(record) not in seen
    # a record that evaluation would mutate must not leak between before and after
    def mutating(rec, *args, **kwargs):
        rec.setdefault('playback_mark', []).append(1)
        return original(rec, *args, **kwargs)
    monkeypatch.setattr(rp, 'evaluate', mutating)
    rp.rescore_diff([record], profiles, base, base, fs=None, lang='eng')
    assert record == frozen_record


def test_b3_f6_an_evaluator_that_mutates_nested_record_state_cannot_leak(monkeypatch):
    profiles = load_profiles()
    records = [make_record('atmos.mkv', audio=[('eac3', 6, 'dolby atmos', False, 'atmos')]),
               make_record('dv.mkv', dv=dict(profile=8, sub_profile='8.1', el_type='none', base_layer='hdr10', el_present=False),
                           audio=[('truehd', 8, '', True, 'atmos')])]
    frozen = copy.deepcopy(records)
    base = st.parse_settings_bytes(None, 'x')
    owner = {'path': '', 'loaded': True, 'errors': [], 'data': {'devices': {}, 'rule_overrides': [
        {'index': 0, 'device': DEV, 'player': 'builtin_usb', 'rule': 'audio.eac3', 'value': ['decode_objects', 'owner', 't', 'owner_test'],
         'reason': 'x', 'owner_statement': True, 'when': None}]}}
    expected = rp.rescore_diff(records, profiles, base, owner, fs='exfat', lang='eng')
    original = rp.evaluate
    calls = []

    def mutating(rec, *args, **kwargs):
        result = original(rec, *args, **kwargs)
        calls.append(1)
        rec['source']['path'] = 'mutated'                                  # nested state, changed after every evaluation
        rec['audio'][0]['codec'] = 'mp3'
        rec['audio'][0]['object_audio'] = 'none'
        rec['hdr']['formats'].append('hlg')
        rec['hdr']['dolby_vision']['status'] = 'no_dv'
        rec['container']['format'] = 'avi'
        return result
    monkeypatch.setattr(rp, 'evaluate', mutating)
    body = rp.rescore_diff(records, profiles, base, owner, fs='exfat', lang='eng')
    assert len(calls) > 4
    assert records == frozen                                               # the inputs are untouched
    assert body == expected                                                # no evaluation saw another's changes


def test_b3_f6_b_before_equals_a_after_through_the_replaced_entry(env, capsys):
    apply_atmos(env, KIT_A, 'objects_rendered')
    a_doc = json.loads(report_cli(env, capsys, kit=KIT_A)[1])
    apply_atmos(env, KIT_B, 'bed_only')                                    # B replaces A's entry for the same scope
    tx_b = load_store(env['store'])['data']['applied'][-1]
    assert [e['kit'] for e in tx_b['entries_replaced']] == [KIT_A]
    b_doc = json.loads(report_cli(env, capsys, kit=KIT_B)[1])
    assert b_doc['kit_active'] is True
    for name in ('atmos.mkv', 'plain.mkv'):
        assert entry_of(b_doc, name)['before'] == entry_of(a_doc, name)['after'], name
    atmos_a, atmos_b = entry_of(a_doc, 'atmos.mkv'), entry_of(b_doc, 'atmos.mkv')
    assert atmos_a['after'] != atmos_a['before']                           # A's after is not the bundled state, so the
    assert atmos_b['before'] != atmos_a['before']                          # reconstruction is what makes B's before right
    assert 'objects' in atmos_b['before']['effective_audio'] and 'objects' not in atmos_b['after']['effective_audio']


def test_b3_f4_a_record_with_several_replaced_entries_in_one_scope_is_never_partly_reconstructed(env, capsys):
    apply_atmos(env, KIT_A, 'objects_rendered')
    apply_atmos(env, KIT_B, 'bed_only')
    data = load_store(env['store'])['data']
    a_entry = data['applied'][-1]['entries_replaced'][0]
    data['applied'][-1]['entries_replaced'] = [a_entry, dict(a_entry, applied_at='2026-10-17T11:30:00+00:00')]
    store_bytes = (json.dumps(data, indent=1, ensure_ascii=False) + '\n').encode('utf-8')
    env['store'].write_bytes(store_bytes)
    doc = json.loads(report_cli(env, capsys, kit=KIT_B)[1])
    assert doc['kit_active'] is True
    assert all(f['changed'] is False for f in doc['files'])                # nothing attributed from a partial set
    assert env['store'].read_bytes() == store_bytes


def test_an_undone_kit_is_not_active_and_later_edits_are_not_attributed(env, capsys):
    apply_atmos(env)
    ap.undo_kit(env['settings'], env['store'], KIT_A)
    document = json.loads(env['settings'].read_text(encoding='utf-8'))
    document['rule_overrides'].append({'device': DEV, 'player': 'builtin_usb', 'rule': 'audio.eac3',
                                       'value': ['decode_objects', 'owner', 'by hand', 'owner_test'], 'reason': 'later',
                                       'owner_statement': True})
    env['settings'].write_text(json.dumps(document), encoding='utf-8')
    doc = json.loads(report_cli(env, capsys)[1])
    assert doc['kit_active'] is False
    assert all(f['changed'] is False for f in doc['files'])


def test_a_superseded_kit_is_not_active(env, capsys):
    apply_atmos(env, KIT_A, 'objects_rendered')
    apply_atmos(env, KIT_B, 'bed_only')                                 # B replaces A's entry for the same scope
    doc = json.loads(report_cli(env, capsys, kit=KIT_A)[1])
    assert doc['kit_active'] is False and all(f['changed'] is False for f in doc['files'])
    assert json.loads(report_cli(env, capsys, kit=KIT_B)[1])['kit_active'] is True


def test_report_is_read_only_and_never_touches_the_cache(env, capsys, tmp_path):
    apply_atmos(env)
    cache = tmp_path / 'cache'
    cache.mkdir()
    for p in (env['media'] / 'atmos.mkv', env['media'] / 'plain.mkv'):
        p.write_bytes(b'x')
    before = snapshot(tmp_path)
    code, out, err = report_cli(env, capsys, extra=('--cache-dir', str(cache)))
    assert code == 0, err
    assert snapshot(tmp_path) == before and list(cache.iterdir()) == []


def test_a_pending_transaction_reports_recovery_without_writing(env, capsys, monkeypatch, tmp_path):
    make_kit(env, [desc('T01')])
    record_answer(env['store'], kit=KIT_A, test='T01', player='builtin_usb', outcome='objects_rendered',
                  now='2026-10-17T10:30:00+00:00')
    rev = preview_revision(env, KIT_A)

    def crash(*a, **k):
        raise OSError('crash')
    with monkeypatch.context() as patch:
        patch.setattr(ap, '_commit', crash)
        with pytest.raises(OSError):
            ap.apply_changes(env['settings'], env['store'], CAT, load_profiles(), KIT_A, revision=rev, confirm_veto=[])
    for name in RECORDS:
        media_file(env, name)
    before = snapshot(tmp_path)
    code, out, err = report_cli(env, capsys)
    assert code == 0, err
    doc = json.loads(out)
    assert doc['recovery_required'] is True and doc['kit_active'] is False and doc['files'] == []
    assert snapshot(tmp_path) == before


def test_a_damaged_store_is_a_clear_refusal(env, capsys):
    env['store'].write_bytes(b'{broken')
    code, out, err = report_cli(env, capsys)
    assert code == 1 and 'damaged' in err and out == ''
    assert env['store'].read_bytes() == b'{broken'


def test_an_unknown_kit_is_refused(env, capsys):
    code, out, err = report_cli(env, capsys, kit='nope')
    assert code == 1 and 'unknown calibration kit' in err


def test_unaffected_files_are_identical_and_text_output_works(env, capsys):
    apply_atmos(env)
    doc = json.loads(report_cli(env, capsys, files=('plain.mkv',))[1])
    assert doc['files'] and [f['changed'] for f in doc['files']] == [False] * len(doc['files'])
    code, out, err = run(capsys, 'calibrate', 'report', '--kit', KIT_A, media_file(env, 'atmos.mkv'), '--device', DEV)
    assert code == 0 and 'playback only' in out and 'changed' in out
