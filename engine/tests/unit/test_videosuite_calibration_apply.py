"""Calibration apply / undo (Plan 4A C9; rulings R4-R9 and the B2 hdr confirmation ruling).

Every file lives in ``tmp_path``; the settings and the store are reached through VIDEOSUITE_SETTINGS / VIDEOSUITE_CALIBRATION.
"""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from videosuite import cli
from videosuite import settings as st
from videosuite.calibration import apply as ap
from videosuite.calibration import store
from videosuite.calibration.catalogue import load_catalogue
from videosuite.calibration.store import (RecoveryRefused, StoreDamaged, load_store, record_answer, set_session,
                                          write_json_atomic)
from videosuite.device_profile import get_player, load_profiles
from vs_helpers import make_record

CAT = load_catalogue()
TESTS = {t['id']: t for t in CAT['tests']}
DEV = 'sony_bravia_8_ii'
KIT_A = 'aaaaaaaaaaaa-' + '1' * 64
KIT_B = 'bbbbbbbbbbbb-' + '2' * 64
SAME = object()

HAND = {'device': DEV, 'player': 'kodi', 'rule': 'audio.dts', 'value': ['decode', 'inferred', 'my own note', 'inference'],
        'reason': 'hand written'}
INVALID = {'device': DEV, 'rule': 'audio.ac3', 'reason': 'broken on purpose'}              # no player, no value


def desc(tid, player='builtin_usb', *, as_test=None, rule=SAME, kind=None, verified=True, cls=None, conditions=None):
    t = TESTS[tid]
    manual = bool(t.get('manual'))
    kind = kind or t['source']['kind']
    return {'test': as_test or tid, 'player': player, 'title': t['title'], 'class': cls or t['class'],
            'rule': t.get('rule') if rule is SAME else rule, 'instruction': t['instruction'], 'question': t['question'],
            'outcomes': copy.deepcopy(t['outcomes']), 'conditions': list(t['conditions'] if conditions is None else conditions),
            'manual': manual, 'file': None if manual else f'{tid}.mkv',
            'source': {'kind': kind, 'file': None,
                       'verification': {'sha256': 'ab' * 32, 'bytes': 10, 'status': 'verified'} if verified and not manual else None},
            'prediction': {'outcome': None, 'text': 'unknown', 'evidence': 'unknown'}}


@pytest.fixture
def env(tmp_path, monkeypatch):
    settings = tmp_path / 'suite' / 'settings.json'
    calibration = tmp_path / 'suite' / 'calibration.json'
    monkeypatch.setenv('VIDEOSUITE_SETTINGS', str(settings))
    monkeypatch.setenv('VIDEOSUITE_CALIBRATION', str(calibration))
    settings.parent.mkdir(parents=True)
    return {'settings': settings, 'store': calibration, 'tmp': tmp_path}


def make_kit(env, descriptors, kit_id=KIT_A, tv='TV-1.0', audio='tv_speakers', fs='exfat'):
    folder = env['tmp'] / ('kit-' + kit_id[:4])
    folder.mkdir(exist_ok=True)
    (folder / 'kit.json').write_text(json.dumps({'id': kit_id, 'kit_id': kit_id, 'catalogue_version': 1,
                                                 'built_at': '2026-10-17T09:00:00+00:00', 'out': str(folder),
                                                 'descriptors': descriptors}), encoding='utf-8')
    set_session(env['store'], folder / 'kit.json', tv_software=tv, audio_output=audio, usb_filesystem=fs,
                now='2026-10-17T10:00:00+00:00')
    return folder / 'kit.json'


def answer(env, test, outcome, player='builtin_usb', kit=KIT_A):
    return record_answer(env['store'], kit=kit, test=test, player=player, outcome=outcome, now='2026-10-17T10:30:00+00:00')


def settings_doc(audio='tv_speakers', fs='exfat', overrides=(HAND, INVALID), extra=True):
    doc = {'schema': 'videosuite-settings/1'}
    if extra:
        doc['my_notes'] = 'keep me'                                               # an unknown top-level key
    device = {}
    if audio:
        device['audio_output'] = audio
    if fs:
        device['usb_filesystem'] = fs
    doc['devices'] = {DEV: device}
    doc['rule_overrides'] = [copy.deepcopy(o) for o in overrides]
    return doc


def write_settings(env, doc=None, raw=None):
    data = raw if raw is not None else json.dumps(settings_doc() if doc is None else doc, indent=4).encode('utf-8')
    env['settings'].write_bytes(data)
    return data


def read_doc(env):
    return json.loads(env['settings'].read_text(encoding='utf-8'))


def raw_settings(env):
    try:
        return env['settings'].read_bytes()
    except FileNotFoundError:
        return None


def preview(env, kit=KIT_A, profiles=None):
    raw = raw_settings(env)
    loaded = st.parse_settings_bytes(raw, env['settings'])
    conditions = st.effective_conditions(loaded, load_profiles())
    return ap.preview_apply(load_store(env['store']), CAT, profiles or load_profiles(), raw, conditions, kit)


def apply(env, kit=KIT_A, confirm=(), revision=None, profiles=None):
    rev = revision if revision is not None else preview(env, kit, profiles)['revision']
    return ap.apply_changes(env['settings'], env['store'], CAT, profiles or load_profiles(), kit, revision=rev,
                            confirm_veto=confirm, now='2026-10-17T11:00:00+00:00')


def undo(env, kit=KIT_A):
    return ap.undo_kit(env['settings'], env['store'], kit, now='2026-10-17T12:00:00+00:00')


def change(result, test, player='builtin_usb'):
    found = [c for c in result['changes'] if c['test'] == test and c['player'] == player]
    assert len(found) == 1, (test, player, result['changes'])
    return found[0]


def kit_entries(env, kit=None):
    return [o for o in read_doc(env).get('rule_overrides', []) if isinstance(o, dict) and 'kit' in o
            and (kit is None or o['kit'] == kit)]


def merged_rule(env, rule, player='builtin_usb', cli_fs=None):
    merged, report = st.apply_settings(load_profiles(), st.load_settings(env['settings']), cli_fs=cli_fs)
    section, key = rule.split('.', 1)
    return get_player(merged[DEV], player)[section].get(key), report


def states(env):
    return [(t['kind'], t['state']) for t in load_store(env['store'])['data']['applied']]


def sha(data):
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- the action classes

def test_preview_shapes_and_every_action_class(env):
    write_settings(env)
    before = env['settings'].read_bytes()
    make_kit(env, [desc('T12'), desc('T07'), desc('T08'), desc('T03', 'kodi'), desc('T14'), desc('T01')])
    answer(env, 'T12', 'supported')           # builtin subrip supported/reviewed -> confirm
    answer(env, 'T07', 'ok')                  # builtin av1 risky -> change
    answer(env, 'T08', 'silent')              # builtin opus unknown -> veto
    answer(env, 'T03', 'sound', 'kodi')       # kodi truehd unknown/forum -> change to decode
    answer(env, 'T14', 'all_tracks')          # informational -> skip
    answer(env, 'T01', 'unsure')              # unsure -> skip
    result = preview(env)
    assert set(result) == {'revision', 'applied', 'recovery_required', 'changes', 'conflicts', 'skipped'}
    assert result['applied'] is False and result['recovery_required'] is False and result['conflicts'] == []
    assert isinstance(result['revision'], str) and len(result['revision']) >= 32
    for c in result['changes']:
        assert set(c) == {'id', 'test', 'player', 'rule', 'action', 'reason', 'previous', 'value', 'veto'}
        assert c['id'] == f"{c['test']}:{c['player']}:{c['rule']}"
    confirm = change(result, 'T12')
    assert confirm['action'] == 'confirm' and confirm['veto'] is False
    assert confirm['previous'][:2] == ['supported', 'reviewed'] and confirm['value'][:2] == ['supported', 'owner']
    assert change(result, 'T07')['action'] == 'change' and change(result, 'T07')['value'][:2] == ['ok', 'owner']
    veto = change(result, 'T08')
    assert veto['action'] == 'veto' and veto['veto'] is True and veto['value'][0] == 'silent'
    assert change(result, 'T03', 'kodi')['action'] == 'change'
    assert change(result, 'T14')['action'] == 'skip' and 'informational' in change(result, 'T14')['reason']
    assert change(result, 'T01')['action'] == 'skip' and 'unsure' in change(result, 'T01')['reason']
    assert {(s['test'], s['player']) for s in result['skipped']} == {('T14', 'builtin_usb'), ('T01', 'builtin_usb')}
    assert env['settings'].read_bytes() == before and states(env) == []          # preview never writes


def test_apply_writes_confirm_change_and_skips_an_unconfirmed_veto(env):
    write_settings(env)
    make_kit(env, [desc('T12'), desc('T07'), desc('T08')])
    answer(env, 'T12', 'supported')
    answer(env, 'T07', 'ok')
    answer(env, 'T08', 'silent')
    result = apply(env)
    assert result['applied'] is True
    assert change(result, 'T08')['action'] == 'skip' and change(result, 'T08')['veto'] is True
    assert '--confirm-veto' in change(result, 'T08')['reason']
    written = kit_entries(env, KIT_A)
    assert [e['rule'] for e in written] == ['subtitles.subrip', 'video_codecs.av1']
    for e in written:
        assert set(e) == {'device', 'player', 'rule', 'value', 'reason', 'owner_statement', 'kit', 'applied_at', 'when'}
        assert e['owner_statement'] is True and e['kit'] == KIT_A and e['applied_at'] == '2026-10-17T11:00:00+00:00'
        assert e['value'][-3] == 'owner' and e['value'][-1] == 'owner_test'
        assert KIT_A in e['reason'] and 'TV-1.0' in e['reason'] and '2026-10-17' in e['reason']
        assert e['when'] == {}
    rule, report = merged_rule(env, 'subtitles.subrip')
    assert (rule['mode'], rule['conf'], rule['src']) == ('supported', 'owner', 'owner_test')        # confirm: value unchanged
    assert merged_rule(env, 'video_codecs.av1')[0]['status'] == 'ok'
    assert merged_rule(env, 'audio.opus')[0]['mode'] != 'silent'                                  # the veto was not written
    assert states(env) == [('apply', 'committed')]
    tx = load_store(env['store'])['data']['applied'][0]
    assert tx['kit'] == KIT_A and tx['settings_post'] == sha(env['settings'].read_bytes())
    assert tx['entries_written'] == written and tx['entries_replaced'] == []
    assert result['revision'] == preview(env)['revision']                         # the post-apply state, ready to preview
    assert undo(env)['revision'] == preview(env)['revision']


def test_a_veto_needs_its_change_id_and_the_matching_revision(env):
    write_settings(env)
    make_kit(env, [desc('T08')])
    answer(env, 'T08', 'silent')
    p = preview(env)
    veto_id = change(p, 'T08')['id']
    assert veto_id == 'T08:builtin_usb:audio.opus'
    with pytest.raises(ValueError, match='T99'):
        apply(env, confirm=['T99:builtin_usb:audio.opus'], revision=p['revision'])
    with pytest.raises(ap.StaleRevision):
        apply(env, confirm=[veto_id], revision='0' * 64)
    assert states(env) == [] and kit_entries(env) == []
    result = apply(env, confirm=[veto_id], revision=p['revision'])
    assert change(result, 'T08')['action'] == 'veto' and result['applied'] is True
    assert merged_rule(env, 'audio.opus')[0]['mode'] == 'silent'
    assert merged_rule(env, 'audio.opus')[0]['conf'] == 'owner'


def test_a_stale_revision_is_refused_and_nothing_is_written(env):
    write_settings(env)
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    old = preview(env)['revision']
    answer(env, 'T07', 'unsupported')                                      # the store changed after the preview
    before = env['settings'].read_bytes()
    with pytest.raises(ap.StaleRevision):
        apply(env, revision=old)
    assert env['settings'].read_bytes() == before and states(env) == []
    p = preview(env)
    write_settings(env, settings_doc(overrides=(HAND,)))                    # the settings bytes changed after the preview
    with pytest.raises(ap.StaleRevision):
        apply(env, revision=p['revision'])


def test_skip_reasons_for_older_tv_software_unknown_conditions_and_null_values(env):
    write_settings(env, settings_doc(audio=None))                         # the settings do not say the audio output now
    make_kit(env, [desc('T08'), desc('T09'), desc('T07'), desc('T03')])
    answer(env, 'T07', 'ok')                                               # recorded under TV-1.0
    answer(env, 'T08', 'sound')
    answer(env, 'T03', 'error')                                            # value null: stored only
    set_session(env['store'], env['tmp'] / 'kit-aaaa' / 'kit.json', tv_software='TV-2.0', audio_output=None,
                usb_filesystem='exfat', now='2026-10-17T10:40:00+00:00')
    answer(env, 'T09', 'sound')                                            # session without a confirmed audio output
    result = preview(env)
    assert change(result, 'T07')['action'] == 'skip' and 'older TV software' in change(result, 'T07')['reason']
    assert 'older TV software' in change(result, 'T08')['reason']
    assert change(result, 'T09')['action'] == 'skip' and 'not confirmed' in change(result, 'T09')['reason']
    assert change(result, 'T03')['action'] == 'skip' and 'stored only' in change(result, 'T03')['reason']
    assert apply(env)['applied'] is False and kit_entries(env) == [] and states(env) == []


@pytest.mark.parametrize('now', ['avr', None])
def test_answers_measured_under_other_settings_are_skipped(env, now):
    write_settings(env, settings_doc(audio=now))
    make_kit(env, [desc('T08', 'kodi')], audio='tv_speakers')
    answer(env, 'T08', 'sound', 'kodi')
    c = change(preview(env), 'T08', 'kodi')
    assert c['action'] == 'skip' and 'measured under other settings' in c['reason'] and (now or 'unknown') in c['reason']


def test_informational_and_null_rule_tests_are_never_applied(env):
    write_settings(env)
    make_kit(env, [desc('T06', rule=None, cls='informational'), desc('T14'), desc('T15'), desc('T16'),
                   desc('T06', 'kodi', rule='hdr_map.dv_p7_{el}')])
    answer(env, 'T06', 'hdr10_only')
    answer(env, 'T14', 'all_tracks')
    answer(env, 'T15', 'hdr10plus')
    answer(env, 'T16', 'plays')
    answer(env, 'T06', 'hdr10_only', 'kodi')                               # an unresolved placeholder rule
    result = preview(env)
    assert all(c['action'] == 'skip' for c in result['changes'])
    assert apply(env)['applied'] is False and kit_entries(env) == []


def test_keep_without_a_current_rule_is_skipped_with_a_reason(env):
    write_settings(env)
    profiles = load_profiles()
    hdr = get_player(profiles[DEV], 'builtin_usb')['hdr_map']
    del hdr['dv_p8_1@matroska'], hdr['dv_p8_1']
    make_kit(env, [desc('T04')])
    answer(env, 'T04', 'dv_active')
    c = change(preview(env, profiles=profiles), 'T04')
    assert c['action'] == 'skip' and 'KEEP' in c['reason']


def test_an_older_kit_gives_mkv_full_marks_when_it_is_applied_again(env, monkeypatch):
    """The owner applied T04 when a confirmation still kept 75: Preview and Apply once more is enough, without a new kit."""
    from videosuite import device_profile
    write_settings(env)
    make_kit(env, [desc('T04')])
    answer(env, 'T04', 'dv_active')
    with monkeypatch.context() as before:
        before.setattr(device_profile, 'QOE_EXCELLENT', 75)
        apply(env)
    assert merged_rule(env, 'hdr_map.dv_p8_1@matroska')[0]['qoe'] == 75
    assert change(apply(env), 'T04')['action'] == 'change'
    rule = merged_rule(env, 'hdr_map.dv_p8_1@matroska')[0]
    assert (rule['out'], rule['qoe'], rule['conf']) == ('dolby_vision', 100, 'owner')
    assert len(kit_entries(env)) == 1


def test_t06_fel_confirmation_keeps_qoe_and_risk_through_apply(env):
    write_settings(env)
    make_kit(env, [desc('T06', rule='hdr_map.dv_p7_fel'), desc('T06', 'just_player', rule='hdr_map.dv_p7_fel')])
    answer(env, 'T06', 'hdr10_only')
    answer(env, 'T06', 'hdr10_only', 'just_player')
    result = apply(env)
    assert change(result, 'T06')['action'] == 'change' and change(result, 'T06', 'just_player')['action'] == 'confirm'
    rule = merged_rule(env, 'hdr_map.dv_p7_fel')[0]
    assert (rule['out'], rule['risk'], rule['qoe'], rule['conf']) == ('hdr10', 'none', 75, 'owner')     # built in: "does not open" before
    rule = merged_rule(env, 'hdr_map.dv_p7_fel', 'just_player')[0]
    assert (rule['out'], rule['risk'], rule['qoe'], rule['conf']) == ('hdr10', 'hang', 60, 'owner')


def test_an_hdr_banner_on_an_explicit_container_key_writes_that_key(env):
    write_settings(env)
    make_kit(env, [desc('T05')])
    answer(env, 'T05', 'dv_active')
    result = apply(env)
    assert change(result, 'T05')['action'] == 'confirm'
    (entry,) = kit_entries(env)
    assert entry['rule'] == 'hdr_map.dv_p8_1@mp4' and entry['value'][:3] == ['dolby_vision', 'none', 100]


# ---------------------------------------------------------------- preservation (R6)

def test_hand_written_entry_invalid_entry_and_unknown_key_are_preserved_through_apply_and_undo(env):
    original = write_settings(env)
    errors_before = st.load_settings(env['settings'])['errors']
    assert errors_before                                                    # the dirty file has loader errors
    make_kit(env, [desc('T07'), desc('T12')])
    answer(env, 'T07', 'ok')
    answer(env, 'T12', 'supported')
    apply(env)
    assert env['settings'].with_name('settings.json.bak').read_bytes() == original
    doc = read_doc(env)
    assert list(doc) == ['schema', 'my_notes', 'devices', 'rule_overrides'] and doc['my_notes'] == 'keep me'
    assert doc['rule_overrides'][:2] == [HAND, INVALID]
    assert st.load_settings(env['settings'])['errors'] == errors_before
    after_apply = env['settings'].read_bytes()
    undo(env)
    assert env['settings'].with_name('settings.json.bak').read_bytes() == after_apply
    assert read_doc(env) == json.loads(original)
    assert list(read_doc(env)) == ['schema', 'my_notes', 'devices', 'rule_overrides']
    assert st.load_settings(env['settings'])['errors'] == errors_before


def test_a_clean_file_stays_clean_and_the_written_file_loads(env):
    write_settings(env, settings_doc(overrides=(HAND,), extra=False))
    make_kit(env, [desc('T07'), desc('T08', 'kodi'), desc('T05')])
    answer(env, 'T07', 'ok')
    answer(env, 'T08', 'sound', 'kodi')
    answer(env, 'T05', 'hdr10_only')
    apply(env)
    loaded = st.load_settings(env['settings'])
    assert loaded['loaded'] is True and loaded['errors'] == []
    _, report = st.apply_settings(load_profiles(), loaded)
    assert report['errors'] == [] and len(report['applied']) == 4


def test_a_missing_settings_file_is_created(env):
    make_kit(env, [desc('T07')], audio=None)
    answer(env, 'T07', 'ok')
    assert not env['settings'].exists()
    result = apply(env)
    assert result['applied'] is True
    doc = read_doc(env)
    assert doc['schema'] == 'videosuite-settings/1' and [e['rule'] for e in doc['rule_overrides']] == ['video_codecs.av1']
    assert not env['settings'].with_name('settings.json.bak').exists()
    assert load_store(env['store'])['data']['applied'][0]['settings_pre'] is None
    undo(env)
    assert read_doc(env)['rule_overrides'] == []


@pytest.mark.parametrize('raw', [b'{not json', b'[]', b'{"schema": "videosuite-settings/9"}', b'\xff\xfe',
                                 b'{"schema": "videosuite-settings/1", "rule_overrides": {"a": 1}}'])
def test_an_unreadable_or_wrong_schema_settings_file_is_never_overwritten(env, raw):
    write_settings(env, raw=raw)
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    with pytest.raises(ap.SettingsRefused):
        preview(env)
    with pytest.raises(ap.SettingsRefused):
        apply(env, revision='x')
    with pytest.raises(ap.SettingsRefused):
        undo(env)
    assert env['settings'].read_bytes() == raw and states(env) == []
    assert not env['settings'].with_name('settings.json.bak').exists()


# ---------------------------------------------------------------- scopes, conflicts and manual entries (R9)

def test_a_conflict_lists_both_tests_and_applies_neither(env):
    write_settings(env)
    make_kit(env, [desc('T08'), desc('T08', as_test='T20')])
    answer(env, 'T08', 'sound')
    answer(env, 'T20', 'error')
    assert preview(env)['conflicts'] == []                                 # 'error' is stored only: it contradicts nothing
    answer(env, 'T20', 'silent')
    result = preview(env)
    assert result['conflicts'] == [{'rule': 'audio.opus', 'player': 'builtin_usb', 'tests': ['T08', 'T20']}]
    assert change(result, 'T08')['action'] == 'skip' and change(result, 'T20')['action'] == 'skip'
    assert 'conflict' in change(result, 'T08')['reason']
    before = env['settings'].read_bytes()
    assert apply(env, confirm=['T20:builtin_usb:audio.opus'])['applied'] is False
    assert env['settings'].read_bytes() == before
    answer(env, 'T20', 'skipped')                                          # resolved by re-recording one as skipped
    result = preview(env)
    assert result['conflicts'] == [] and change(result, 'T08')['action'] == 'change'


def test_a_verified_excerpt_outranks_an_invented_clip_in_one_scope(env):
    write_settings(env)
    make_kit(env, [desc('T08', kind='invented'), desc('T08', as_test='T21', kind='excerpt')])
    answer(env, 'T08', 'sound')
    answer(env, 'T21', 'silent')
    result = preview(env)
    assert result['conflicts'] == []
    assert change(result, 'T08')['action'] == 'skip' and 'T21' in change(result, 'T08')['reason']
    assert change(result, 'T21')['action'] == 'veto'


def test_a_manual_entry_in_the_same_scope_is_never_replaced(env):
    manual = {'device': DEV, 'player': 'builtin_usb', 'rule': 'audio.opus', 'value': ['decode', 'inferred', 'mine', 'inference'],
              'reason': 'my own'}
    other_scope = {'device': DEV, 'player': 'kodi', 'rule': 'audio.opus', 'value': ['silent', 'inferred', 'mine', 'inference'],
                   'reason': 'mine', 'when': {'audio_output': 'avr'}}
    everywhere = {'device': DEV, 'player': 'builtin_usb', 'rule': 'video_codecs.av1',
                  'value': ['ok', 'inferred', 'mine', 'inference'], 'reason': 'mine', 'when': {'usb_filesystem': 'ntfs'}}
    write_settings(env, settings_doc(overrides=(manual, other_scope, everywhere)))
    make_kit(env, [desc('T08'), desc('T08', 'kodi'), desc('T07')])
    answer(env, 'T08', 'sound')
    answer(env, 'T08', 'sound', 'kodi')
    answer(env, 'T07', 'ok')
    result = apply(env)
    assert change(result, 'T08')['action'] == 'skip' and 'manual entry present' in change(result, 'T08')['reason']
    assert change(result, 'T08', 'kodi')['action'] == 'confirm'               # a manual entry under avr does not collide
    assert change(result, 'T07')['action'] == 'skip'                          # an ntfs entry can be in force with it: collides
    assert read_doc(env)['rule_overrides'][:3] == [manual, other_scope, everywhere]
    assert [(e['player'], e['rule']) for e in kit_entries(env)] == [('kodi', 'audio.opus')]


def test_entries_of_two_audio_outputs_for_one_rule_coexist(env):
    write_settings(env, settings_doc(audio='tv_speakers'))
    make_kit(env, [desc('T08')], kit_id=KIT_A, audio='tv_speakers')
    answer(env, 'T08', 'sound', kit=KIT_A)
    apply(env, KIT_A)
    doc = read_doc(env)
    doc['devices'][DEV]['audio_output'] = 'avr'
    write_settings(env, doc)
    make_kit(env, [desc('T08')], kit_id=KIT_B, audio='avr')
    answer(env, 'T08', 'silent', kit=KIT_B)
    p = preview(env, KIT_B)
    apply(env, KIT_B, confirm=['T08:builtin_usb:audio.opus'], revision=p['revision'])
    entries = kit_entries(env)
    assert [(e['kit'], e['when'], e['value'][0]) for e in entries] == [(KIT_A, {'audio_output': 'tv_speakers'}, 'decode'),
                                                                       (KIT_B, {'audio_output': 'avr'}, 'silent')]
    assert merged_rule(env, 'audio.opus')[0]['mode'] == 'silent'
    doc = read_doc(env)
    doc['devices'][DEV]['audio_output'] = 'tv_speakers'
    write_settings(env, doc)
    assert merged_rule(env, 'audio.opus')[0]['mode'] == 'decode'


def test_when_is_enforced_at_scoring_time(env, capsys):
    write_settings(env, settings_doc(audio='tv_speakers', overrides=()))
    make_kit(env, [desc('T08')])
    answer(env, 'T08', 'silent')
    p = preview(env)
    apply(env, confirm=['T08:builtin_usb:audio.opus'], revision=p['revision'])
    path = str(env['tmp'] / 'Film.mkv')
    Path(path).write_bytes(b'x')
    table = {path: make_record(name=path, size_bytes=1_000_000_000, audio=[('opus', 2, '', False, 'none')])}
    argv = ['score', path, '--device', DEV, '--player', 'builtin_usb', '--json', '--no-cache']

    def playback():
        assert cli.main(argv, build_fn=lambda p: table[p]) == 0
        return json.loads(capsys.readouterr().out)['records'][0]['playback']

    assert playback()[f'{DEV}/builtin_usb']['verdict'] == 'WONT_PLAY'                 # the owner veto is in force
    doc = read_doc(env)
    doc['devices'][DEV]['audio_output'] = 'avr'
    write_settings(env, doc)
    with_entry = playback()
    write_settings(env, settings_doc(audio='avr', overrides=()))
    assert with_entry == playback()                                                    # equals the no-entry output


# ---------------------------------------------------------------- history: A -> B, undo (R7, R9)

def test_a_then_b_then_undo_b_restores_a(env):
    write_settings(env)
    make_kit(env, [desc('T07')], kit_id=KIT_A)
    answer(env, 'T07', 'ok', kit=KIT_A)
    apply(env, KIT_A)
    a_entry = kit_entries(env, KIT_A)[0]
    make_kit(env, [desc('T07')], kit_id=KIT_B)
    answer(env, 'T07', 'risky', kit=KIT_B)
    apply(env, KIT_B)
    assert [e['kit'] for e in kit_entries(env)] == [KIT_B]                             # same scope: replaced in place
    tx_b = load_store(env['store'])['data']['applied'][-1]
    assert tx_b['entries_replaced'] == [a_entry]
    result = undo(env, KIT_B)
    assert change(result, 'T07')['action'] == 'undo' and change(result, 'T07')['value'] == a_entry['value']
    assert kit_entries(env) == [a_entry]
    assert read_doc(env)['rule_overrides'][:2] == [HAND, INVALID]


def test_undo_a_after_b_leaves_b_and_reports_left(env):
    write_settings(env)
    make_kit(env, [desc('T07'), desc('T12')], kit_id=KIT_A)
    answer(env, 'T07', 'ok', kit=KIT_A)
    answer(env, 'T12', 'supported', kit=KIT_A)
    apply(env, KIT_A)
    make_kit(env, [desc('T07')], kit_id=KIT_B)
    answer(env, 'T07', 'risky', kit=KIT_B)
    apply(env, KIT_B)
    b_entry = kit_entries(env, KIT_B)[0]
    result = undo(env, KIT_A)
    assert change(result, 'T07')['action'] == 'left' and change(result, 'T12')['action'] == 'undo'
    assert kit_entries(env) == [b_entry]
    undo(env, KIT_B)                                                                    # A was undone: never restored
    assert kit_entries(env) == []
    assert read_doc(env)['rule_overrides'] == [HAND, INVALID]


def test_undo_leaves_an_entry_the_owner_changed_by_hand(env):
    write_settings(env)
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    apply(env)
    doc = read_doc(env)
    doc['rule_overrides'][-1]['reason'] = 'I edited this'
    write_settings(env, doc)
    result = undo(env)
    assert change(result, 'T07')['action'] == 'left'
    assert read_doc(env)['rule_overrides'][-1]['reason'] == 'I edited this'


def test_repeated_undo_is_idempotent(env):
    write_settings(env)
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    apply(env)
    undo(env)
    after = env['settings'].read_bytes()
    store_after = env['store'].read_bytes()
    result = undo(env)
    assert result['applied'] is False and result['changes'] == []
    assert env['settings'].read_bytes() == after and env['store'].read_bytes() == store_after
    assert states(env) == [('apply', 'committed'), ('undo', 'committed')]


def test_reapplying_an_unchanged_kit_writes_nothing(env):
    write_settings(env)
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    apply(env)
    before = env['settings'].read_bytes()
    result = apply(env)
    assert result['applied'] is False and 'already applied' in change(result, 'T07')['reason']
    assert env['settings'].read_bytes() == before and len(states(env)) == 1


def test_undo_of_an_unknown_kit_is_an_error(env):
    write_settings(env)
    with pytest.raises(ValueError):
        undo(env, 'nope')


# ---------------------------------------------------------------- crash recovery (R7)

def _prepared(env):
    original = write_settings(env)
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    return original, preview(env)['revision']


def test_crash_before_the_settings_write_is_discarded_on_recovery(env, monkeypatch):
    original, rev = _prepared(env)

    def crash(*a, **k):
        raise OSError('power cut before step 2')
    monkeypatch.setattr(ap, '_write_settings', crash)
    with pytest.raises(OSError):
        apply(env, revision=rev)
    assert states(env) == [('apply', 'pending')] and env['settings'].read_bytes() == original
    monkeypatch.undo()
    stale = preview(env)
    assert stale['recovery_required'] is True
    with pytest.raises(ap.StaleRevision):                                             # recovery runs first, under the lock,
        apply(env, revision=stale['revision'])                                        # and changes the store revision
    assert states(env) == [('apply', 'discarded')] and env['settings'].read_bytes() == original
    result = apply(env)
    assert result['applied'] is True and states(env) == [('apply', 'discarded'), ('apply', 'committed')]


def test_crash_between_settings_write_and_commit_is_committed_on_recovery(env, monkeypatch):
    original, rev = _prepared(env)

    def crash(*a, **k):
        raise OSError('power cut before step 3')
    monkeypatch.setattr(ap, '_commit', crash)
    with pytest.raises(OSError):
        apply(env, revision=rev)
    assert states(env) == [('apply', 'pending')] and env['settings'].read_bytes() != original
    monkeypatch.undo()
    assert store.recover(env['settings'], env['store']) == 'committed'
    result = undo(env)                                                                 # the committed apply is undoable
    assert change(result, 'T07')['action'] == 'undo' and json.loads(env['settings'].read_bytes()) == json.loads(original)


def test_a_hand_edited_third_state_is_refused_and_stays_pending(env, monkeypatch):
    original, rev = _prepared(env)
    monkeypatch.setattr(ap, '_commit', lambda *a, **k: (_ for _ in ()).throw(OSError('crash')))
    with pytest.raises(OSError):
        apply(env, revision=rev)
    monkeypatch.undo()
    write_settings(env, settings_doc(overrides=(HAND,)))                                # the owner edits by hand meanwhile
    third = env['settings'].read_bytes()
    with pytest.raises(RecoveryRefused):
        apply(env)
    with pytest.raises(RecoveryRefused):
        undo(env)
    assert states(env) == [('apply', 'pending')] and env['settings'].read_bytes() == third


def test_a_damaged_store_refuses_apply_and_undo(env):
    write_settings(env)
    env['store'].write_bytes(b'{broken')
    with pytest.raises(StoreDamaged):
        ap.apply_changes(env['settings'], env['store'], CAT, load_profiles(), KIT_A, revision='x')
    with pytest.raises(StoreDamaged):
        undo(env)
    with pytest.raises(StoreDamaged):
        ap.preview_apply(load_store(env['store']), CAT, load_profiles(), raw_settings(env), {}, KIT_A)
    assert env['store'].read_bytes() == b'{broken'


# ---------------------------------------------------------------- CLI

def run_cli(capsys, *argv):
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_cli_preview_apply_and_undo_round_trip(env, capsys):
    write_settings(env)
    make_kit(env, [desc('T07'), desc('T08')])
    answer(env, 'T07', 'ok')
    answer(env, 'T08', 'silent')
    code, out, err = run_cli(capsys, 'calibrate', 'apply', '--kit', KIT_A, '--preview', '--json')
    assert code == 0, err
    doc = json.loads(out)
    assert doc['schema'] == 'videosuite-calibrate-apply/1' and doc['tool_version'] and doc['applied'] is False
    assert not (env['settings'].parent / 'calibration.lock').exists()                   # preview takes no lock, writes nothing
    veto = change(doc, 'T08')['id']
    code, out, err = run_cli(capsys, 'calibrate', 'apply', '--kit', KIT_A, '--revision', doc['revision'],
                             '--confirm-veto', veto, '--json')
    assert code == 0, err
    done = json.loads(out)
    assert done['applied'] is True and change(done, 'T08')['action'] == 'veto'
    assert [e['rule'] for e in kit_entries(env)] == ['video_codecs.av1', 'audio.opus']
    code, out, err = run_cli(capsys, 'calibrate', 'apply', '--undo', KIT_A, '--json')
    assert code == 0, err
    assert json.loads(out)['schema'] == 'videosuite-calibrate-apply/1' and kit_entries(env) == []
    code, out, err = run_cli(capsys, 'calibrate', 'apply', '--kit', KIT_A, '--preview')
    assert code == 0 and 'T07' in out


def test_cli_usage_errors_and_refusals(env, capsys):
    write_settings(env)
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    assert run_cli(capsys, 'calibrate', 'apply', '--kit', KIT_A)[0] == 2                   # no --revision
    assert run_cli(capsys, 'calibrate', 'apply', '--json')[0] == 2                         # neither --kit nor --undo
    assert run_cli(capsys, 'calibrate', 'apply', '--kit', KIT_A, '--undo', KIT_A)[0] == 2
    assert run_cli(capsys, 'calibrate', 'apply', '--kit', KIT_A, '--preview', '--confirm-veto', 'x')[0] == 2
    assert run_cli(capsys, 'calibrate', 'apply', '--kit', 'unknown', '--preview')[0] == 2
    code, out, err = run_cli(capsys, 'calibrate', 'apply', '--kit', KIT_A, '--revision', 'stale')
    assert code == 1 and 'preview' in err
    env['settings'].write_bytes(b'{not json')
    code, out, err = run_cli(capsys, 'calibrate', 'apply', '--kit', KIT_A, '--preview')
    assert code == 1 and 'not changed' in err
    env['store'].write_bytes(b'garbage')
    code, out, err = run_cli(capsys, 'calibrate', 'apply', '--undo', KIT_A)
    assert code == 1 and 'damaged' in err
    assert env['store'].read_bytes() == b'garbage'


def test_cli_preview_reports_recovery_required_without_writing(env, capsys):
    write_settings(env)
    make_kit(env, [desc('T07')])
    data = load_store(env['store'])['data']
    data['applied'] = [{'tx': 't', 'state': 'pending', 'kit': KIT_A, 'kind': 'apply', 'settings_pre': sha(b'a'),
                        'settings_post': sha(b'b'), 'entries_written': [], 'entries_replaced': []}]
    write_json_atomic(env['store'], data, keep_backup=False)
    before = env['store'].read_bytes()
    code, out, err = run_cli(capsys, 'calibrate', 'apply', '--kit', KIT_A, '--preview', '--json')
    assert code == 0 and json.loads(out)['recovery_required'] is True
    assert env['store'].read_bytes() == before
    code, out, err = run_cli(capsys, 'calibrate', 'apply', '--kit', KIT_A, '--revision', json.loads(out)['revision'])
    assert code == 1 and 'settings' in err                                              # third state: refused
    assert env['store'].read_bytes() == before


# ---------------------------------------------------------------- dirty input

def test_a_bom_file_with_odd_entries_is_preserved_semantically(env):
    doc = settings_doc(overrides=(HAND, 42, 'text', None, INVALID))
    original = write_settings(env, raw=b'\xef\xbb\xbf' + json.dumps(doc).encode('utf-8'))
    errors_before = st.load_settings(env['settings'])['errors']
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    apply(env)
    assert env['settings'].with_name('settings.json.bak').read_bytes() == original
    assert read_doc(env)['rule_overrides'][:5] == [HAND, 42, 'text', None, INVALID]
    assert st.load_settings(env['settings'])['errors'] == errors_before
    undo(env)
    assert read_doc(env) == doc


def test_a_malformed_kit_record_or_transaction_refuses(env):
    write_settings(env)
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    apply(env)
    data = load_store(env['store'])['data']
    data['applied'][0]['entries_written'] = ['not an entry']
    write_json_atomic(env['store'], data, keep_backup=False)
    before = env['settings'].read_bytes()
    with pytest.raises(StoreDamaged):
        undo(env)
    data['kits'][KIT_A]['answers'].append('junk')
    write_json_atomic(env['store'], data, keep_backup=False)
    with pytest.raises(StoreDamaged):
        preview(env)
    assert env['settings'].read_bytes() == before


AV1_OLDER = {'device': DEV, 'player': 'builtin_usb', 'rule': 'video_codecs.av1', 'value': ['risky', 'owner', 'older', 'owner_test'],
             'reason': 'calibration kit older-kit', 'owner_statement': True, 'kit': 'older-kit',
             'applied_at': '2026-10-01T10:00:00+00:00', 'when': {}}


def test_b3_f2_an_invalid_entry_with_a_kit_key_is_a_manual_entry_kept_through_apply_and_undo(env):
    invalid = dict(AV1_OLDER, private_note='x')                                 # the loader rejects the unknown key
    write_settings(env, settings_doc(overrides=(HAND, invalid)))
    errors_before = st.load_settings(env['settings'])['errors']
    assert any('private_note' in e for e in errors_before)
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    result = apply(env)
    assert change(result, 'T07')['action'] == 'skip' and 'manual entry present' in change(result, 'T07')['reason']
    assert result['applied'] is False and read_doc(env)['rule_overrides'] == [HAND, invalid]
    assert st.load_settings(env['settings'])['errors'] == errors_before
    undo(env)
    assert read_doc(env)['rule_overrides'] == [HAND, invalid]


def test_b3_f2_a_valid_entry_with_a_kit_key_but_no_history_is_a_manual_entry(env):
    write_settings(env, settings_doc(overrides=(HAND, AV1_OLDER), extra=False))
    assert st.load_settings(env['settings'])['errors'] == []
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    result = apply(env)
    assert change(result, 'T07')['action'] == 'skip' and 'manual entry present' in change(result, 'T07')['reason']
    assert read_doc(env)['rule_overrides'] == [HAND, AV1_OLDER]


def test_b3_f2_an_entry_edited_after_its_kit_wrote_it_is_no_longer_kit_owned(env):
    write_settings(env, settings_doc(overrides=(HAND,)))
    make_kit(env, [desc('T07')], kit_id=KIT_A)
    answer(env, 'T07', 'ok', kit=KIT_A)
    apply(env, KIT_A)
    doc = read_doc(env)
    doc['rule_overrides'][-1]['reason'] = 'my words now'                       # still valid, but not what the kit wrote
    write_settings(env, doc)
    edited = read_doc(env)['rule_overrides'][-1]
    make_kit(env, [desc('T07')], kit_id=KIT_B)
    answer(env, 'T07', 'risky', kit=KIT_B)
    result = apply(env, KIT_B)
    assert change(result, 'T07')['action'] == 'skip' and 'manual entry present' in change(result, 'T07')['reason']
    assert read_doc(env)['rule_overrides'] == [HAND, edited]


def test_b3_f2_an_entry_of_an_undone_kit_is_not_kit_owned(env):
    write_settings(env, settings_doc(overrides=(HAND,)))
    make_kit(env, [desc('T07')], kit_id=KIT_A)
    answer(env, 'T07', 'ok', kit=KIT_A)
    apply(env, KIT_A)
    a_entry = kit_entries(env, KIT_A)[0]
    undo(env, KIT_A)
    doc = read_doc(env)
    doc['rule_overrides'].append(a_entry)                                      # the owner puts it back by hand
    write_settings(env, doc)
    make_kit(env, [desc('T07')], kit_id=KIT_B)
    answer(env, 'T07', 'risky', kit=KIT_B)
    result = apply(env, KIT_B)
    assert change(result, 'T07')['action'] == 'skip' and 'manual entry present' in change(result, 'T07')['reason']
    assert read_doc(env)['rule_overrides'] == [HAND, a_entry]


def test_b3_f2_undo_restores_an_owner_entry_that_an_older_version_replaced(env):
    write_settings(env, settings_doc(overrides=(HAND,)))
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    apply(env)
    invalid = dict(AV1_OLDER, private_note='x')
    data = load_store(env['store'])['data']
    data['applied'][-1]['entries_replaced'] = [invalid]                      # what the pre-fix apply recorded
    write_json_atomic(env['store'], data, keep_backup=False)
    result = undo(env)
    assert change(result, 'T07')['action'] == 'undo' and 'is back' in change(result, 'T07')['reason']
    assert read_doc(env)['rule_overrides'] == [HAND, invalid]                 # in place, never dropped


UNRELATED = {'device': DEV, 'player': 'builtin_usb', 'rule': 'audio.ac3', 'value': ['decode', 'inferred', 'mine', 'inference'],
             'reason': 'unrelated'}


def test_b3_f4_several_entries_in_one_scope_are_never_replaced(env):
    write_settings(env, settings_doc(overrides=(HAND,)))
    make_kit(env, [desc('T07')], kit_id=KIT_A)
    answer(env, 'T07', 'ok', kit=KIT_A)
    apply(env, KIT_A)
    e1 = kit_entries(env, KIT_A)[0]
    doc = read_doc(env)
    doc['rule_overrides'] += [UNRELATED, copy.deepcopy(e1)]                   # E1, unrelated, E2 (both kit-owned)
    write_settings(env, doc)
    before = read_doc(env)['rule_overrides']
    make_kit(env, [desc('T07')], kit_id=KIT_B)
    answer(env, 'T07', 'risky', kit=KIT_B)
    result = apply(env, KIT_B)
    c = change(result, 'T07')
    assert c['action'] == 'skip'
    assert c['reason'].startswith('several entries for this rule and scope exist; remove the duplicates by hand')
    assert result['applied'] is False and read_doc(env)['rule_overrides'] == before


def test_b3_f4_undo_leaves_a_scope_whose_record_lists_several_replaced_entries(env):
    write_settings(env, settings_doc(overrides=(HAND,)))
    make_kit(env, [desc('T07')], kit_id=KIT_A)
    answer(env, 'T07', 'ok', kit=KIT_A)
    apply(env, KIT_A)
    e1 = kit_entries(env, KIT_A)[0]
    make_kit(env, [desc('T07')], kit_id=KIT_B)
    answer(env, 'T07', 'risky', kit=KIT_B)
    apply(env, KIT_B)
    data = load_store(env['store'])['data']
    e2 = dict(e1, applied_at='2026-10-17T11:30:00+00:00')
    data['applied'][-1]['entries_replaced'] = [e1, e2]                        # an older / hand-edited record
    write_json_atomic(env['store'], data, keep_backup=False)
    before = env['settings'].read_bytes()
    result = undo(env, KIT_B)
    c = change(result, 'T07')
    assert c['action'] == 'left' and 'several entries' in c['reason']
    assert result['applied'] is False and env['settings'].read_bytes() == before


def _edit_after_pending_save(monkeypatch, env, editor_bytes):
    """An external editor writes the settings right after the store holds the pending transaction (step 1)."""
    real = store._save
    done = []

    def save(path, data):
        real(path, data)
        if not done and any(t.get('state') == 'pending' for t in data['applied']):
            done.append(1)
            env['settings'].write_bytes(editor_bytes)
    monkeypatch.setattr(store, '_save', save)
    return done


@pytest.mark.parametrize('editor_bytes', [b'{"schema": "videosuite-settings/1", "rule_overrides": [', b'{"schema": "videosuite-settings/1"}'])
def test_b3_f3_settings_changed_after_the_pending_save_are_never_overwritten(env, monkeypatch, editor_bytes):
    original = write_settings(env)
    bak = env['settings'].with_name('settings.json.bak')
    bak.write_bytes(b'an older backup')
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    rev = preview(env)['revision']
    done = _edit_after_pending_save(monkeypatch, env, editor_bytes)
    with pytest.raises(ap.ApplyRefused, match='settings changed while applying; run apply again'):
        apply(env, revision=rev)
    assert done and env['settings'].read_bytes() == editor_bytes               # the editor's bytes stay
    assert bak.read_bytes() == b'an older backup'                              # no backup of a third state
    assert states(env) == [('apply', 'discarded')]
    assert original != editor_bytes


def test_b3_f3_a_settings_file_created_after_the_pending_save_is_never_overwritten(env, monkeypatch):
    make_kit(env, [desc('T07')], audio=None)
    answer(env, 'T07', 'ok')
    rev = preview(env)['revision']
    _edit_after_pending_save(monkeypatch, env, b'{"schema": "videosuite-settings/1"}')
    with pytest.raises(ap.ApplyRefused, match='settings changed while applying'):
        apply(env, revision=rev)
    assert env['settings'].read_bytes() == b'{"schema": "videosuite-settings/1"}'
    assert not env['settings'].with_name('settings.json.bak').exists()
    assert states(env) == [('apply', 'discarded')]


def test_b3_f3_undo_rechecks_the_preimage_too(env, monkeypatch):
    write_settings(env)
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    apply(env)
    bak_before = env['settings'].with_name('settings.json.bak').read_bytes()
    _edit_after_pending_save(monkeypatch, env, b'edited')
    with pytest.raises(ap.ApplyRefused, match='settings changed while applying'):
        undo(env)
    assert env['settings'].read_bytes() == b'edited'
    assert env['settings'].with_name('settings.json.bak').read_bytes() == bak_before
    assert states(env) == [('apply', 'committed'), ('undo', 'discarded')]


def test_b3_f3_cli_reports_the_refusal_and_exits_non_zero(env, monkeypatch, capsys):
    write_settings(env)
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    rev = preview(env)['revision']
    _edit_after_pending_save(monkeypatch, env, b'{broken')
    code, out, err = run_cli(capsys, 'calibrate', 'apply', '--kit', KIT_A, '--revision', rev)
    assert code == 1 and 'settings changed while applying; run apply again' in err
    assert env['settings'].read_bytes() == b'{broken' and states(env) == [('apply', 'discarded')]


def test_b3_f3_the_backup_is_the_validated_preimage_even_if_an_editor_races_the_write(env, monkeypatch):
    original = write_settings(env)
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    rev = preview(env)['revision']
    real = ap._write_settings

    def racing(path, *args, **kwargs):                                         # after the re-check, before publication
        Path(path).write_bytes(b'third state')
        return real(path, *args, **kwargs)
    monkeypatch.setattr(ap, '_write_settings', racing)
    apply(env, revision=rev)                                                   # a lock the editor does not take cannot stop this
    assert env['settings'].with_name('settings.json.bak').read_bytes() == original


def _plan_raw(env, data, kit=KIT_A):
    """``apply._plan`` on store data WITHOUT the loader's validation: the defence behind it."""
    raw = raw_settings(env)
    conditions = st.effective_conditions(st.parse_settings_bytes(raw, env['settings']), load_profiles())
    return ap._plan(data, CAT, load_profiles(), raw, conditions, kit, env['settings'])


def test_b3r_t08_without_conditions_is_damaged_and_never_becomes_an_unconditional_entry(env, capsys):
    write_settings(env, settings_doc(audio='avr', overrides=(HAND,)))
    make_kit(env, [desc('T08')], audio=None)                              # the audio output was NOT confirmed
    answer(env, 'T08', 'sound')
    assert change(preview(env), 'T08')['action'] == 'skip'
    data = load_store(env['store'])['data']
    del data['kits'][KIT_A]['descriptor']['descriptors'][0]['conditions']
    write_json_atomic(env['store'], data, keep_backup=False)
    assert load_store(env['store'])['damaged'] is True
    before = _snapshot_files(env)
    code, out, err = run_cli(capsys, 'calibrate', 'record', '--kit', KIT_A, '--test', 'T08', '--player', 'builtin_usb',
                             '--outcome', 'silent')
    assert code == 1 and 'damaged' in err
    for argv in (('apply', '--kit', KIT_A, '--preview'), ('apply', '--kit', KIT_A, '--revision', 'x')):
        code, out, err = run_cli(capsys, 'calibrate', *argv)
        assert code == 1 and 'damaged' in err, argv
    assert _snapshot_files(env) == before
    plan = _plan_raw(env, data)                                           # even past the loader: skipped, never written
    c = change(plan['body'], 'T08')
    assert c['action'] == 'skip' and 'condition' in c['reason'] and plan['writes'] == []


def test_b3r_an_answer_without_a_required_condition_token_is_never_applied(env):
    write_settings(env, settings_doc(audio='tv_speakers', overrides=(HAND,)))
    make_kit(env, [desc('T08')], audio='tv_speakers')
    answer(env, 'T08', 'sound')
    assert change(preview(env), 'T08')['action'] == 'change'                  # complete answer: it would apply
    data = load_store(env['store'])['data']
    for broken in ({'usb_filesystem': 'exfat', 'tv_software': 'TV-1.0'}, None, 'tv_speakers'):
        d = copy.deepcopy(data)
        if broken is None:
            del d['kits'][KIT_A]['answers'][0]['conditions']
        else:
            d['kits'][KIT_A]['answers'][0]['conditions'] = broken
        plan = _plan_raw(env, d)
        c = change(plan['body'], 'T08')
        assert c['action'] == 'skip' and plan['writes'] == [], broken
    d = copy.deepcopy(data)
    d['kits'][KIT_A]['descriptor']['descriptors'][0]['conditions'] = 'audio_output'
    plan = _plan_raw(env, d)
    assert change(plan['body'], 'T08')['action'] == 'skip' and plan['writes'] == []


def test_b3r_duplicates_in_one_scope_are_explained_before_a_manual_collision(env):
    manual = {'device': DEV, 'player': 'builtin_usb', 'rule': 'video_codecs.av1',
              'value': ['ok', 'inferred', 'mine', 'inference'], 'reason': 'my own'}
    twice = (HAND, manual, dict(manual, reason='my own again'))
    write_settings(env, settings_doc(overrides=twice))
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    c = change(preview(env), 'T07')
    assert c['action'] == 'skip'
    assert c['reason'].startswith('several entries for this rule and scope exist; remove the duplicates by hand')
    write_settings(env, settings_doc(overrides=(HAND, manual)))           # one manual entry: still the manual skip
    c = change(preview(env), 'T07')
    assert c['action'] == 'skip' and 'manual entry present' in c['reason']


def test_b3r_a_manual_and_a_kit_entry_in_one_scope_are_duplicates(env):
    write_settings(env, settings_doc(overrides=(HAND,)))
    make_kit(env, [desc('T07')], kit_id=KIT_A)
    answer(env, 'T07', 'ok', kit=KIT_A)
    apply(env, KIT_A)
    doc = read_doc(env)
    doc['rule_overrides'].append({'device': DEV, 'player': 'builtin_usb', 'rule': 'video_codecs.av1',
                                  'value': ['ok', 'inferred', 'mine', 'inference'], 'reason': 'my own', 'when': {}})
    write_settings(env, doc)
    make_kit(env, [desc('T07')], kit_id=KIT_B)
    answer(env, 'T07', 'risky', kit=KIT_B)
    c = change(preview(env, KIT_B), 'T07')
    assert c['action'] == 'skip' and c['reason'].startswith('several entries for this rule and scope exist')


def _snapshot_files(env):
    folder = env['settings'].parent
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file() and p.name != 'calibration.lock'}


def test_b3_f1_a_malformed_history_refuses_apply_and_undo_before_any_file_or_backup_changes(env, capsys):
    write_settings(env)
    make_kit(env, [desc('T07'), desc('T12')])
    answer(env, 'T07', 'ok')
    apply(env)                                                               # settings.json.bak and calibration.json.bak exist
    answer(env, 'T12', 'supported')
    data = load_store(env['store'])['data']
    data['applied'][0]['entries_written'] = ['not an entry']
    del data['applied'][0]['settings_post']
    write_json_atomic(env['store'], data, keep_backup=False)
    before = _snapshot_files(env)
    assert {'settings.json', 'settings.json.bak', 'calibration.json', 'calibration.json.bak'} <= set(before)
    with pytest.raises(StoreDamaged):
        ap.apply_changes(env['settings'], env['store'], CAT, load_profiles(), KIT_A, revision='x')
    with pytest.raises(StoreDamaged):
        undo(env)
    with pytest.raises(StoreDamaged):
        ap.preview_apply(data, CAT, load_profiles(), raw_settings(env), {}, KIT_A)
    for argv in (('apply', '--kit', KIT_A, '--revision', 'x'), ('apply', '--undo', KIT_A), ('apply', '--kit', KIT_A, '--preview')):
        code, out, err = run_cli(capsys, 'calibrate', *argv)
        assert code == 1 and 'damaged' in err, argv
    assert _snapshot_files(env) == before


def test_a_settings_file_over_the_size_limit_is_refused(env):
    small = len(json.dumps(settings_doc(overrides=(dict(HAND, reason=''),)), indent=4).encode('utf-8'))
    write_settings(env, settings_doc(overrides=(dict(HAND, reason='x' * (st.MAX_SETTINGS_BYTES - small - 200)),)))
    assert st.load_settings(env['settings'])['loaded'] is True                         # still usable today
    make_kit(env, [desc('T07')])
    answer(env, 'T07', 'ok')
    before = env['settings'].read_bytes()
    with pytest.raises(ap.SettingsRefused, match='1 MB'):
        apply(env)
    assert env['settings'].read_bytes() == before and states(env) == []


@pytest.mark.parametrize('output', ['avr', 'soundbar', 'tv_speakers'])
def test_t01_requires_tv_speakers_at_preview_and_apply(env, output):
    before = write_settings(env, settings_doc(audio=output, overrides=()))
    make_kit(env, [desc('T01')], audio=output)
    answer(env, 'T01', 'objects_rendered')
    proposed = preview(env)
    result = apply(env, revision=proposed['revision'])
    if output == 'tv_speakers':
        assert change(proposed, 'T01')['action'] == 'change'
        assert result['applied'] is True
        assert kit_entries(env)[0]['when'] == {'audio_output': 'tv_speakers'}
    else:
        reason = (f'this test needs TV speakers; your session says {output} — '
                  'change the settings, confirm the conditions again, answer again')
        for response in (proposed, result):
            assert change(response, 'T01')['action'] == 'skip'
            assert {'test': 'T01', 'player': 'builtin_usb', 'reason': reason} in response['skipped']
            assert response['applied'] is False
        assert env['settings'].read_bytes() == before
        assert states(env) == []


def test_t01_reconfirming_conditions_requires_a_fresh_answer(env):
    write_settings(env, settings_doc(audio='avr', overrides=()))
    kit_file = make_kit(env, [desc('T01')], audio='avr')
    answer(env, 'T01', 'objects_rendered')
    write_settings(env, settings_doc(audio='tv_speakers', overrides=()))
    set_session(env['store'], kit_file, tv_software='TV-1.0',
                audio_output='tv_speakers', usb_filesystem='exfat')
    assert change(preview(env), 'T01')['action'] == 'skip'
    answer(env, 'T01', 'objects_rendered')
    assert apply(env)['applied'] is True


@pytest.mark.parametrize('tid,outcome', [('T10', 'sound'), ('T11', 'supported')])
def test_old_track_test_without_stream_binding_requires_rebuilding(env, tid, outcome):
    before = write_settings(env, settings_doc(overrides=()))
    make_kit(env, [desc(tid)])
    answer(env, tid, outcome)
    result = apply(env)
    assert change(result, tid)['action'] == 'skip'
    assert 'rebuild the kit' in change(result, tid)['reason']
    assert result['applied'] is False and env['settings'].read_bytes() == before
