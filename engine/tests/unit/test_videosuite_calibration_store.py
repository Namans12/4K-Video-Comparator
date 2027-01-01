"""Calibration store, OS lock, recovery and the session/record/status commands (Plan 4A C8)."""
import copy
import hashlib
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from videosuite import cli
from videosuite.calibration import store
from videosuite.calibration.store import (LockTimeout, RecoveryRefused, StoreDamaged, calibration_path, kit_status,
                                          load_store, locked, record_answer, recover, set_session,
                                          write_json_atomic)

REPO = Path(__file__).resolve().parents[2]
FIXED = [{'id': 'unsure', 'text': 'Not sure', 'value': None}, {'id': 'skipped', 'text': 'Skip', 'value': None}]


@pytest.mark.parametrize('required', ['tv_speakers', [], None, {'audio_output': 'typo'},
                                       {'usb_filesystem': 'exfat'}])
def test_descriptor_rejects_malformed_required_conditions(required):
    item = descriptor('T01')
    item['required_conditions'] = required
    assert 'required_conditions' in (store.descriptor_errors(item) or '')


@pytest.mark.parametrize('stream', [None, {}, {'kind': 'audio', 'ordinal': 0}, 'track 2'])
def test_descriptor_rejects_malformed_selected_stream(stream):
    item = descriptor('T10')
    item['source']['stream'] = stream
    assert 'stream' in (store.descriptor_errors(item) or '')


def descriptor(test, player='builtin_usb', manual=False, predicted='plays', rule='containers.mkv'):
    return {'test': test, 'player': player, 'title': f'Title {test}', 'class': 'decisive', 'rule': rule,
            'instruction': 'Play it.', 'question': 'What happened?',
            'outcomes': [{'id': 'plays', 'text': 'Plays', 'value': 'ok'}, {'id': 'silent', 'text': 'No sound', 'value': 'silent'}]
                        + copy.deepcopy(FIXED),
            'conditions': ['audio_output'], 'manual': manual, 'file': None if manual else f'{test}.mkv',
            'source': {'kind': 'manual' if manual else 'invented', 'file': None,
                       'verification': None if manual else {'sha256': 'ab' * 32, 'bytes': 10, 'status': 'verified'}},
            'prediction': {'outcome': predicted, 'text': 'It plays', 'evidence': 'official'}}


def make_kit_file(folder, tests=('T01', 'T02', 'T03', 'T04', 'T05', 'T06'), kit_id='abcdef012345-' + '0' * 64):
    descriptors = [descriptor(t) for t in tests] + [descriptor('T16', manual=True, predicted=None),
                                                    descriptor('T01', player='kodi', predicted='silent')]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'kit.json'
    path.write_text(json.dumps({'id': kit_id, 'kit_id': kit_id, 'catalogue_version': 1, 'built_at': '2026-10-17T10:00:00+00:00',
                                'out': str(folder), 'descriptors': descriptors}), encoding='utf-8')
    return path, kit_id


@pytest.fixture
def env(tmp_path, monkeypatch):
    settings = tmp_path / 'suite' / 'settings.json'
    monkeypatch.setenv('VIDEOSUITE_SETTINGS', str(settings))
    monkeypatch.setenv('VIDEOSUITE_CALIBRATION', str(tmp_path / 'suite' / 'calibration.json'))
    return {'settings': settings, 'store': tmp_path / 'suite' / 'calibration.json', 'tmp': tmp_path}


def session(env, kit_file, tv='TV-1.0', audio='soundbar', fs='exfat', now='2026-10-17T10:01:00+00:00'):
    return set_session(env['store'], kit_file, tv_software=tv, audio_output=audio, usb_filesystem=fs, now=now)


# ---------------------------------------------------------------- paths and atomic write

def test_calibration_path_env_override_and_default(tmp_path, monkeypatch):
    monkeypatch.setenv('VIDEOSUITE_CALIBRATION', str(tmp_path / 'x' / 'c.json'))
    assert calibration_path() == tmp_path / 'x' / 'c.json'
    monkeypatch.delenv('VIDEOSUITE_CALIBRATION')
    monkeypatch.setenv('VIDEOSUITE_SETTINGS', str(tmp_path / 'suite' / 'settings.json'))
    assert calibration_path() == tmp_path / 'suite' / 'calibration.json'


def test_write_json_atomic_round_trip_backup_and_no_leftovers(tmp_path):
    target = tmp_path / 'sub' / 'f.json'
    write_json_atomic(target, {'a': 1}, keep_backup=True)
    assert json.loads(target.read_bytes()) == {'a': 1}
    assert not (tmp_path / 'sub' / 'f.json.bak').exists()          # nothing to back up the first time
    first = target.read_bytes()
    write_json_atomic(target, {'a': 2}, keep_backup=True)
    assert (tmp_path / 'sub' / 'f.json.bak').read_bytes() == first
    write_json_atomic(target, {'a': 3}, keep_backup=False)
    assert (tmp_path / 'sub' / 'f.json.bak').read_bytes() == first   # no new backup without keep_backup
    assert sorted(p.name for p in (tmp_path / 'sub').iterdir()) == ['f.json', 'f.json.bak']
    assert b'\r' not in target.read_bytes()


def test_write_json_atomic_failure_keeps_old_file_and_cleans_up(tmp_path, monkeypatch):
    target = tmp_path / 'f.json'
    write_json_atomic(target, {'a': 1}, keep_backup=True)
    old = target.read_bytes()

    def boom(src, dst):
        raise OSError('disk gone')
    monkeypatch.setattr(store.os, 'replace', boom)
    with pytest.raises(OSError):
        write_json_atomic(target, {'a': 2}, keep_backup=True)
    monkeypatch.undo()
    assert target.read_bytes() == old
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith('.tmp')] == []


def test_write_json_atomic_uses_unique_temp_files(tmp_path, monkeypatch):
    seen = []
    real = os.replace
    monkeypatch.setattr(store.os, 'replace', lambda s, d: (seen.append(Path(s).name), real(s, d))[1])
    write_json_atomic(tmp_path / 'f.json', {}, keep_backup=False)
    write_json_atomic(tmp_path / 'f.json', {}, keep_backup=False)
    assert len(seen) == 2 and seen[0] != seen[1]


# ---------------------------------------------------------------- load_store

def test_load_store_missing_is_empty_not_damaged(tmp_path):
    loaded = load_store(tmp_path / 'none.json')
    assert loaded['loaded'] is False and loaded['damaged'] is False and loaded['errors'] == []
    assert loaded['data']['schema'] == store.STORE_SCHEMA and loaded['data']['rev'] == 0
    assert loaded['data']['kits'] == {} and loaded['data']['applied'] == []


@pytest.mark.parametrize('content', [b'{not json', b'[]', b'{"schema": "other/9", "rev": 0, "kits": {}, "applied": []}',
                                     b'\xff\xfe\x00', b'{"schema": "videosuite-calibration/1", "rev": "x", "kits": {}, "applied": []}',
                                     b'{"schema": "videosuite-calibration/1", "rev": 1, "kits": [], "applied": []}'])
def test_load_store_damaged_variants(tmp_path, content):
    path = tmp_path / 'c.json'
    path.write_bytes(content)
    loaded = load_store(path)
    assert loaded['damaged'] is True and loaded['loaded'] is False and loaded['errors']


def test_load_store_never_raises_on_unreadable(tmp_path):
    folder = tmp_path / 'c.json'
    folder.mkdir()                       # a directory where the file should be
    assert load_store(folder)['damaged'] is True


def test_damaged_store_refuses_every_mutation_and_touches_nothing(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    env['store'].parent.mkdir(parents=True)
    env['store'].write_bytes(b'{broken')
    bak = env['store'].with_name('calibration.json.bak')
    bak.write_bytes(b'precious')
    with pytest.raises(StoreDamaged):
        session(env, kit_file)
    with pytest.raises(StoreDamaged):
        record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='plays')
    with pytest.raises(StoreDamaged):
        recover(env['settings'], env['store'])
    assert env['store'].read_bytes() == b'{broken' and bak.read_bytes() == b'precious'
    with pytest.raises(StoreDamaged):
        kit_status(env['store'])


# ---------------------------------------------------------------- session

def test_session_copies_descriptor_and_round_trips(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    result = session(env, kit_file)
    assert result == {'kit_id': kit_id, 'session': {'tv_software': 'TV-1.0', 'audio_output': 'soundbar',
                                                    'usb_filesystem': 'exfat', 'confirmed_at': '2026-10-17T10:01:00+00:00'}}
    loaded = load_store(env['store'])
    assert loaded['loaded'] and not loaded['damaged'] and loaded['data']['rev'] == 1
    kit = loaded['data']['kits'][kit_id]
    assert kit['descriptor']['id'] == kit_id and len(kit['descriptor']['descriptors']) == 8
    assert kit['descriptor']['descriptors'][0]['prediction']['outcome'] == 'plays'
    assert kit['sessions'] == [result['session']] and kit['answers'] == [] and kit['superseded'] == []


def test_session_validates_fields_and_kit_file(env):
    kit_file, _ = make_kit_file(env['tmp'] / 'kit')
    for bad in ({'tv_software': ''}, {'tv_software': '   '}, {'audio_output': 'hifi'}, {'usb_filesystem': 'ext4'}):
        args = {'tv': 'V1', 'audio': 'avr', 'fs': 'ntfs'}
        args.update({{'tv_software': 'tv', 'audio_output': 'audio', 'usb_filesystem': 'fs'}[k]: v for k, v in bad.items()})
        with pytest.raises(ValueError):
            session(env, kit_file, **args)
    assert not env['store'].exists()
    with pytest.raises(ValueError):
        session(env, env['tmp'] / 'nope.json')
    broken = env['tmp'] / 'broken.json'
    broken.write_text('{"id": "x"}')
    with pytest.raises(ValueError):
        session(env, broken)
    assert not env['store'].exists()


def test_session_unknown_conditions_allowed_and_later_session_appends(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file, audio=None, fs=None)
    session(env, kit_file, tv='TV-2.0', now='2026-10-17T11:00:00+00:00')
    kit = load_store(env['store'])['data']['kits'][kit_id]
    assert [s['tv_software'] for s in kit['sessions']] == ['TV-1.0', 'TV-2.0']
    assert kit['sessions'][0]['audio_output'] is None and kit['sessions'][0]['usb_filesystem'] is None


def test_session_refuses_a_kit_file_whose_descriptor_changed_after_it_was_stored(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file)
    doc = json.loads(kit_file.read_text())
    doc['descriptors'][0]['prediction']['outcome'] = 'silent'      # predictions are frozen at build time
    kit_file.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='differs'):
        session(env, kit_file)
    assert load_store(env['store'])['data']['rev'] == 1


# ---------------------------------------------------------------- record

def test_record_requires_a_session(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    with pytest.raises(ValueError, match='session'):
        record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='plays')
    session(env, kit_file)
    record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='plays')


def test_record_refuses_unknown_kit_test_player_and_outcome(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file)
    bad = [dict(kit='nope', test='T01', player='builtin_usb', outcome='plays'),
           dict(kit=kit_id, test='T99', player='builtin_usb', outcome='plays'),
           dict(kit=kit_id, test='T02', player='kodi', outcome='plays'),           # T02 has no kodi descriptor
           dict(kit=kit_id, test='T01', player='justplayer', outcome='plays'),
           dict(kit=kit_id, test='T01', player='builtin_usb', outcome='bogus'),
           dict(kit=kit_id, test='T01', player='builtin_usb', outcome='')]
    for kwargs in bad:
        with pytest.raises(ValueError):
            record_answer(env['store'], **kwargs)
    assert load_store(env['store'])['data']['rev'] == 1
    assert load_store(env['store'])['data']['kits'][kit_id]['answers'] == []


def test_record_manual_t16_and_unsure_skipped_are_recordable(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file)
    a = record_answer(env['store'], kit=kit_id, test='T16', player='builtin_usb', outcome='plays')['answer']
    assert a['test'] == 'T16' and a['match'] == 'none'                              # no prediction for the manual test
    assert record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='unsure')['answer']['match'] == 'unsure'
    assert record_answer(env['store'], kit=kit_id, test='T02', player='builtin_usb', outcome='skipped')['answer']['match'] == 'none'


def test_record_shape_match_and_summary(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file)
    first = record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='plays', note='fine',
                          now='2026-10-17T10:05:00+00:00')
    assert first['answer'] == {'kit_id': kit_id, 'test': 'T01', 'player': 'builtin_usb', 'outcome': 'plays', 'note': 'fine',
                               'conditions': {'audio_output': 'soundbar', 'usb_filesystem': 'exfat', 'tv_software': 'TV-1.0'},
                               'at': '2026-10-17T10:05:00+00:00', 'older_tv_software': False, 'match': 'matches'}
    assert first['summary'] == {'done': 1, 'total': 8, 'matches': 1, 'differs': 0}
    second = record_answer(env['store'], kit=kit_id, test='T02', player='builtin_usb', outcome='silent')
    assert second['answer']['match'] == 'differs'
    assert second['summary'] == {'done': 2, 'total': 8, 'matches': 1, 'differs': 1}


def test_re_recording_replaces_the_current_answer_and_keeps_history(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file)
    record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='silent')
    result = record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='plays')
    kit = load_store(env['store'])['data']['kits'][kit_id]
    assert [a['outcome'] for a in kit['answers']] == ['plays']
    assert [a['outcome'] for a in kit['superseded']] == ['silent']
    assert result['summary']['done'] == 1


def test_note_is_capped_and_control_characters_stripped(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file)
    note = 'a\x00b\x1b[31mc\nd\te\x7f' + 'x' * 600
    saved = record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='plays', note=note)['answer']['note']
    assert len(saved) == 500
    assert not any(ord(c) < 32 or 127 <= ord(c) < 160 for c in saved)
    assert saved.startswith('ab[31mcde')


def test_conditions_snapshot_is_immutable_and_older_tv_software_is_flagged(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file, tv='TV-1.0', audio='soundbar')
    record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='plays')
    session(env, kit_file, tv='TV-2.0', audio='avr', now='2026-10-17T12:00:00+00:00')
    record_answer(env['store'], kit=kit_id, test='T02', player='builtin_usb', outcome='plays')
    kit = load_store(env['store'])['data']['kits'][kit_id]
    by_test = {a['test']: a for a in kit['answers']}
    assert by_test['T01']['conditions'] == {'audio_output': 'soundbar', 'usb_filesystem': 'exfat', 'tv_software': 'TV-1.0'}
    assert by_test['T02']['conditions'] == {'audio_output': 'avr', 'usb_filesystem': 'exfat', 'tv_software': 'TV-2.0'}
    status = kit_status(env['store'], kit_id)
    flags = {a['test']: a['older_tv_software'] for a in status['answers']}
    assert flags == {'T01': True, 'T02': False}
    assert status['session']['tv_software'] == 'TV-2.0'


def test_rev_increments_on_every_mutation(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    revs = []
    session(env, kit_file)
    revs.append(load_store(env['store'])['data']['rev'])
    record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='plays')
    revs.append(load_store(env['store'])['data']['rev'])
    record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='silent')
    revs.append(load_store(env['store'])['data']['rev'])
    assert revs == [1, 2, 3]
    assert env['store'].with_name('calibration.json.bak').exists()


# ---------------------------------------------------------------- status

def test_status_with_no_store_is_empty_and_writes_nothing(env):
    status = kit_status(env['store'])
    assert status == {'recovery_required': False, 'kit': None, 'session': None, 'answers': [],
                      'summary': {'done': 0, 'total': 0, 'matches': 0, 'differs': 0}}
    assert not env['store'].exists() and not env['store'].parent.exists()


def test_status_works_offline_from_the_stored_descriptor(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file)
    record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='plays')
    kit_file.unlink()
    (env['tmp'] / 'kit').rmdir()                       # the kit folder is gone: nothing is read from it
    status = kit_status(env['store'], kit_id)
    assert status['kit']['id'] == kit_id and status['kit']['catalogue_version'] == 1
    assert status['kit']['built_at'] == '2026-10-17T10:00:00+00:00' and 'out' in status['kit']
    assert len(status['kit']['descriptors']) == 8
    assert status['summary'] == {'done': 1, 'total': 8, 'matches': 1, 'differs': 0}
    assert status['recovery_required'] is False
    assert status['answers'][0]['match'] == 'matches'
    with pytest.raises(ValueError):
        kit_status(env['store'], 'unknown')


def test_status_default_kit_is_the_one_with_the_latest_session(env):
    k1, id1 = make_kit_file(env['tmp'] / 'k1', kit_id='111111111111-' + '1' * 64)
    k2, id2 = make_kit_file(env['tmp'] / 'k2', kit_id='222222222222-' + '2' * 64)
    session(env, k1, now='2026-10-17T10:00:00+00:00')
    session(env, k2, now='2026-10-17T11:00:00+00:00')
    assert kit_status(env['store'])['kit']['id'] == id2
    session(env, k1, now='2026-10-17T12:00:00+00:00')
    assert kit_status(env['store'])['kit']['id'] == id1
    assert kit_status(env['store'], id2)['kit']['id'] == id2


def tx(state='pending', pre=None, post=None, kit='k'):
    return {'tx': 'tx-1', 'state': state, 'kit': kit, 'kind': 'apply', 'settings_pre': pre, 'settings_post': post,
            'entries_written': [], 'entries_replaced': []}


def seed_store_with_tx(env, transaction):
    data = load_store(env['store'])['data']
    data['applied'] = [transaction]
    env['store'].parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(env['store'], data, keep_backup=False)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_pending_tx_marks_recovery_required_without_writing(env):
    seed_store_with_tx(env, tx(pre=sha(b'a'), post=sha(b'b')))
    before = env['store'].read_bytes()
    mtime = env['store'].stat().st_mtime_ns
    assert kit_status(env['store'])['recovery_required'] is True
    assert env['store'].read_bytes() == before and env['store'].stat().st_mtime_ns == mtime
    assert not env['store'].with_name('calibration.json.bak').exists()


# ---------------------------------------------------------------- recover

def applied_states(env):
    return [t['state'] for t in load_store(env['store'])['data']['applied']]


def test_recover_post_hash_commits(env):
    env['settings'].parent.mkdir(parents=True, exist_ok=True)
    env['settings'].write_bytes(b'new settings')
    seed_store_with_tx(env, tx(pre=sha(b'old'), post=sha(b'new settings')))
    assert recover(env['settings'], env['store']) == 'committed'
    assert applied_states(env) == ['committed']
    assert load_store(env['store'])['data']['rev'] == 1
    assert recover(env['settings'], env['store']) is None


def test_recover_pre_hash_discards(env):
    env['settings'].parent.mkdir(parents=True, exist_ok=True)
    env['settings'].write_bytes(b'old settings')
    seed_store_with_tx(env, tx(pre=sha(b'old settings'), post=sha(b'new')))
    assert recover(env['settings'], env['store']) == 'discarded'
    assert applied_states(env) == ['discarded']


def test_recover_missing_settings_file_matches_a_null_pre_hash(env):
    seed_store_with_tx(env, tx(pre=None, post=sha(b'new')))
    assert recover(env['settings'], env['store']) == 'discarded'


def test_recover_third_state_is_refused_and_stays_pending(env):
    env['settings'].parent.mkdir(parents=True, exist_ok=True)
    env['settings'].write_bytes(b'hand edited')
    seed_store_with_tx(env, tx(pre=sha(b'old'), post=sha(b'new')))
    before = env['store'].read_bytes()
    with pytest.raises(RecoveryRefused):
        recover(env['settings'], env['store'])
    assert env['store'].read_bytes() == before and applied_states(env) == ['pending']


def test_recover_with_nothing_pending_returns_none_and_writes_nothing(env):
    seed_store_with_tx(env, tx(state='committed', pre=sha(b'x'), post=sha(b'y')))
    before = env['store'].read_bytes()
    assert recover(env['settings'], env['store']) is None
    assert env['store'].read_bytes() == before


def test_settings_digest_matches_sha256_of_exact_bytes(env):
    assert store.settings_digest(env['settings']) is None
    env['settings'].parent.mkdir(parents=True)
    env['settings'].write_bytes(b'abc')
    assert store.settings_digest(env['settings']) == sha(b'abc')


# ---------------------------------------------------------------- the OS lock (real processes)

PY = sys.executable


def run_py(code, *args, env_extra=None, **kwargs):
    environment = dict(os.environ, **(env_extra or {}))
    environment['PYTHONPATH'] = str(REPO) + os.pathsep + environment.get('PYTHONPATH', '')
    return subprocess.Popen([PY, '-c', textwrap.dedent(code), *map(str, args)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=environment, text=True, **kwargs)


HOLDER = """
    import sys, time
    from pathlib import Path
    from videosuite.calibration.store import locked
    with locked(Path(sys.argv[1]), timeout_s=5):
        print('held', flush=True)
        time.sleep(float(sys.argv[2]))
    print('released', flush=True)
"""


def wait_held(proc):
    line = proc.stdout.readline()
    assert line.strip() == 'held', (line, proc.stderr.read() if proc.poll() is not None else '')


def test_lock_second_process_waits_then_acquires_after_release(tmp_path):
    settings = tmp_path / 'settings.json'
    holder = run_py(HOLDER, settings, 1.5)
    try:
        wait_held(holder)
        start = time.monotonic()
        with locked(settings, timeout_s=20):                 # the test process is the "second process"
            waited = time.monotonic() - start
        assert 0.5 < waited < 15
    finally:
        holder.kill()
        holder.wait()


def test_lock_held_by_another_process_times_out_with_clear_message(tmp_path):
    settings = tmp_path / 'settings.json'
    holder = run_py(HOLDER, settings, 30)
    try:
        wait_held(holder)
        start = time.monotonic()
        with pytest.raises(LockTimeout) as info:
            with locked(settings, timeout_s=1.0):
                pytest.fail('lock must not be granted')
        assert 0.8 <= time.monotonic() - start < 10
        assert 'calibration' in str(info.value) and 'waited' in str(info.value)
    finally:
        holder.kill()
        holder.wait()


def test_killed_holder_releases_the_lock_without_stale_logic(tmp_path):
    settings = tmp_path / 'settings.json'
    holder = run_py(HOLDER, settings, 60)
    wait_held(holder)
    holder.kill()
    holder.wait()
    start = time.monotonic()
    with locked(settings, timeout_s=10):
        pass
    assert time.monotonic() - start < 5
    assert (tmp_path / 'calibration.lock').exists()                    # never deleted, never aged out


def test_lock_is_not_reentrant_in_one_process(tmp_path):
    settings = tmp_path / 'settings.json'
    with locked(settings, timeout_s=2):
        with pytest.raises(LockTimeout):
            with locked(settings, timeout_s=0.3):
                pass


RECORDER = """
    import sys
    from videosuite import cli
    kit, first, last, tests = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(',')
    for round_no in range(first, last):
        for test in tests:
            outcome = 'plays' if round_no % 2 else 'silent'
            code = cli.main(['calibrate', 'record', '--kit', kit, '--test', test, '--player', 'builtin_usb',
                             '--outcome', outcome, '--note', f'{test}-{round_no}', '--json'])
            if code != 0:
                sys.exit(code)
"""


def test_two_real_processes_recording_different_tests_lose_no_answer(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file)
    extra = {'VIDEOSUITE_SETTINGS': str(env['settings']), 'VIDEOSUITE_CALIBRATION': str(env['store'])}
    a = run_py(RECORDER, kit_id, 0, 6, 'T01,T02,T03', env_extra=extra)
    b = run_py(RECORDER, kit_id, 0, 6, 'T04,T05,T06', env_extra=extra)
    outputs = [(p.communicate(timeout=120), p.returncode) for p in (a, b)]
    assert [code for _, code in outputs] == [0, 0], outputs
    data = load_store(env['store'])['data']
    kit = data['kits'][kit_id]
    assert {x['test'] for x in kit['answers']} == {'T01', 'T02', 'T03', 'T04', 'T05', 'T06'}
    assert {x['note'] for x in kit['answers']} == {f'{t}-5' for t in ('T01', 'T02', 'T03', 'T04', 'T05', 'T06')}
    assert len(kit['superseded']) == 6 * 5                              # every earlier answer is kept, none lost
    assert data['rev'] == 1 + 6 * 6                                     # one session + every record
    assert not [p for p in env['store'].parent.iterdir() if p.name.endswith('.tmp')]


# ---------------------------------------------------------------- CLI

def run_cli(capsys, *argv):
    code = cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_cli_session_record_status_round_trip(env, capsys):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    code, out, err = run_cli(capsys, 'calibrate', 'session', '--kit-file', str(kit_file), '--tv-software', 'TV-1.0',
                             '--audio-output', 'soundbar', '--usb-fs', 'exfat', '--json')
    assert code == 0, err
    doc = json.loads(out)
    assert doc['schema'] == 'videosuite-calibrate-session/1' and doc['tool_version']
    assert doc['kit_id'] == kit_id and doc['session']['tv_software'] == 'TV-1.0' and doc['session']['confirmed_at']

    code, out, err = run_cli(capsys, 'calibrate', 'record', '--kit', kit_id, '--test', 'T01', '--player', 'builtin_usb',
                             '--outcome', 'plays', '--note', 'ok', '--json')
    assert code == 0, err
    doc = json.loads(out)
    assert doc['schema'] == 'videosuite-calibrate-record/1'
    assert doc['answer']['match'] == 'matches' and doc['summary'] == {'done': 1, 'total': 8, 'matches': 1, 'differs': 0}

    code, out, err = run_cli(capsys, 'calibrate', 'status', '--json')
    assert code == 0, err
    doc = json.loads(out)
    assert doc['schema'] == 'videosuite-calibrate-status/1' and doc['recovery_required'] is False
    assert doc['kit']['id'] == kit_id and doc['session']['audio_output'] == 'soundbar'
    assert [a['test'] for a in doc['answers']] == ['T01']

    code, out, err = run_cli(capsys, 'calibrate', 'status', '--kit', kit_id)
    assert code == 0 and kit_id in out and '1/8' in out


def test_cli_record_without_session_and_bad_outcome_are_usage_errors(env, capsys):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    assert run_cli(capsys, 'calibrate', 'session', '--kit-file', str(kit_file), '--tv-software', 'V')[0] == 0
    code, out, err = run_cli(capsys, 'calibrate', 'record', '--kit', kit_id, '--test', 'T01', '--player', 'builtin_usb',
                             '--outcome', 'nonsense', '--json')
    assert code == 2 and 'outcome' in err and out == ''
    other = env['tmp'] / 'other.json'
    other.write_text('{}')
    assert run_cli(capsys, 'calibrate', 'status', '--kit', 'zzz')[0] == 2


def test_cli_record_without_session_message(env, capsys):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    set_session(env['store'], kit_file, tv_software='V', audio_output=None, usb_filesystem=None)
    data = load_store(env['store'])['data']
    data['kits'][kit_id]['sessions'] = []
    write_json_atomic(env['store'], data, keep_backup=False)
    code, out, err = run_cli(capsys, 'calibrate', 'record', '--kit', kit_id, '--test', 'T01', '--player', 'builtin_usb',
                             '--outcome', 'plays')
    assert code == 2 and 'session' in err


def test_cli_status_reports_recovery_required_and_never_writes(env, capsys):
    seed_store_with_tx(env, tx(pre=sha(b'a'), post=sha(b'b')))
    before = env['store'].read_bytes()
    code, out, err = run_cli(capsys, 'calibrate', 'status', '--json')
    assert code == 0 and json.loads(out)['recovery_required'] is True
    assert env['store'].read_bytes() == before and not env['settings'].exists() and not (env['settings'].parent / 'calibration.lock').exists()


def test_cli_mutation_recovers_a_committed_pending_tx_before_writing(env, capsys):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file)
    env['settings'].write_bytes(b'post state')
    data = load_store(env['store'])['data']
    data['applied'] = [tx(pre=sha(b'pre'), post=sha(b'post state'), kit=kit_id)]
    write_json_atomic(env['store'], data, keep_backup=False)
    code, out, err = run_cli(capsys, 'calibrate', 'record', '--kit', kit_id, '--test', 'T01', '--player', 'builtin_usb',
                             '--outcome', 'plays', '--json')
    assert code == 0, err
    assert applied_states(env) == ['committed']


def test_cli_mutation_refused_when_third_state_found(env, capsys):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file)
    env['settings'].write_bytes(b'hand edited')
    data = load_store(env['store'])['data']
    data['applied'] = [tx(pre=sha(b'pre'), post=sha(b'post'), kit=kit_id)]
    write_json_atomic(env['store'], data, keep_backup=False)
    before = env['store'].read_bytes()
    code, out, err = run_cli(capsys, 'calibrate', 'record', '--kit', kit_id, '--test', 'T01', '--player', 'builtin_usb',
                             '--outcome', 'plays')
    assert code == 1 and 'settings' in err
    assert env['store'].read_bytes() == before


def test_cli_damaged_store_message_and_untouched(env, capsys):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    env['store'].parent.mkdir(parents=True)
    env['store'].write_bytes(b'garbage')
    code, out, err = run_cli(capsys, 'calibrate', 'session', '--kit-file', str(kit_file), '--tv-software', 'V')
    assert code == 1 and 'damaged' in err
    assert run_cli(capsys, 'calibrate', 'status')[0] == 1
    assert env['store'].read_bytes() == b'garbage'


def test_cli_lock_timeout_is_a_clear_message(env, capsys, monkeypatch):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file)
    monkeypatch.setenv('VIDEOSUITE_LOCK_TIMEOUT_S', '0.5')
    holder = run_py(HOLDER, env['settings'], 30)
    try:
        wait_held(holder)
        code, out, err = run_cli(capsys, 'calibrate', 'record', '--kit', kit_id, '--test', 'T01', '--player', 'builtin_usb',
                                 '--outcome', 'plays')
        assert code == 1 and 'waited' in err
        assert run_cli(capsys, 'calibrate', 'status')[0] == 0           # read-only status never needs the lock
    finally:
        holder.kill()
        holder.wait()


def test_cli_session_kit_file_path_with_spaces_and_cyrillic(env, capsys):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'комплект & тест')
    code, out, err = run_cli(capsys, 'calibrate', 'session', '--kit-file', str(kit_file), '--tv-software', 'V', '--json')
    assert code == 0, err
    assert json.loads(out)['kit_id'] == kit_id


def test_store_never_uses_the_real_owner_files(env):
    assert str(calibration_path()).startswith(str(env['tmp']))


# ---------------------------------------------------------------- B3 fix F1: the whole document is validated on load

WRITTEN = {'device': 'sony_bravia_8_ii', 'player': 'builtin_usb', 'rule': 'containers.mkv',
           'value': ['ok', 'owner', 'n', 'owner_test'], 'reason': 'kit', 'owner_statement': True, 'kit': 'k',
           'applied_at': '2026-10-17T11:00:00+00:00', 'when': {}}


def valid_store(env):
    """A store with a session, a current answer, a superseded answer and a committed transaction; it loads cleanly."""
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    session(env, kit_file)
    record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='silent')
    record_answer(env['store'], kit=kit_id, test='T01', player='builtin_usb', outcome='plays')       # leaves a .bak
    data = load_store(env['store'])['data']
    data['applied'] = [dict(tx(state='committed', pre=sha(b'a'), post=sha(b'b'), kit=kit_id),
                            entries_written=[dict(WRITTEN, kit=kit_id)])]
    write_json_atomic(env['store'], data, keep_backup=False)
    assert load_store(env['store'])['damaged'] is False
    return kit_file, kit_id, data


def _kit(data):
    return next(iter(data['kits'].values()))


def _desc0(data):
    return _kit(data)['descriptor']['descriptors'][0]


MALFORMED = {
    'tx without settings_post': lambda d: d['applied'][0].pop('settings_post'),
    'tx without settings_pre': lambda d: d['applied'][0].pop('settings_pre'),
    'tx entries_written holds text': lambda d: d['applied'][0].update(entries_written=['not an entry']),
    'tx entries_replaced is not a list': lambda d: d['applied'][0].update(entries_replaced={'a': 1}),
    'tx without entries_replaced': lambda d: d['applied'][0].pop('entries_replaced'),
    'tx unknown kind': lambda d: d['applied'][0].update(kind='redo'),
    'tx without kind': lambda d: d['applied'][0].pop('kind'),
    'tx short digest': lambda d: d['applied'][0].update(settings_pre='abc'),
    'tx non-hex digest': lambda d: d['applied'][0].update(settings_post='g' * 64),
    'tx numeric digest': lambda d: d['applied'][0].update(settings_post=5),
    'tx without id': lambda d: d['applied'][0].pop('tx'),
    'tx empty id': lambda d: d['applied'][0].update(tx=''),
    'tx kit is a number': lambda d: d['applied'][0].update(kit=5),
    'two tx with one id': lambda d: d['applied'].append(copy.deepcopy(d['applied'][0])),
    'descriptor is a list': lambda d: _kit(d).update(descriptor=[]),
    'descriptor id is not the kit id': lambda d: _kit(d)['descriptor'].update(id='other'),
    'descriptor item is text': lambda d: _kit(d)['descriptor']['descriptors'].append('junk'),
    'descriptor item without outcomes': lambda d: _desc0(d).pop('outcomes'),
    'descriptor outcome without id': lambda d: _desc0(d)['outcomes'][0].pop('id'),
    'descriptor item without player': lambda d: _desc0(d).pop('player'),
    'descriptor prediction is text': lambda d: _desc0(d).update(prediction='plays'),
    'descriptor source is text': lambda d: _desc0(d).update(source='invented'),
    'descriptor verification is text': lambda d: _desc0(d)['source'].update(verification='verified'),
    'descriptor conditions is text': lambda d: _desc0(d).update(conditions='audio_output'),
    'descriptor class is a number': lambda d: _desc0(d).update({'class': 1}),
    'descriptor manual is text': lambda d: _desc0(d).update(manual='no'),
    'descriptor rule is a number': lambda d: _desc0(d).update(rule=7),
    'two descriptors for one test and player': lambda d: _kit(d)['descriptor']['descriptors'].append(copy.deepcopy(_desc0(d))),
    'sessions is an object': lambda d: _kit(d).update(sessions={}),
    'session is text': lambda d: _kit(d)['sessions'].append('junk'),
    'session without tv_software': lambda d: _kit(d)['sessions'][0].pop('tv_software'),
    'session unknown audio output': lambda d: _kit(d)['sessions'][0].update(audio_output='hifi'),
    'session unknown file system': lambda d: _kit(d)['sessions'][0].update(usb_filesystem='ext4'),
    'answer is text': lambda d: _kit(d)['answers'].append('junk'),
    'answer without conditions': lambda d: _kit(d)['answers'][0].pop('conditions'),
    'answer conditions is text': lambda d: _kit(d)['answers'][0].update(conditions='soundbar'),
    'answer unknown audio condition': lambda d: _kit(d)['answers'][0]['conditions'].update(audio_output='hifi'),
    'answer outcome is a number': lambda d: _kit(d)['answers'][0].update(outcome=5),
    'answer without test': lambda d: _kit(d)['answers'][0].pop('test'),
    'two current answers for one test': lambda d: _kit(d)['answers'].append(copy.deepcopy(_kit(d)['answers'][0])),
    'superseded answer is empty': lambda d: _kit(d)['superseded'].append({}),
    'superseded without note': lambda d: _kit(d)['superseded'][0].pop('note'),
    'kit without superseded': lambda d: _kit(d).pop('superseded'),
}


@pytest.mark.parametrize('case', sorted(MALFORMED))
def test_every_part_of_the_store_is_validated_on_load(env, case):
    valid_store(env)
    data = load_store(env['store'])['data']
    MALFORMED[case](data)
    write_json_atomic(env['store'], data, keep_backup=False)
    loaded = load_store(env['store'])
    assert loaded['damaged'] is True and loaded['loaded'] is False and loaded['errors'], case


def test_a_null_digest_means_no_settings_file_and_is_valid(env):
    valid_store(env)
    data = load_store(env['store'])['data']
    data['applied'][0]['settings_pre'] = None                       # the apply created a missing settings file
    write_json_atomic(env['store'], data, keep_backup=False)
    assert load_store(env['store'])['damaged'] is False


def _malformed_history(env):
    """The review's reproduction: a committed tx whose entries_written holds text and which has no settings_post."""
    kit_file, kit_id, data = valid_store(env)
    data['applied'][0]['entries_written'] = ['not an entry']
    del data['applied'][0]['settings_post']
    write_json_atomic(env['store'], data, keep_backup=False)
    bak = env['store'].with_name('calibration.json.bak')
    assert bak.exists()
    return kit_file, kit_id, env['store'].read_bytes(), bak.read_bytes()


def test_cli_record_refuses_a_malformed_history_and_touches_neither_store_nor_backup(env, capsys):
    kit_file, kit_id, store_bytes, bak_bytes = _malformed_history(env)
    code, out, err = run_cli(capsys, 'calibrate', 'record', '--kit', kit_id, '--test', 'T02', '--player', 'builtin_usb',
                             '--outcome', 'plays', '--json')
    assert code != 0 and out == '' and 'damaged' in err
    assert env['store'].read_bytes() == store_bytes
    assert env['store'].with_name('calibration.json.bak').read_bytes() == bak_bytes
    code, out, err = run_cli(capsys, 'calibrate', 'session', '--kit-file', str(kit_file), '--tv-software', 'V2')
    assert code != 0 and 'damaged' in err
    assert env['store'].read_bytes() == store_bytes
    assert env['store'].with_name('calibration.json.bak').read_bytes() == bak_bytes
    assert not env['settings'].exists()
    with pytest.raises(StoreDamaged):
        kit_status(env['store'])


def test_a_kit_file_the_store_could_not_load_back_is_refused_by_session(env):
    kit_file, kit_id = make_kit_file(env['tmp'] / 'kit')
    doc = json.loads(kit_file.read_text())
    doc['descriptors'][0]['prediction'] = 'plays'                   # would make the stored descriptor unreadable
    kit_file.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match='malformed'):
        session(env, kit_file)
    assert not env['store'].exists()


# ---------------------------------------------------------------- B3 fix round 3: COMPLETE descriptors (R11) everywhere

R11_KEYS = ('test', 'player', 'title', 'class', 'rule', 'instruction', 'question', 'outcomes', 'conditions', 'manual', 'file',
            'source', 'prediction')


def _break(key):
    return lambda d: d.pop(key)


DESCRIPTOR_BREAKS = {**{f'missing {k}': _break(k) for k in R11_KEYS},
    'outcome without text': lambda d: d['outcomes'][0].pop('text'),
    'outcome without value': lambda d: d['outcomes'][0].pop('value'),
    'outcome text is a number': lambda d: d['outcomes'][0].update(text=3),
    'outcomes is empty': lambda d: d.update(outcomes=[]),
    'conditions has an unknown token': lambda d: d.update(conditions=['tv_software']),
    'conditions holds a number': lambda d: d.update(conditions=[1]),
    'class is unknown': lambda d: d.update({'class': 'maybe'}),
    'title is null': lambda d: d.update(title=None),
    'instruction is a number': lambda d: d.update(instruction=1),
    'question is null': lambda d: d.update(question=None),
    'manual is null': lambda d: d.update(manual=None),
    'file is a number': lambda d: d.update(file=5),
    'source is null': lambda d: d.update(source=None),
    'source without kind': lambda d: d['source'].pop('kind'),
    'source without file': lambda d: d['source'].pop('file'),
    'source without verification': lambda d: d['source'].pop('verification'),
    'source kind is unknown': lambda d: d['source'].update(kind='download'),
    'prediction is null': lambda d: d.update(prediction=None),
    'prediction without outcome': lambda d: d['prediction'].pop('outcome'),
    'prediction without text': lambda d: d['prediction'].pop('text'),
    'prediction without evidence': lambda d: d['prediction'].pop('evidence'),
    'prediction evidence is a number': lambda d: d['prediction'].update(evidence=2),
}


@pytest.mark.parametrize('case', sorted(DESCRIPTOR_BREAKS))
def test_an_incomplete_stored_descriptor_makes_the_store_damaged(env, case):
    valid_store(env)
    data = load_store(env['store'])['data']
    DESCRIPTOR_BREAKS[case](_desc0(data))
    write_json_atomic(env['store'], data, keep_backup=False)
    loaded = load_store(env['store'])
    assert loaded['damaged'] is True and loaded['errors'], case


@pytest.mark.parametrize('case', sorted(DESCRIPTOR_BREAKS))
def test_an_incomplete_kit_file_descriptor_is_refused_by_session(env, case):
    kit_file, _ = make_kit_file(env['tmp'] / 'kit')
    doc = json.loads(kit_file.read_text())
    DESCRIPTOR_BREAKS[case](doc['descriptors'][0])
    kit_file.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        session(env, kit_file)
    assert not env['store'].exists()


def test_complete_descriptors_with_null_rule_file_and_verification_are_valid(env):
    kit_file, _ = make_kit_file(env['tmp'] / 'kit')                  # T16 is manual: file null, verification null
    doc = json.loads(kit_file.read_text())
    doc['descriptors'][0].update(rule=None, conditions=[])
    doc['descriptors'][0]['prediction'].update(outcome=None)
    kit_file.write_text(json.dumps(doc))
    session(env, kit_file)
    assert load_store(env['store'])['damaged'] is False


def test_cli_record_refuses_a_descriptor_without_conditions_and_touches_nothing(env, capsys):
    kit_file, kit_id, data = valid_store(env)
    del _desc0(data)['conditions']
    write_json_atomic(env['store'], data, keep_backup=False)
    store_bytes, bak = env['store'].read_bytes(), env['store'].with_name('calibration.json.bak')
    bak_bytes = bak.read_bytes()
    assert load_store(env['store'])['damaged'] is True
    code, out, err = run_cli(capsys, 'calibrate', 'record', '--kit', kit_id, '--test', 'T02', '--player', 'builtin_usb',
                             '--outcome', 'plays')
    assert code != 0 and 'damaged' in err
    assert env['store'].read_bytes() == store_bytes and bak.read_bytes() == bak_bytes and not env['settings'].exists()
