"""Calibration planning and publication use fake media only."""
import copy
import hashlib
import json
import re
import threading
from pathlib import Path

import pytest
from vs_helpers import make_record

from videosuite import cli
from videosuite.device_profile import load_profiles
from videosuite.calibration.catalogue import load_catalogue
from videosuite.calibration import kit


def planned():
    return kit.plan_kit(load_catalogue(), load_profiles(), [], [])


@pytest.fixture(autouse=True)
def fake_tool_availability(monkeypatch):
    monkeypatch.setattr(kit.shutil, 'which', lambda tool: tool)


def small_plan():
    plan = planned()
    plan['tests'] = [t for t in plan['tests'] if t['test'] in ('T07', 'T16')]
    return plan


def fake(path):
    path.write_bytes(b'verified fake media')
    return path


@pytest.mark.parametrize('tid,kind,codec,rule', [
    ('T10', 'audio', 'dts', 'audio.dts_hd'),
    ('T11', 'subtitle', 'hdmv_pgs_subtitle', 'subtitles.hdmv_pgs_subtitle'),
])
def test_mixed_tracks_freeze_selected_stream_and_instruction(tmp_path, monkeypatch, tid, kind, codec, rule):
    from videosuite.calibration import store
    source = tmp_path / 'source' / 'mixed.mkv'
    source.parent.mkdir()
    source.write_bytes(b'synthetic source')
    record = make_record(str(source), audio=[('dts', 6, 'DTS', False, 'none'),
        ('dts', 8, 'DTS-HD MA', True, 'none', 'hin')],
        subtitles=['subrip', ('hdmv_pgs_subtitle', 'hin')])
    record['container']['overall_bitrate_kbps'] = 100
    tracks = record['audio' if kind == 'audio' else 'subtitles']
    tracks[1]['title'] = 'Selected test track'
    profiles = load_profiles()
    builtin = next(p for p in profiles['sony_bravia_8_ii']['players'] if p['id'] == 'builtin_usb')
    section, key = rule.split('.')
    field, value, outcome = ('mode', 'core_only', 'core_only') if tid == 'T10' else ('mode', 'unsupported', 'unsupported')
    builtin[section][key].update({field: value})
    plan = kit.plan_kit(load_catalogue(), profiles, [record], ['builtin_usb'])
    row = next(t for t in plan['tests'] if t['test'] == tid)
    assert row['source']['status'] == 'ready'
    built = kit.build_kit(dict(plan, tests=[row]), tmp_path / 'out', builders={},
        cutters={tid: fake}, disk_free=lambda _: 10**12, log=lambda _: None)
    descriptor = built['descriptors'][0]
    assert descriptor['rule'] == rule
    assert descriptor['prediction']['outcome'] == outcome
    selected = descriptor['source']['stream']
    assert selected == {'kind': kind, 'index': tracks[1]['index'], 'ordinal': 2,
        'codec': codec, 'profile': tracks[1].get('profile'), 'language': 'hin',
        'title': 'Selected test track'}
    instruction = descriptor['instruction']
    for text in (f'{kind} track 2', 'hin', 'Selected test track', codec,
                 'cannot select this track', 'Not sure'):
        assert text in instruction
    assert instruction == row['instruction']
    if tid == 'T10':
        assert 'DTS-HD MA' in instruction
    monkeypatch.setenv('VIDEOSUITE_SETTINGS', str(tmp_path / 'state' / 'settings.json'))
    state = tmp_path / 'state' / 'calibration.json'
    store.set_session(state, Path(built['descriptor_path']), tv_software='TV-1',
        audio_output='tv_speakers', usb_filesystem='exfat')
    frozen = store.kit_status(state, built['kit_id'])['kit']['descriptors'][0]
    assert frozen['source']['stream'] == selected
    assert frozen['instruction'] == instruction
    store.write_json_atomic(tmp_path / 'state' / 'settings.json',
        {'schema': 'videosuite-settings/1', 'devices': {
            'sony_bravia_8_ii': {'audio_output': 'tv_speakers', 'usb_filesystem': 'exfat'}}}, keep_backup=False)
    store.record_answer(state, kit=built['kit_id'], test=tid, player='builtin_usb',
                        outcome='sound' if tid == 'T10' else 'supported')
    from videosuite.calibration.apply import apply_changes, preview_apply
    from videosuite import settings
    settings_path = tmp_path / 'state' / 'settings.json'
    raw = settings_path.read_bytes()
    conditions = settings.effective_conditions(settings.load_settings(settings_path), profiles)
    preview = preview_apply(store.load_store(state), load_catalogue(), profiles, raw,
                            conditions, built['kit_id'])
    result = apply_changes(settings_path, state, load_catalogue(), profiles, built['kit_id'],
                           revision=preview['revision'])
    assert result['applied'] is True
    entry = json.loads(settings_path.read_text('utf-8'))['rule_overrides'][0]
    assert entry['rule'] == rule and entry['value'][0] == ('decode' if tid == 'T10' else 'supported')


def test_t10_does_not_bind_an_mp4_source_to_the_plain_mkv_rule(tmp_path):
    source = tmp_path / 'mixed.mp4'
    source.write_bytes(b'synthetic source')
    record = make_record(str(source), container='mp4',
        audio=[('dts', 8, 'DTS-HD MA', True, 'none')])
    record['container']['overall_bitrate_kbps'] = 100
    row = next(t for t in kit.plan_kit(load_catalogue(), load_profiles(), [record], [])['tests']
               if t['test'] == 'T10')
    assert row['source']['status'] == 'needs_real_file'


def build(plan, out, **kwargs):
    return kit.build_kit(plan, out, builders={'av1': fake}, cutters={},
                         disk_free=lambda p: 10**12, log=lambda s: None, **kwargs)


def test_names_are_bounded_ascii_and_extensions_closed():
    assert re.fullmatch(r'[A-Za-z0-9_-]{1,50}', kit.safe_stem('T07', '../Фильм & %' * 30))
    assert kit.kit_filename('T07', 'builtin_usb', 'AV1', '.mkv').endswith('.mkv')
    with pytest.raises(ValueError):
        kit.kit_filename('T07', '../x', 'test', '.exe')


def test_plan_contract_manual_missing_and_normalized_players():
    plan = planned()
    assert set(plan) == {'catalogue_version', 'players', 'tests'}
    tests = {t['test']: t for t in plan['tests']}
    assert tests['T01']['source']['status'] == 'needs_real_file'
    assert tests['T06']['class'] == 'informational'
    assert tests['T16']['manual'] and tests['T16']['source']['file'] is None
    assert all('builtin_usb' in t['players'] for t in plan['tests'])
    profiles = load_profiles()
    profile = profiles['sony_bravia_8_ii']
    builtin = next(p for p in profile['players'] if p['id'] == 'builtin_usb')
    for player in profile['players']:
        if player['id'] != 'builtin_usb':
            player['video_codecs']['av1'] = dict(builtin['video_codecs']['av1'], conf='owner')
    plan = kit.plan_kit(load_catalogue(), profiles, [], ['kodi', 'just_player'])
    assert next(t for t in plan['tests'] if t['test'] == 'T07')['players'] == ['builtin_usb']


@pytest.mark.parametrize('extension', ['.mkv', '.ts'])
def test_t06_requires_same_run_deep_verification(tmp_path, extension):
    src = tmp_path / 'source' / ('Фильм & %' + extension)
    src.parent.mkdir()
    src.write_bytes(b'x')
    record = {'source': {'path': str(src)}, 'container': {'size_bytes': 1000,
              'duration_s': 100, 'overall_bitrate_kbps': 100},
              'hdr': {'dolby_vision': {'status': 'ok', 'profile': 7, 'el_type': 'MEL'}}}
    for deep in (False, True):
        plan = kit.plan_kit(load_catalogue(), load_profiles(), [record], [], deep_dv=deep)
        test = next(t for t in plan['tests'] if t['test'] == 'T06')
        assert test['class'] == ('decisive' if deep else 'informational')
        if deep:
            result = kit.build_kit(dict(plan, tests=[test]), tmp_path / 'output',
                builders={}, cutters={'T06': fake}, disk_free=lambda p: 10**12, log=lambda s: None)
            assert all(d['rule'] == 'hdr_map.dv_p7_mel' for d in result['descriptors'])


def test_build_descriptors_frozen_hashes_and_manual(tmp_path):
    plan = small_plan()
    frozen = copy.deepcopy(plan['tests'][0]['prediction'])
    result = build(plan, tmp_path / 'out')
    doc = json.loads(Path(result['descriptor_path']).read_text('utf-8'))
    assert re.fullmatch(r'[0-9a-f]{12}-[0-9a-f]{64}', result['kit_id'])
    assert doc['descriptors'] == result['descriptors']
    for desc in doc['descriptors']:
        assert set(desc) == {'test', 'player', 'title', 'class', 'rule', 'instruction',
            'question', 'outcomes', 'conditions', 'manual', 'file', 'source', 'prediction'}
        if desc['manual']:
            assert desc['file'] is None
        else:
            assert desc['prediction'] == frozen[desc['player']]
            digest = hashlib.sha256((tmp_path / 'out' / desc['file']).read_bytes()).hexdigest()
            assert desc['source']['verification']['sha256'] == digest
    assert result['total_bytes'] > 0
    with pytest.raises(ValueError, match='exists'):
        build(plan, tmp_path / 'out')


@pytest.mark.parametrize('target', ['repo', 'package', 'ancestor', 'source', 'inside'])
def test_unsafe_output(tmp_path, target):
    repo = tmp_path / 'repo'
    (repo / 'videosuite').mkdir(parents=True)
    (repo / 'videosuite' / '__init__.py').write_text('')
    source = tmp_path / 'media' / 'movie.mkv'
    source.parent.mkdir()
    source.write_bytes(b'x')
    plan = small_plan()
    plan['tests'][0]['source']['file'] = str(source)
    out = {'repo': repo, 'package': repo / 'videosuite', 'ancestor': tmp_path,
           'source': source.parent, 'inside': source.parent / 'kit'}[target]
    with pytest.raises(ValueError, match='[Uu]nsafe'):
        build(plan, out)


def test_space_checked_and_failures_unavailable(tmp_path):
    with pytest.raises(ValueError, match='space'):
        kit.build_kit(small_plan(), tmp_path / 'out', builders={}, cutters={}, disk_free=lambda p: 0)
    result = kit.build_kit(small_plan(), tmp_path / 'out2', builders={}, cutters={}, disk_free=lambda p: 10**12)
    assert result['unavailable'][0]['test'] == 'T07'
    assert all(d['manual'] for d in result['descriptors'])


def test_abandoned_recovery_only_matching_journal_names(tmp_path):
    out = tmp_path / 'out'
    stage = out / '.staging-deadbeef0000'
    stage.mkdir(parents=True)
    for name, value in [('old.mkv', b'old'), ('changed.mkv', b'changed'), ('keep.mkv', b'keep')]:
        (out / name).write_bytes(value)
    (stage / 'journal.json').write_text(json.dumps({'published': [
        {'name': 'old.mkv', 'sha256': hashlib.sha256(b'old').hexdigest()},
        {'name': 'changed.mkv', 'sha256': hashlib.sha256(b'original').hexdigest()}]}))
    build(small_plan(), out)
    assert not (out / 'old.mkv').exists()
    assert (out / 'changed.mkv').read_bytes() == b'changed'
    assert (out / 'keep.mkv').exists()
    assert not stage.exists()


def test_lock_serializes_threads_and_active_stage_untouched(tmp_path):
    out = tmp_path / 'out'
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    errors = []
    def slow(path):
        entered.set()
        assert release.wait(5)
        return fake(path)
    def first():
        try:
            kit.build_kit(small_plan(), out, builders={'av1': slow}, cutters={}, disk_free=lambda p: 10**12, log=lambda s: None)
        except BaseException as exc:
            errors.append(exc)
    def second():
        try:
            build(small_plan(), out)
        except ValueError:
            pass
        finally:
            finished.set()
    a = threading.Thread(target=first)
    a.start()
    assert entered.wait(5)
    stages = list(out.glob('.staging-*'))
    b = threading.Thread(target=second)
    b.start()
    assert not finished.wait(.2)
    assert all(s.exists() for s in stages)
    release.set()
    a.join(5)
    b.join(5)
    assert not errors and finished.is_set()


def test_cli_optional_paths_json_and_yes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('VIDEOSUITE_SETTINGS', str(tmp_path / 'settings.json'))
    assert cli.main(['calibrate', 'plan', '--json']) == cli.EXIT_OK
    assert json.loads(capsys.readouterr().out)['schema'] == 'videosuite-calibrate-plan/1'
    assert cli.main(['calibrate', 'build', '--out', str(tmp_path / 'out'), '--tests', 'T07', '--json']) == cli.EXIT_USAGE
    captured = capsys.readouterr()
    assert 'bytes' in captured.err and '--yes' in captured.err
    assert not (tmp_path / 'out').exists()


def test_publication_race_preserves_foreign_identical_bytes(tmp_path, monkeypatch):
    original = kit._publish
    raced = []
    def race(src, dst):
        if Path(dst).suffix == '.mkv':
            Path(dst).write_bytes(Path(src).read_bytes())
            raced.append(Path(dst))
        return original(src, dst)
    monkeypatch.setattr(kit, '_publish', race)
    with pytest.raises(FileExistsError):
        build(small_plan(), tmp_path / 'out')
    assert raced[0].read_bytes() == b'verified fake media'


def test_publication_order_and_keyboard_interrupt_cleanup(tmp_path, monkeypatch):
    original = kit._publish
    published = []
    def link(src, dst):
        published.append(Path(dst).name)
        return original(src, dst)
    monkeypatch.setattr(kit, '_publish', link)
    build(small_plan(), tmp_path / 'complete')
    assert published[-1] == 'kit.json'
    def interrupt(src, dst):
        if Path(dst).name == 'kit.json':
            raise KeyboardInterrupt()
        return original(src, dst)
    monkeypatch.setattr(kit, '_publish', interrupt)
    with pytest.raises(KeyboardInterrupt):
        build(small_plan(), tmp_path / 'interrupted')
    assert [p.name for p in (tmp_path / 'interrupted').iterdir()] == ['.build.lock']


def test_cli_build_contract_and_missing_sources(tmp_path, monkeypatch, capsys):
    from videosuite.calibration import commands
    monkeypatch.setenv('VIDEOSUITE_SETTINGS', str(tmp_path / 'settings.json'))
    monkeypatch.setattr(commands, 'build_clip', lambda recipe, path, **kw: fake(path))
    assert cli.main(['calibrate', 'build', str(tmp_path / 'offline.mkv'), '--out',
        str(tmp_path / 'out'), '--tests', 'T07,T16', '--yes', '--json', '--no-cache']) == cli.EXIT_OK
    captured = capsys.readouterr()
    doc = json.loads(captured.out)
    assert doc['schema'] == 'videosuite-calibrate-build/1'
    assert set(doc) == {'schema', 'tool_version', 'kit_id', 'out', 'descriptor_path',
                        'total_bytes', 'descriptors', 'unavailable'}
    assert '[1/1] T07 av1: writing' in captured.err
    assert 'not found:' in captured.err


def test_reparse_ancestor_and_folder_policy(tmp_path, monkeypatch):
    original = kit._linked
    ancestor = tmp_path / 'junction'
    monkeypatch.setattr(kit, '_linked', lambda p: p == ancestor or original(p))
    with pytest.raises(ValueError, match='junction'):
        build(small_plan(), ancestor / 'out')
    for name in ('kit & other', 'kit%other'):
        with pytest.raises(ValueError, match='Unsafe'):
            build(small_plan(), tmp_path / name)


def test_cli_exit_codes(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('VIDEOSUITE_SETTINGS', str(tmp_path / 'settings.json'))
    assert cli.main(['calibrate', 'plan', '--player', 'not_a_player']) == cli.EXIT_USAGE
    source = tmp_path / 'fake.mkv'
    source.write_bytes(b'x')
    monkeypatch.setattr(cli, '_ffprobe_available', lambda: False)
    assert cli.main(['calibrate', 'plan', str(source)]) == cli.EXIT_NO_FFPROBE


def test_source_selection_prefers_online_over_smaller_offline(tmp_path):
    online = tmp_path / 'source.mkv'
    online.write_bytes(b'x')
    base = {'container': {'size_bytes': 200, 'duration_s': 100, 'overall_bitrate_kbps': 100},
            'audio': [{'codec': 'eac3', 'object_audio': 'atmos', 'default': True}]}
    available = dict(base, source={'path': str(online)})
    offline = copy.deepcopy(available)
    offline['source']['path'] = str(tmp_path / 'offline.mkv')
    offline['container']['size_bytes'] = 100
    plan = kit.plan_kit(load_catalogue(), load_profiles(), [offline, available], [])
    test = next(t for t in plan['tests'] if t['test'] == 'T01')
    assert test['source']['file'] == str(online)
    assert test['source']['status'] == 'ready'


def test_missing_tools_are_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(kit.shutil, 'which', lambda tool: None)
    assert next(t for t in planned()['tests'] if t['test'] == 'T07')['source']['status'] == 'unavailable'


def test_crash_between_publication_and_journal_commit(tmp_path):
    out = tmp_path / 'out'
    stage = out / '.staging-001122334455'
    stage.mkdir(parents=True)
    name = 'T07_all_AV1_picture.mkv'
    source = stage / name
    source.write_bytes(b'partial')
    kit._publish(source, out / name)
    (stage / 'journal.json').write_text(json.dumps({'published': [{'name': name,
        'sha256': hashlib.sha256(b'partial').hexdigest(), 'linked': False,
        'method': 'rename' if kit.os.name == 'nt' else 'link'}]}))
    result = build(small_plan(), out)
    assert result['kit_id'] and not stage.exists()
    assert (out / name).read_bytes() == b'verified fake media'


def test_output_containing_unrelated_repository_is_refused(tmp_path):
    out = tmp_path / 'out'
    package = out / 'nested' / 'repo' / 'videosuite'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('')
    with pytest.raises(ValueError, match='Unsafe'):
        build(small_plan(), out)


def test_unrelated_staging_folder_is_preserved(tmp_path):
    out = tmp_path / 'out'
    unrelated = out / '.staging-owner-not-a-build'
    unrelated.mkdir(parents=True)
    (unrelated / 'notes.txt').write_text('owner notes')
    build(small_plan(), out)
    assert (unrelated / 'notes.txt').read_text() == 'owner notes'


def excerpt_plan(tmp_path):
    source = tmp_path / 'input' / 'source.mkv'
    source.parent.mkdir()
    source.write_bytes(b'fake')
    rec = {'source': {'path': str(source)},
           'container': {'size_bytes': 1000, 'duration_s': 100, 'overall_bitrate_kbps': 100},
           'audio': [{'codec': 'eac3', 'object_audio': 'atmos', 'default': True}]}
    plan = kit.plan_kit(load_catalogue(), load_profiles(), [rec], [])
    plan['tests'] = [t for t in plan['tests'] if t['test'] in ('T01', 'T07')]
    return plan


@pytest.mark.parametrize('fits', [True, False])
def test_space_reservation_consistent_before_and_during_build(tmp_path, fits):
    plan = excerpt_plan(tmp_path)
    plan['tests'].reverse()  # Invented work must not precede a predictable excerpt-space refusal.
    # Full reservations plus two copies of the largest file for cutting/DV verification.
    caps = [kit.MAX_EXCERPT_BYTES, 32 * 2**20]
    required = 1.1 * sum(caps) + 2 * max(caps)
    free = required if fits else required - 1
    made = []
    def produce(path):
        nonlocal free
        made.append(path)
        fake(path)
        free -= path.stat().st_size
        return path
    kwargs = dict(builders={'av1': produce}, cutters={'T01': produce},
                  disk_free=lambda _: free, log=lambda _: None)
    if fits:
        result = kit.build_kit(plan, tmp_path / 'out', **kwargs)
        assert len(made) == 2 and not result['unavailable']
    else:
        with pytest.raises(ValueError, match='space'):
            kit.build_kit(plan, tmp_path / 'out', **kwargs)
        assert made == []


@pytest.mark.parametrize('failure', ['cleanup', 'kill', 'publication'])
def test_complete_kit_survives_cleanup_and_retry(tmp_path, monkeypatch, failure):
    out = tmp_path / 'out'
    remove, publish, recover = kit.shutil.rmtree, kit._publish, kit._recover
    def interrupted_remove(path, *a, **kw):
        journal = json.loads((path / 'journal.json').read_text())
        assert journal['state'] == 'committed'
        if failure == 'kill':
            raise KeyboardInterrupt()
        raise OSError('indexer holds journal')
    def interrupted_publish(source, destination):
        publish(source, destination)
        if destination.name == 'kit.json':
            raise KeyboardInterrupt()
    if failure == 'publication':
        monkeypatch.setattr(kit, '_publish', interrupted_publish)
        # Simulate a force kill, which cannot run the exception cleanup path.
        monkeypatch.setattr(kit, '_recover', lambda *a: None)
    else:
        monkeypatch.setattr(kit.shutil, 'rmtree', interrupted_remove)
    if failure == 'cleanup':
        assert build(small_plan(), out)['kit_id']
    else:
        with pytest.raises(KeyboardInterrupt):
            build(small_plan(), out)
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file() and p.name != '.build.lock'}
    assert 'kit.json' in before
    monkeypatch.setattr(kit.shutil, 'rmtree', remove)
    monkeypatch.setattr(kit, '_publish', publish)
    monkeypatch.setattr(kit, '_recover', recover)
    with pytest.raises(ValueError, match='exists'):
        build(small_plan(), out)
    assert all((out / name).read_bytes() == content for name, content in before.items())
    assert not list(out.glob('.staging-*'))


@pytest.mark.parametrize('tool', ['ffmpeg', 'ffprobe', 'dovi_tool'])
def test_plan_missing_excerpt_tools(tmp_path, monkeypatch, tool):
    plan = excerpt_plan(tmp_path)
    rec = plan['tests'][0].details['record']
    rec['hdr'] = {'dolby_vision': {'status': 'ok', 'profile': 7, 'el_type': 'FEL'}}
    monkeypatch.setattr(kit.shutil, 'which', lambda name: None if name == tool else name)
    rows = kit.plan_kit(load_catalogue(), load_profiles(), [rec], [], deep_dv=True)['tests']
    test = next(t for t in rows if t['test'] == ('T06' if tool == 'dovi_tool' else 'T01'))
    assert test['source']['status'] == 'unavailable'
    assert tool in test['source']['reason']
    invented = next(t for t in rows if t['test'] == 'T04')['source']
    assert invented['status'] == 'unavailable' and tool in invented['reason']


def test_r12_different_prediction_includes_player():
    profiles = load_profiles()
    players = profiles['sony_bravia_8_ii']['players']
    builtin = next(p for p in players if p['id'] == 'builtin_usb')
    kodi = next(p for p in players if p['id'] == 'kodi')
    kodi['video_codecs']['av1'] = dict(builtin['video_codecs']['av1'], status='unsupported')
    builtin['video_codecs']['av1']['status'] = 'ok'
    test = next(t for t in kit.plan_kit(load_catalogue(), profiles, [], [])['tests'] if t['test'] == 'T07')
    assert 'kodi' in test['players']


def test_kit_rejects_oversize(tmp_path):
    plan = small_plan()
    plan['tests'][0]['source']['est_bytes'] = 4
    result = build(plan, tmp_path / 'out')
    assert result['unavailable'][0]['test'] == 'T07'
    assert all(d['manual'] for d in result['descriptors'])
    assert not list((tmp_path / 'out').glob('*.mkv'))


@pytest.mark.parametrize('interrupt', ['keyboard', 'sigterm'])
def test_builder_interruption_cleans_partial_output(tmp_path, interrupt):
    import signal
    old = signal.getsignal(signal.SIGTERM)
    def interrupted(path):
        path.write_bytes(b'partial')
        if interrupt == 'sigterm':
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        raise KeyboardInterrupt()
    out = tmp_path / 'out'
    with pytest.raises(KeyboardInterrupt):
        kit.build_kit(small_plan(), out, builders={'av1': interrupted}, cutters={},
                      disk_free=lambda _: 10**12, log=lambda _: None)
    assert [p.name for p in out.iterdir()] == ['.build.lock']
    assert signal.getsignal(signal.SIGTERM) == old


def test_published_digest_must_match_descriptor(tmp_path, monkeypatch):
    publish = kit._publish
    def changed(source, destination):
        publish(source, destination)
        if destination.suffix == '.mkv':
            destination.write_bytes(b'changed during publication')
    monkeypatch.setattr(kit, '_publish', changed)
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='hash|digest|SHA'):
        build(small_plan(), out)
    assert [p.name for p in out.iterdir()] == ['.build.lock']


def test_cli_whitespace_all_and_disk_error(tmp_path, monkeypatch, capsys):
    from videosuite.calibration import commands
    monkeypatch.setenv('VIDEOSUITE_SETTINGS', str(tmp_path / 'settings.json'))
    monkeypatch.setattr(commands, 'build_clip', lambda recipe, path, **kw: fake(path))
    argv = ['calibrate', 'build', '--out', str(tmp_path / 'out'), '--tests', 'T07, T16',
            '--player', 'all', '--yes', '--json']
    assert cli.main(argv) == cli.EXIT_OK
    assert {d['test'] for d in json.loads(capsys.readouterr().out)['descriptors']} == {'T07', 'T16'}
    def full(*a, **kw):
        raise OSError('disk full')
    monkeypatch.setattr(commands, 'build_kit', full)
    assert cli.main(argv) == cli.EXIT_FAILED
    assert 'disk full' in capsys.readouterr().err


def test_calibration_import_failure_keeps_other_commands(tmp_path, monkeypatch, capsys):
    import builtins
    real_import = builtins.__import__
    def missing(name, *a, **kw):
        if name.startswith('videosuite.calibration'):
            raise ImportError('missing calibration package')
        return real_import(name, *a, **kw)
    monkeypatch.setenv('VIDEOSUITE_SETTINGS', str(tmp_path / 'settings.json'))
    monkeypatch.setattr(builtins, '__import__', missing)
    assert cli.main(['devices', '--json']) == cli.EXIT_OK
    capsys.readouterr()
    assert cli.main(['calibrate', 'plan', '--json']) == cli.EXIT_FAILED
    assert 'calibration' in capsys.readouterr().err.lower()
