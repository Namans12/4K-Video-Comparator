"""Real CLI emitters with stable virtual input identities for U4 reuse."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from videosuite import cli
from videosuite.record import new_record, record_id

PATHS = [f"C:\\plan4b-fixture-inputs\\{n}.mkv" for n in "ABC"]
STATS = {p: SimpleNamespace(st_size=(i + 1) * 4096, st_mtime_ns=1700000000000000000 + i)
         for i, p in enumerate(PATHS)}


def fixed_records(mutate=False):
    from videosuite.facts import record_from_probe
    records = []
    for i, p in enumerate(PATHS):
        st = STATS[p]
        r = record_from_probe(p, {'format_name': 'matroska', 'duration': 120.,
                              'video': [{'codec': 'h264', 'width': 1920, 'height': 1080,
                                         'bitrate_kbps': 10000.,
                                         'color_transfer': 'smpte2084' if mutate and i == 0 else 'bt709'}]},
                              size_bytes=st.st_size, mtime_ns=st.st_mtime_ns)
        records.append(r)
    return records


def emit_documents(root, mutate=False):
    """Patch only facts/stat and pair work; never normalize identity/digest fields."""
    from unittest.mock import patch
    original_stat = os.stat
    def stat(path, *a, **kw):
        key = str(path)
        if key.startswith('C:\\plan4b-fixture-inputs'):
            if key not in STATS:
                raise AssertionError('unmapped virtual input')
            return STATS[key]
        return original_stat(path, *a, **kw)
    records = fixed_records(mutate)
    table = {r['source']['path']: r for r in records}
    documents = {}
    def runner(argv, **kw):
        a, b = argv[2:4]
        report = {'video1': {'filename': Path(a).name}, 'video2': {'filename': Path(b).name},
                  'comparison': {'winner': 'video1', 'classification': 'DIFFERENT',
                                 'video1_score': 80., 'video2_score': 70., 'decision_stage': 'metrics'}}
        target = Path(argv[argv.index('--output-json') + 1])
        target.write_text(json.dumps(report, sort_keys=True), encoding='utf-8')
        return SimpleNamespace(returncode=0)
    with patch('os.stat', stat), patch.object(cli, '_records', lambda paths, build, *a: [build(p) for p in paths]), patch('videosuite.pixel.time.time', return_value=1700000000.):
        for name, flags in [('plan', ['--plan']), ('compare', [])]:
            stream = io.StringIO()
            with contextlib.redirect_stdout(stream):
                rc = cli.main(['compare', *PATHS, '--all-candidates', '--results', 'overall', '--out', str(root / 'reports'), '--json', *flags],
                              build_fn=lambda p: copy.deepcopy(table[p]), runner=runner)
            assert rc == 0
            documents[name] = json.loads(stream.getvalue())
            if name == 'plan':
                assert not (root / 'reports').exists()
    # Only physical report paths may be normalized after emission.
    for pair_doc in documents['compare']['pairs']:
        pair_doc['report'] = pair_doc['report'].replace(str(root), '<SCRATCH>')
    return documents


def test_plan_is_read_only_and_uses_suite_estimate(tmp_path, monkeypatch, capsys):
    # Use actual CLI planning, with its requested output/cache locations under observation.
    paths = []
    for name in 'ABC':
        path = tmp_path / (name + '.mkv')
        path.write_bytes(b'x')
        paths.append(str(path))
    def build(path):
        st = os.stat(path)
        return new_record(path, st.st_size, st.st_mtime_ns)
    assert cli.main(['compare', *paths, '--plan', '--all-candidates', '--results', 'overall',
                     '--out', str(tmp_path / 'out'), '--cache-dir', str(tmp_path / 'cache'), '--json'],
                    build_fn=build) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc['estimate'] == {'pairs': 3, 'minutes': 45}
    assert len(doc['pairs']) == 3
    assert not (tmp_path / 'out').exists() and not (tmp_path / 'cache').exists()


def test_overall_compare_never_loads_profiles_playback_or_fusion(tmp_path, monkeypatch):
    def forbidden(*a, **kw):
        pytest.fail('Overall consulted a device or shortlist')
    for name in ('_profiles_and_settings', '_evaluate_all', 'fuse', 'shortlist'):
        monkeypatch.setattr(cli, name, forbidden)
    monkeypatch.setattr(cli, 'load_profiles', forbidden)
    monkeypatch.setattr(cli.suite_settings, 'load_settings', forbidden)
    monkeypatch.setattr('videosuite.comparison_plan.load_run_targets', forbidden)
    assert emit_documents(tmp_path)['compare']['coverage']['completed_pairs'] == 3


@pytest.mark.parametrize('flags', [['--mode=fast'], ['--mode', 'fast']])
def test_all_candidates_rejects_explicit_nonaccurate_mode_before_work(tmp_path, monkeypatch, capsys, flags):
    monkeypatch.setattr(cli, '_records', lambda *a, **k: pytest.fail('invalid mode started facts'))
    assert cli.main(['compare', *PATHS, '--all-candidates', *flags,
                     '--out', str(tmp_path / 'out')], build_fn=lambda p: None) == 2
    assert 'accurate' in capsys.readouterr().err
    assert not (tmp_path / 'out').exists()


def test_full_all_candidates_keeps_unplayable_verification_flagged_and_equal_size_files(tmp_path, monkeypatch, capsys):
    paths = []
    table = {}
    for name in 'ABC':
        p = tmp_path / (name + '.mkv')
        p.write_bytes(b'x')
        paths.append(str(p))
        st = p.stat()
        r = new_record(str(p), st.st_size, st.st_mtime_ns)
        r['container']['duration_s'] = 120.
        r['verification']['vetoes'] = ['synthetic warning']
        table[str(p)] = r
    monkeypatch.setattr(cli, 'apply_verification', lambda r: r)
    monkeypatch.setattr(cli, '_evaluate_all', lambda *a: {r['id']: {'tv': {'verdict': 'WONT_PLAY'}} for r in table.values()})
    schedule = []
    monkeypatch.setattr(cli, 'run_pair', lambda a, b, *args, **kw: schedule.append((a, b)) or Path('fake.json'))
    assert cli.main(['compare', *paths, '--all-candidates', '--out', str(tmp_path / 'out'), '--json'], build_fn=table.__getitem__) == 0
    doc = json.loads(capsys.readouterr().out)
    assert len(schedule) == 3
    assert len(doc['candidates']) == 3 and not doc['dropped']
    assert all(r['verification']['vetoes'] for r in doc['records'])


def test_emitter_generations_have_stable_record_ids_and_digest(tmp_path):
    from videosuite.record_snapshot import make_record_snapshot
    a = emit_documents(tmp_path / 'first')
    b = emit_documents(tmp_path / 'second')
    assert a == b
    for p, r in zip(PATHS, a['plan']['records']):
        assert r['id'] == record_id(p, STATS[p].st_size, STATS[p].st_mtime_ns)
    assert a['plan']['records_digest'] == make_record_snapshot(a['plan']['records'], a['plan']['candidates'])['records_digest']


def test_emitter_semantic_mutation_is_fixture_drift(tmp_path):
    a = emit_documents(tmp_path / 'first')
    b = emit_documents(tmp_path / 'second', mutate=True)
    assert a != b
    assert a['plan']['records_digest'] != b['plan']['records_digest']


def test_snapshot_cli_rejects_stat_change_before_engine(tmp_path, monkeypatch, capsys):
    from test_videosuite_record_snapshot import snapshot
    paths, doc = snapshot(tmp_path)
    transport = tmp_path / 'records.json'
    transport.write_text(json.dumps(doc), encoding='utf-8')
    Path(paths[0]).write_bytes(b'changed')
    def forbidden(*a, **kw):
        pytest.fail('invalid snapshot started work')
    monkeypatch.setattr(cli, 'run_pair', forbidden)
    monkeypatch.setattr(cli, '_records', forbidden)
    assert cli.main(['compare', *paths, '--records', str(transport), '--all-candidates', '--results', 'overall', '--out', str(tmp_path / 'out')]) == 2
    assert not (tmp_path / 'out').exists()


def test_emitter_independent_processes_and_semantic_drift(tmp_path):
    import subprocess
    import sys
    code = ('import json,sys; from pathlib import Path; '
            'from test_videosuite_comparison_plan import emit_documents; '
            'print(json.dumps(emit_documents(Path(sys.argv[1]), mutate=sys.argv[2]=="1"), sort_keys=True, ensure_ascii=False))')
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).parent), PYTHONIOENCODING='utf-8')
    outputs = []
    for name, mutation in [('one', '0'), ('two', '0'), ('changed', '1')]:
        proc = subprocess.run([sys.executable, '-c', code, str(tmp_path / name), mutation],
                              env=env, capture_output=True, encoding='utf-8', timeout=30)
        assert proc.returncode == 0, proc.stderr
        outputs.append(proc.stdout)
    assert outputs[0] == outputs[1]
    assert outputs[0] != outputs[2]


def test_unreadable_candidates_remain_visible_without_cache_or_out(tmp_path, capsys):
    missing = str(tmp_path / 'missing.mkv')
    failed = tmp_path / 'failed.mkv'
    failed.write_bytes(b'x')
    def build(p):
        st = os.stat(p)
        r = new_record(p, st.st_size, st.st_mtime_ns)
        r['source']['probe_coverage'] = 'failed'
        return r
    assert cli.main(['compare', missing, str(failed), '--plan', '--all-candidates', '--results', 'overall',
                     '--out', str(tmp_path / 'out'), '--cache-dir', str(tmp_path / 'cache'), '--json'], build_fn=build) == 0
    doc = json.loads(capsys.readouterr().out)
    assert len(doc['failures']) == len(doc['candidates']) == 2
    assert not doc['records'] and doc['estimate'] == {'pairs': 0, 'minutes': 0}
    assert not (tmp_path / 'out').exists() and not (tmp_path / 'cache').exists()


def emit_rank_documents(root):
    from unittest.mock import patch
    documents = emit_documents(root)
    plan = documents['plan']
    from videosuite.record_snapshot import make_record_snapshot
    snapshot = root / 'records.json'
    snapshot.write_text(json.dumps(make_record_snapshot(plan['records'], plan['candidates'])), encoding='utf-8')
    original_stat = os.stat
    def stat(p, *a, **kw):
        if str(p).startswith('C:\\plan4b-fixture-inputs'):
            return STATS[str(p)]
        return original_stat(p, *a, **kw)
    def forbidden(*a, **kw):
        pytest.fail('snapshot rank reprobed')
    with patch('os.stat', stat):
        for results in ('overall', 'device', 'both'):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = cli.main(['rank', *PATHS, '--records', str(snapshot), '--reports', str(root / 'reports'),
                               '--results', results, '--device', 'sony_bravia_8_ii', '--player', 'all',
                               '--primary-player', 'just_player', '--json'], build_fn=forbidden)
            assert rc == 0
            documents['rank_' + results] = json.loads(out.getvalue())
    return documents


def test_rank_uses_same_snapshot_without_reprobe(tmp_path):
    docs = emit_rank_documents(tmp_path)
    assert docs['rank_overall']['records_digest'] == docs['plan']['records_digest']
    assert docs['rank_overall']['quality'] == docs['rank_both']['quality']
    from videosuite.ranking import rank_quality, merge_pairs
    reports = cli.load_pair_reports(tmp_path / 'reports')
    ids = {Path(r['source']['path']).name: r['id'] for r in docs['plan']['records']}
    pairs = merge_pairs([(ids[r['name1']], ids[r['name2']], r['pair']) for r in reports])
    rows = rank_quality(list(ids.values()), pairs, {r['id']: r['container']['size_bytes'] for r in docs['plan']['records']},
                        {i: n for n, i in ids.items()})
    assert docs['rank_overall']['quality'] == [dict(r, label=next(n for n, i in ids.items() if i == r['id'])) for r in rows]


def test_neutral_rank_succeeds_when_all_profile_and_settings_loaders_raise(tmp_path, monkeypatch, capsys):
    from test_videosuite_record_snapshot import snapshot
    paths, doc = snapshot(tmp_path)
    transport = tmp_path / 'records.json'
    transport.write_text(json.dumps(doc), encoding='utf-8')
    def forbidden(*a, **kw):
        pytest.fail('Overall loaded device state')
    monkeypatch.setattr(cli, '_profiles_and_settings', forbidden)
    monkeypatch.setattr(cli, 'load_profiles', forbidden)
    monkeypatch.setattr(cli.suite_settings, 'load_settings', forbidden)
    monkeypatch.setattr(cli, '_evaluate_all', forbidden)
    assert cli.main(['rank', *paths, '--records', str(transport), '--reports', str(tmp_path), '--results', 'overall', '--json']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['devices'] == {} and result['settings'] is None
    assert all(row['quality_score'] is None for row in result['quality'])
    assert result['coverage']['missing_pairs'] == 1


def test_device_rank_evaluates_only_explicit_device_players(tmp_path):
    doc = emit_rank_documents(tmp_path)['rank_device']
    assert set(doc['devices']) == {'sony_bravia_8_ii/' + p for p in ('builtin_usb', 'kodi', 'just_player')}


def test_primary_just_player_and_all_evaluation_survive_compare_plan_and_rank(tmp_path, monkeypatch, capsys):
    from videosuite.comparison_plan import load_run_targets
    targets, _ = load_run_targets(device='sony_bravia_8_ii', player='all', primary_player='just_player', fs=None, audio_output=None)
    assert [pl['id'] for _, pl in targets] == ['builtin_usb', 'kodi', 'just_player']
    for primary, player in [('vlc', 'all'), ('just_player', 'kodi')]:
        with pytest.raises(cli.UsageError):
            load_run_targets(device='sony_bravia_8_ii', player=player, primary_player=primary, fs=None, audio_output=None)
    from test_videosuite_record_snapshot import snapshot
    paths, doc = snapshot(tmp_path)
    transport = tmp_path / 'records.json'
    transport.write_text(json.dumps(doc), encoding='utf-8')
    for flags in (['--plan'], []):
        monkeypatch.setattr(cli, 'run_pair', lambda *a, **kw: Path('fake.json'))
        assert cli.main(['compare', *paths, '--all-candidates', '--records', str(transport), '--results', 'both',
                         '--device', 'sony_bravia_8_ii', '--player', 'all', '--primary-player', 'just_player',
                         '--out', str(tmp_path / 'out'), '--json', *flags]) == 0
        emitted = json.loads(capsys.readouterr().out)
        assert emitted['selected'] == {'device': 'sony_bravia_8_ii', 'player': 'just_player'}
        assert emitted['evaluated_players'] == ['builtin_usb', 'kodi', 'just_player']
    rank = emit_rank_documents(tmp_path / 'rank')['rank_both']
    assert rank['selected']['player'] == 'just_player'
    assert rank['evaluated_players'] == ['builtin_usb', 'kodi', 'just_player']


def test_audio_output_condition_is_ephemeral_and_calibration_when_is_enforced(tmp_path, monkeypatch):
    from videosuite.comparison_plan import load_run_targets
    from test_videosuite_settings_cli import _override_settings
    path = tmp_path / 'settings.json'
    raw = json.dumps(_override_settings(owner_statement=True, when={'audio_output': 'tv_speakers'})).encode()
    path.write_bytes(raw)
    monkeypatch.setenv('VIDEOSUITE_SETTINGS', str(path))
    targets, report = load_run_targets(device='sony_bravia_8_ii', player='all', primary_player='just_player', fs=None, audio_output='avr')
    assert report['inactive']
    assert not any(e['rule'] == 'hdr_map.dv_p8_1@matroska' for e in report['applied'])
    assert all(p['settings']['audio_output'] == 'avr' for p, _ in targets)
    assert path.read_bytes() == raw
