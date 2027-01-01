"""Calibration parser ownership and plan/build command handlers."""
from __future__ import annotations

import functools
import os
from pathlib import Path
import shutil
import sys

from .catalogue import load_catalogue
from .clips import build_clip
from .excerpt import cut_excerpt, default_dovi_check, default_probe
from .kit import build_kit, estimate_bytes, plan_kit


def add_calibrate_parser(sub):
    parser = sub.add_parser('calibrate', help='plan and build a TV playback calibration kit')
    commands = parser.add_subparsers(dest='calibrate_cmd', required=True)
    for name in ('plan', 'build'):
        command = commands.add_parser(name, help=f'{name} calibration media')
        command.add_argument('paths', nargs='*', help='optional source video files')
        command.add_argument('--list', metavar='FILE')
        command.add_argument('--player', action='append', default=[], metavar='P')
        command.add_argument('--deep-dv', action='store_true')
        command.add_argument('--no-cache', action='store_true')
        command.add_argument('--cache-dir', metavar='DIR')
        command.add_argument('--json', action='store_true')
        if name == 'build':
            command.add_argument('--out', required=True, metavar='DIR')
            command.add_argument('--tests', help='comma-separated test IDs')
            command.add_argument('--yes', action='store_true')
    session = commands.add_parser('session', help='confirm the TV conditions for a built kit')
    session.add_argument('--kit-file', required=True, metavar='PATH', help='<out>\\kit.json written by build')
    session.add_argument('--tv-software', required=True, metavar='V')
    session.add_argument('--audio-output', metavar='O', help='tv_speakers, soundbar or avr')
    session.add_argument('--usb-fs', metavar='F', help='fat32, exfat or ntfs')
    session.add_argument('--json', action='store_true')
    record = commands.add_parser('record', help='record what the TV did for one test')
    record.add_argument('--kit', required=True, metavar='K')
    record.add_argument('--test', required=True, metavar='T')
    record.add_argument('--player', required=True, metavar='P')
    record.add_argument('--outcome', required=True, metavar='O')
    record.add_argument('--note', default='', metavar='TEXT')
    record.add_argument('--json', action='store_true')
    status = commands.add_parser('status', help='show a kit, its session and recorded answers (read-only)')
    status.add_argument('--kit', metavar='K')
    status.add_argument('--json', action='store_true')
    apply = commands.add_parser('apply', help='preview, apply or undo a kit\'s answers in settings.json')
    apply.add_argument('--kit', metavar='K', help='the kit whose answers to preview or apply')
    apply.add_argument('--undo', metavar='K', help='remove the entries kit K wrote (restores what they replaced)')
    apply.add_argument('--preview', action='store_true', help='show the changes; writes nothing')
    apply.add_argument('--revision', metavar='REV', help='the revision printed by --preview (required to apply)')
    apply.add_argument('--confirm-veto', metavar='ID,ID', help='change ids of vetoes you confirm (with --revision)')
    apply.add_argument('--json', action='store_true')
    report = commands.add_parser('report', help="what a kit's applied answers changed in playback (read-only)")
    report.add_argument('--kit', required=True, metavar='K')
    report.add_argument('paths', nargs='*', help='video files')
    report.add_argument('--list', metavar='FILE')
    report.add_argument('--device', default='all', help='device id or all')
    report.add_argument('--player', default='all')
    report.add_argument('--fs', choices=('fat32', 'exfat', 'ntfs'))
    report.add_argument('--lang', default='eng')
    report.add_argument('--no-cache', action='store_true', help='accepted; a report never uses or writes the record cache')
    report.add_argument('--cache-dir', metavar='DIR', help='accepted and ignored')
    report.add_argument('--json', action='store_true')
    return parser


ENV_LOCK_TIMEOUT = 'VIDEOSUITE_LOCK_TIMEOUT_S'   # test/diagnostic override of the 30 s lock wait


def _lock_timeout():
    try:
        value = float(os.environ.get(ENV_LOCK_TIMEOUT, ''))
        return value if value >= 0 else 30.0
    except ValueError:
        return 30.0


def _dispatch_store(args):
    """session / record / status: the store commands. Mutations run under the OS lock after recovery; status is read-only."""
    from videosuite import cli
    from videosuite import settings as suite_settings
    from . import store
    try:
        path = store.calibration_path()
        if args.calibrate_cmd == 'status':
            result = store.kit_status(path, args.kit)
            if args.json:
                cli._emit('calibrate-status', result)
            else:
                _print_status(result)
            return cli.EXIT_OK
        settings_file = suite_settings.settings_path()
        with store.locked(settings_file, timeout_s=_lock_timeout()):
            store.recover(settings_file, path)
            if args.calibrate_cmd == 'session':
                result = store.set_session(path, Path(args.kit_file), tv_software=args.tv_software,
                                           audio_output=args.audio_output, usb_filesystem=args.usb_fs)
                if not args.json:
                    session = result['session']
                    print(f'Session for kit {result["kit_id"]}: TV software {session["tv_software"]}, '
                          f'audio {session["audio_output"] or "unknown"}, USB {session["usb_filesystem"] or "unknown"}')
            else:
                result = store.record_answer(path, kit=args.kit, test=args.test, player=args.player,
                                             outcome=args.outcome, note=args.note)
                if not args.json:
                    answer, summary = result['answer'], result['summary']
                    print(f'{answer["test"]} {answer["player"]}: {answer["outcome"]} ({answer["match"]}); '
                          f'{summary["done"]}/{summary["total"]} done')
        if args.json:
            cli._emit(f'calibrate-{args.calibrate_cmd}', result)
        return cli.EXIT_OK
    except (store.StoreDamaged, store.RecoveryRefused, store.LockTimeout) as exc:
        print(f'videosuite: {exc}', file=sys.stderr)
        return cli.EXIT_FAILED
    except (cli.UsageError, cli.ProfileError, ValueError, OSError) as exc:
        print(f'videosuite: {exc}', file=sys.stderr)
        return cli.EXIT_USAGE


def _print_status(status):
    if status['recovery_required']:
        print('Recovery required: an unfinished apply/undo is recorded; the next calibrate command will resolve it')
    kit = status['kit']
    if kit is None:
        print('No calibration kit has been set up yet')
        return
    summary = status['summary']
    print(f'Kit {kit["id"]}: {summary["done"]}/{summary["total"]} answered, '
          f'{summary["matches"]} matched, {summary["differs"]} differed from the prediction')
    session = status['session']
    if session:
        print(f'  session: TV software {session["tv_software"]}, audio {session["audio_output"] or "unknown"}, '
              f'USB {session["usb_filesystem"] or "unknown"}')
    for answer in status['answers']:
        flag = ' [older TV software]' if answer['older_tv_software'] else ''
        print(f'  {answer["test"]} {answer["player"]}: {answer["outcome"]} ({answer["match"]}){flag}')


def _dispatch_apply(args):
    """apply --preview (read-only, no lock), apply --revision (writes under the lock), apply --undo."""
    from videosuite import cli
    from videosuite import settings as suite_settings
    from . import apply as apply_mod
    from . import store
    try:
        if (args.kit is None) == (args.undo is None):
            raise cli.UsageError('give exactly one of --kit K (preview/apply) or --undo K')
        if args.undo is not None and (args.preview or args.revision or args.confirm_veto):
            raise cli.UsageError('--undo takes no --preview, --revision or --confirm-veto')
        if args.preview and (args.revision or args.confirm_veto):
            raise cli.UsageError('--preview writes nothing; --revision and --confirm-veto belong to the apply step')
        if args.kit is not None and not args.preview and not args.revision:
            raise cli.UsageError('apply needs --revision REV from apply --preview (run the preview first)')
        store_path, settings_file = store.calibration_path(), suite_settings.settings_path()
        if args.undo is not None:
            result = apply_mod.undo_kit(settings_file, store_path, args.undo, lock_timeout_s=_lock_timeout())
        else:
            profiles, catalogue = cli.load_profiles(), load_catalogue()
            if args.preview:
                raw = apply_mod.read_settings_bytes(settings_file)
                conditions = suite_settings.effective_conditions(suite_settings.parse_settings_bytes(raw, settings_file), profiles)
                result = apply_mod.preview_apply(store.load_store(store_path), catalogue, profiles, raw, conditions, args.kit)
            else:
                ids = [i.strip() for i in (args.confirm_veto or '').split(',') if i.strip()]
                result = apply_mod.apply_changes(settings_file, store_path, catalogue, profiles, args.kit,
                                                 revision=args.revision, confirm_veto=ids, lock_timeout_s=_lock_timeout())
    except (store.StoreDamaged, store.RecoveryRefused, store.LockTimeout, apply_mod.ApplyRefused) as exc:
        print(f'videosuite: {exc}', file=sys.stderr)
        return cli.EXIT_FAILED
    except (cli.UsageError, cli.ProfileError, ValueError, OSError) as exc:
        print(f'videosuite: {exc}', file=sys.stderr)
        return cli.EXIT_USAGE
    if args.json:
        cli._emit('calibrate-apply', result)
    else:
        _print_apply(result, args)
    return cli.EXIT_OK


def _print_apply(result, args):
    if result['recovery_required']:
        print('Recovery required: an unfinished apply/undo is recorded; the next apply or undo resolves it first')
    for change in result['changes']:
        mark = ' [VETO]' if change['veto'] else ''
        print(f'  {change["action"]:<8} {change["id"]}{mark}: {change["reason"]}')
    for conflict in result['conflicts']:
        print(f'  conflict: {conflict["player"]} {conflict["rule"]}: {", ".join(conflict["tests"])}')
    if args.undo is not None:
        print(f'Undo of kit {args.undo}: ' + ('settings.json changed' if result['applied'] else 'nothing to change'))
    elif args.preview:
        vetoes = [c['id'] for c in result['changes'] if c['action'] == 'veto']
        print(f'Revision {result["revision"]}')
        print(f'To apply: python -m videosuite calibrate apply --kit {args.kit} --revision {result["revision"]}'
              + (f' [--confirm-veto {",".join(vetoes)}]' if vetoes else ''))
    else:
        print('settings.json changed (backup: settings.json.bak)' if result['applied'] else 'Nothing was written')


def _dispatch_report(args, build_fn):
    """report: read-only; records are built with the cache OFF; settings and store are only read."""
    from videosuite import cli
    from videosuite import settings as suite_settings
    from . import apply as apply_mod
    from . import report as report_mod
    from . import store
    try:
        paths = cli._gather_paths(args)
        online = [p for p in paths if os.path.isfile(p)]
        if online and build_fn is None and not cli._ffprobe_available():
            print('videosuite: ffprobe was not found', file=sys.stderr)
            return cli.EXIT_NO_FFPROBE
        profiles = cli.load_profiles()
        targets = cli._select_targets(profiles, args.device, args.player)
        chosen = {}
        for profile, player in targets:
            entry = chosen.setdefault(profile['id'], dict(profile, players=[]))
            entry['players'].append(player)
        build = build_fn or functools.partial(cli.build_record, deep_dv=False)
        records = cli._records(paths, build, None, False)
        loaded_store = store.load_store(store.calibration_path())
        if loaded_store['damaged']:
            raise store.StoreDamaged(f"calibration store is damaged ({'; '.join(loaded_store['errors'])}); it was not changed")
        settings_file = suite_settings.settings_path()
        raw = apply_mod.read_settings_bytes(settings_file)
        result = report_mod.kit_report(records, chosen, raw, settings_file, loaded_store['data'], args.kit,
                                       fs=args.fs, lang=args.lang)
    except (store.StoreError, apply_mod.ApplyRefused) as exc:
        print(f'videosuite: {exc}', file=sys.stderr)
        return cli.EXIT_FAILED
    except (cli.UsageError, cli.ProfileError, ValueError, OSError) as exc:
        print(f'videosuite: {exc}', file=sys.stderr)
        return cli.EXIT_USAGE
    if args.json:
        cli._emit('calibrate-report', result)
    else:
        _print_report(result)
    return cli.EXIT_OK


def _print_report(result):
    print(result['note'])
    if result['recovery_required']:
        print('Recovery required: an unfinished apply/undo is recorded; nothing is attributed until it is resolved')
    elif not result['kit_active']:
        print('Kit not active: it was undone or replaced, so later settings are not attributed to it')
    for item in result['files']:
        before, after = item['before'], item['after']
        mark = 'changed' if item['changed'] else 'same'
        print(f'{item["path"]} [{item["player"]}] {mark}: {before["verdict"]} {before["score"]} -> '
              f'{after["verdict"]} {after["score"]} ({after["evidence"]})')
    for change in result['best_player_changes']:
        print(f'{change["path"]} [{change["device"]}] best player: {change["before"]["player"]} -> {change["after"]["player"]}')


def dispatch(args, *, build_fn=None):
    if args.calibrate_cmd == 'report':
        return _dispatch_report(args, build_fn)
    if args.calibrate_cmd == 'apply':
        return _dispatch_apply(args)
    if args.calibrate_cmd in ('session', 'record', 'status'):
        return _dispatch_store(args)
    # Import lazily: cli owns the shared cache/profile/error/envelope contracts.
    from videosuite import cli
    try:
        paths = cli._gather_paths(args) if args.paths or args.list else []
        online = [p for p in paths if os.path.isfile(p)]
        if online and build_fn is None and not cli._ffprobe_available():
            print('videosuite: ffprobe was not found', file=sys.stderr)
            return cli.EXIT_NO_FFPROBE
        profiles, _ = cli._profiles_and_settings()
        build = build_fn or functools.partial(cli.build_record, deep_dv=args.deep_dv)
        cache = Path(args.cache_dir) if args.cache_dir else cli.default_cache_dir()
        # R14 requires EL verification in THIS run, even if the deep cache is warm.
        records = cli._records(paths, build, cache / 'deep' if args.deep_dv else cache,
                               not args.no_cache and not args.deep_dv)
        players = [] if 'all' in args.player else args.player
        plan = plan_kit(load_catalogue(), profiles, records, players, deep_dv=args.deep_dv)
        if args.calibrate_cmd == 'plan':
            if args.json:
                cli._emit('calibrate-plan', plan)
            else:
                for test in plan['tests']:
                    print(f'{test["test"]} {test["title"]}: {test["source"]["status"]}')
                    for player, prediction in test['prediction'].items():
                        print(f'  {player}: {prediction["text"]} [{prediction["evidence"]}]')
            return cli.EXIT_OK
        if args.tests is not None:
            wanted = {test.strip() for test in args.tests.split(',')}
            if wanted - {t['test'] for t in plan['tests']}:
                raise ValueError('Unknown test IDs in --tests')
            plan['tests'] = [t for t in plan['tests'] if t['test'] in wanted]
        total, _ = estimate_bytes(plan)
        print(f'Estimated total: {total} bytes', file=sys.stderr, flush=True)
        if not args.yes:
            raise ValueError('--yes is required to build the kit after reviewing its estimated size')
        disk_free = lambda path: shutil.disk_usage(path).free
        log = lambda message: print(message, file=sys.stderr, flush=True)
        builders, cutters = {}, {}
        for test in plan['tests']:
            detail = test.details
            source = detail['test']['source']
            if source['kind'] == 'invented':
                builders[source['recipe']] = functools.partial(build_clip, source['recipe'], log=log)
            elif source['kind'] == 'excerpt' and test['source']['status'] == 'ready':
                def cutter(destination, test=test, detail=detail):
                    return cut_excerpt(Path(test['source']['file']), destination, detail['window'], detail['record'],
                                       probe=default_probe, dovi_check=default_dovi_check, disk_free=disk_free)
                cutters[test['test']] = cutter
        result = build_kit(plan, Path(args.out), builders=builders, cutters=cutters, disk_free=disk_free, log=log)
        if args.json:
            cli._emit('calibrate-build', result)
        else:
            print(f'Kit {result["kit_id"]}: {result["descriptor_path"]} ({result["total_bytes"]} bytes)')
        return cli.EXIT_OK
    except OSError as exc:
        print(f'videosuite: calibration I/O error: {exc}', file=sys.stderr)
        return cli.EXIT_FAILED
    except (cli.UsageError, cli.ProfileError, ValueError) as exc:
        print(f'videosuite: {exc}', file=sys.stderr)
        return cli.EXIT_USAGE
    except KeyboardInterrupt:
        print('videosuite: calibration build cancelled', file=sys.stderr)
        return cli.EXIT_FAILED
