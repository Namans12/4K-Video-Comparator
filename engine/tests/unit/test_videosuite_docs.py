"""Portable contract between the CLI, settings example and user guide."""

import argparse
import json
from pathlib import Path
import re

from videosuite import cli


ROOT = Path(__file__).resolve().parents[2]


def test_videosuite_rollback_example_is_fresh_shell_safe():
    guide = (ROOT / 'VIDEOSUITE.md').read_text(encoding='utf-8')
    block = next(b for b in re.findall(r'```powershell\n(.*?)\n```', guide, re.S)
                 if '--expected-previous' in b)
    for text in ('VIDEOLYZER_DATA_ROOT', '[guid]::NewGuid()', 'try {', 'finally {',
                 'Remove-Item -LiteralPath', '$savedDataRoot'):
        assert text in block


def test_videosuite_docs_cover_commands_and_options():
    guide = (ROOT / "VIDEOSUITE.md").read_text("utf-8")
    assert 'VideoSuite 0.7.0' in guide
    assert '0.4.0' not in guide
    for text in ('Offline app launch and rollback', 'release.json',
                 'tools\\activate_app_release.py', '--expected-previous'):
        assert text in guide, text
    parser = cli._build_parser()
    commands = next(action.choices for action in parser._actions
                    if isinstance(action, argparse._SubParsersAction))
    for name in commands:
        assert f"`{name}`" in guide
    for name in ("score", "rank", "compare", "quick"):
        for action in commands[name]._actions:
            for option in action.option_strings:
                if option not in ("-h", "--help"):
                    assert f"`{option}`" in guide, (name, option)
    for name in ("VIDEOSUITE_SETTINGS", "VIDEOSUITE_E2E", "videosuite-settings/1"):
        assert name in guide
    calibration = next(action.choices for action in commands['calibrate']._actions
                       if isinstance(action, argparse._SubParsersAction))
    for name, command in calibration.items():
        assert f'calibrate {name}' in guide
        assert f'videosuite-calibrate-{name}/1' in guide
        for action in command._actions:
            for option in action.option_strings:
                if option not in ('-h', '--help'):
                    assert f'`{option}`' in guide, (name, option)
    for text in ('VIDEOSUITE_CALIBRATION', 'recovery_required', 'owner_test',
                 'measured under other settings', 'playback only, not a quality ranking',
                 'update VideoSuite to 0.5.0', '`calibration`'):
        assert text in guide


def test_videosuite_docs_settings_example_matches_source():
    guide = (ROOT / "VIDEOSUITE.md").read_text("utf-8")
    example = re.search(r"```json\s*\n(.*?)\n```", guide, re.DOTALL)
    assert example is not None
    assert json.loads(example.group(1)) == json.loads(
        (ROOT / "videosuite" / "settings.example.json").read_text("utf-8"))


def test_app_docs_describe_quit_offline_and_rollback():
    guide = (ROOT / 'VIDEOSUITE.md').read_text('utf-8')
    for text in ('Keep running', 'Quit when finished', 'Stop jobs and quit',
                 'You can close this tab. Reopen the shortcut to return. Use Quit to stop the app.',
                 '<I>\\python\\pythonw.exe', '<I>\\runtimes\\<lock_sha256>\\suite',
                 '<I>\\runtimes\\<lock_sha256>\\dashboard', 'no runtime npm',
                 'install-bootstrap-', 'owner-only', 'Job Object',
                 'required Full-engine check',
                 # The approved cp311 wheel installs a package folder (installed QA F1).
                 'libtorrent\\__init__.cp311-win_amd64.pyd'):
        assert text in guide, text
    # Never name only the flat module that the approved wheel does not install.
    assert '`libtorrent.cp311-win_amd64.pyd` is required' not in guide
    packaged = guide.split('## Offline app launch and rollback', 1)[1].split('\n## ', 1)[0]
    assert 'npm install' not in packaged and 'pip install' not in packaged
    for name in ('README.md', 'installer/INSTALL_INFO.txt'):
        text = (ROOT / name).read_text('utf-8')
        assert 'setup\\launch_app.pyw' in text and 'previous.json' in text


def test_videosuite_readme_guide_stays_in_module_table():
    rows = [line for line in (ROOT / "README.md").read_text("utf-8").splitlines()
            if line.startswith("| `videosuite\\` ")]
    assert len(rows) == 1
    assert "VIDEOSUITE.md" in rows[0]
    assert '0.7.0' in rows[0] and 'calibrate' in rows[0]
    assert rows[0].count("|") == 3


def test_videosuite_docs_evidence_legend_matches_cli():
    guide = (ROOT / "VIDEOSUITE.md").read_text("utf-8")
    assert cli.EVIDENCE_LEGEND in guide


def test_videosuite_docs_explain_packaged_offline_assets():
    guide = (ROOT / 'VIDEOSUITE.md').read_text('utf-8')
    for text in ('offline_payload', 'VIDEOSUITE_OFFLINE=1', 'NIMA', 'timm', 'CLIP',
                 'BPE', 'before a pixel worker starts', 'no runtime downloads',
                 'f0e29493', 'FACTS_VERSION = 3'):
        assert text in guide


def test_videosuite_docs_calibration_contracts_and_safety():
    guide = (ROOT / "VIDEOSUITE.md").read_text("utf-8")
    for text in ('calibrate plan', 'calibrate build', 'videosuite-calibrate-plan/1',
                 'videosuite-calibrate-build/1', '--yes', '--tests', 'needs_real_file',
                 '.build.lock', 'kit.json', 'exFAT', 'symlink/junction'):
        assert text in guide


def test_videosuite_docs_explain_windows_force_kill():
    guide = (ROOT / 'VIDEOSUITE.md').read_text('utf-8')
    assert 'force-killed build leaves its staging folder' in guide
    assert 'any already-published media' in guide
    assert 'next build into that folder' in guide


def test_videosuite_docs_pin_calibration_owner_safety_and_recovery():
    guide = (ROOT / 'VIDEOSUITE.md').read_text('utf-8')
    for text in (
        'Copy the whole kit folder to the USB stick',
        'cut without re-encoding', '"Calibration (TV)"',
        'calibrate apply --kit K --revision REV --json',
        'calibration.lock', 'calibration.json.bak', '.staging-<buildid>',
        'exact validated original bytes',
        'narrows but cannot close the window',
        'passes the\nsettings validator',
        'committed, still-applied kit',
        'Hand-written, hand-edited or invalid entries are never replaced or removed',
        'several entries for this rule and scope exist',
        'Plan/build do not read\nthat store',
        'settings changed while applying',
        'It finishes or discards the pending change',
        'repeating read-only status/report/preview cannot repair it',
        'settings.inactive', 'Inactive entries are not errors and print nothing',
        'both invalid and out of condition',
    ):
        assert text in guide, text


def test_videosuite_docs_exit_codes_include_calibration_refusals():
    guide = (ROOT / 'VIDEOSUITE.md').read_text('utf-8')
    rows = {line.split('|')[1].strip(): line for line in guide.splitlines()
            if line.startswith(('| 1 |', '| 2 |'))}
    for text in ('damaged store', 'unresolved recovery', 'lock timeout',
                 'settings unreadable or wrong schema', 'plan/build I/O errors'):
        assert text in rows['1']
    assert 'unsafe calibration output folder' in rows['2']


SIX_MODES = ('Quick + Overall', 'Quick + Device', 'Quick + Both', 'Full + Overall', 'Full + Device', 'Full + Both')
FIXED_DEVICES = (('sony_bravia_8_ii', 'Sony Bravia 8 II (TV)'), ('vivobook_pro_16x', 'ASUS Vivobook Pro 16X (laptop)'),
                 ('galaxy_tab_s9_ultra', 'Galaxy Tab S9 Ultra (tablet)'))
ONE_TITLE = ('Add versions of one movie/title only. If you mixed titles or episodes, remove them and start a '
             'separate run for each title.')


def _section(text, heading):
    assert heading in text, heading
    return text.split(heading, 1)[1].split('\n## ', 1)[0]


def test_docs_pin_six_modes_and_fixed_device_scope():
    guide = (ROOT / 'VIDEOSUITE.md').read_text('utf-8')
    section = ' '.join(_section(guide, '## One-screen Compare app (Part 2)').split())
    rows = [line for line in _section(guide, '## One-screen Compare app (Part 2)').splitlines()
            if line.startswith('| ') and ' + ' in line.split('|')[1]]
    assert [row.split('|')[1].strip() for row in rows] == list(SIX_MODES)
    for text in ('Metadata estimate — picture not measured',
                 'Best playback estimate for [device/player] — picture not measured',
                 'accurate', 'every unordered pair', 'no playback shortlist', 'no same-size/duration deduplication',
                 'no whole-set winner', ONE_TITLE, 'Download the files first, then choose Downloaded files.',
                 'Best overall', 'Best for my device', 'Both', 'Quick (metadata)', 'Full (picture comparison)',
                 'owner = tested by Naman', 'settings_changed', 'not resumed halfway through a pair',
                 'no runtime downloads', 'run_gui.bat', 'run_cli.bat', 'Advanced'):
        assert text in section, text
    positions = [section.index(device_id) for device_id, _ in FIXED_DEVICES]
    assert positions == sorted(positions)
    for _, label in FIXED_DEVICES:
        assert label in section, label
    assert 'no add, remove, restore or reorder' in section
    lowered = section.lower()
    for claim in ('add a device', 'add a new device', 'remove a device', 'manage your devices', 'device manager'):
        assert claim not in lowered, claim
    # the README points to the same contract and never claims device management
    readme = ' '.join((ROOT / 'README.md').read_text('utf-8').split())
    for text in ('## Packaged Part 2 Compare app', 'Quick + Overall', 'Full + Both', ONE_TITLE,
                 'sony_bravia_8_ii → vivobook_pro_16x → galaxy_tab_s9_ultra'):
        assert ' '.join(text.split()) in readme, text
    assert 'add a device' not in readme.lower()


def test_videosuite_docs_cover_engine_additions_and_accepted_limits():
    guide = (ROOT / 'VIDEOSUITE.md').read_text('utf-8')
    for text in ('`behaviour`', '`audio_track_selection`', '`best`', '`default`',
                 '`decode_objects`', '(Atmos objects)', '+10', '`default_audio_silent`',
                 '`when`', 'Known limits', 'T02', 'unknown by design',
                 'hearing sound does not prove', 'Windows only', 'POSIX', 'hard-link',
                 'this test needs TV speakers; your session says avr',
                 'confirm the conditions again, answer again',
                 'T10', 'T11', 'ordinal', 'language', 'title', 'codec',
                 'Not sure', 'Matroska', 'settings changed while applying', 'run apply again'):
        assert text in guide, text
