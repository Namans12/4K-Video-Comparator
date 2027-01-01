import re
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_videosuite_is_declared_as_a_package_and_ships_its_profiles():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'packages\s*=\s*\[[^\]]*"videosuite"', text)
    assert re.search(r'packages\s*=\s*\[[^\]]*"videosuite.calibration"', text)
    assert re.search(r'videosuite\s*=\s*\[[^\]]*"devices/\*\.json"[^\]]*"calibration/\*\.json"', text)
    assert list((ROOT / "videosuite" / "devices").glob("*.json"))


def test_copied_package_imports_calibration_and_ships_catalogue_offline(tmp_path):
    from setuptools import Distribution, find_packages
    from setuptools.config.pyprojecttoml import read_configuration

    # Offline fallback: interpret the real package/data rules in a temporary tree.
    shutil.copytree(ROOT / 'videosuite', tmp_path / 'videosuite',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copy2(ROOT / 'pyproject.toml', tmp_path / 'pyproject.toml')
    shutil.copy2(ROOT / 'README.md', tmp_path / 'README.md')
    config = read_configuration(str(tmp_path / 'pyproject.toml'), expand=False)
    rules = config['tool']['setuptools']
    assert 'videosuite.calibration' in rules['packages']
    assert 'videosuite.calibration' in find_packages(str(tmp_path))
    dist = Distribution({'packages': rules['packages'],
                         'package_data': rules['package-data'],
                         'package_dir': {'': str(tmp_path)}})
    build = dist.get_command_obj('build_py')
    dist.script_name = str(tmp_path / 'setup.py')
    build.ensure_finalized()
    modules = build.find_package_modules('videosuite', str(tmp_path / 'videosuite'))
    assert 'offline_runtime' in {module for _, module, _ in modules}
    build.analyze_manifest()
    files = [Path(path).resolve() for path in
             build.find_data_files('videosuite', str(tmp_path / 'videosuite'))]
    assert (tmp_path / 'videosuite/calibration/catalogue.json').resolve() in files
    code = ('import json, pathlib, videosuite.calibration as c; '
            'import videosuite.offline_runtime as offline; '
            'from videosuite import __version__; assert __version__ == "0.7.0"; '
            'assert callable(offline.verify_offline_assets); '
            'from importlib.resources import files; '
            'p = files(c).joinpath("catalogue.json"); '
            'assert json.loads(p.read_text(encoding="utf-8")); '
            'print(json.dumps({"module": c.__file__, "catalogue": str(p)}))')
    env = dict(os.environ, PYTHONPATH=str(tmp_path))
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    locations = json.loads(result.stdout)
    assert all(Path(value).is_relative_to(tmp_path) for value in locations.values())


def test_the_suite_launcher_exists_and_follows_run_cli_without_changing_directory():
    bat = ROOT / "setup" / "run_suite.bat"
    assert bat.is_file()
    lines = [line.strip() for line in bat.read_text(encoding="ascii").splitlines()]
    assert 'call "%~dp0_env.bat" || exit /b 1' in lines
    assert 'set "PYTHONPATH=%VC_ROOT%;%PYTHONPATH%"' in lines
    assert '"%VC_PY%" -m videosuite %*' in lines
    assert not any(line.lower().startswith(("cd ", "pushd ")) for line in lines)             # relative input paths resolve in the caller's folder
    env = (ROOT / "setup" / "_env.bat").read_text(encoding="utf-8")
    assert 'set "VC_ROOT=' in env and "VC_PY" in env                                         # the variables the launcher relies on really exist


def test_the_readme_row_has_no_pipe_inside_the_cell():
    row = next(line for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines() if line.startswith("| `videosuite\\`"))
    assert "facts, score, rank, compare" in row and "run_suite.bat" in row
    assert row.count("|") == 3                                                               # | cell | cell |


def test_actual_version_emitter_is_accepted_by_release_manifest_validator(tmp_path):
    from test_app_launcher import release_tree, launcher
    env = dict(os.environ, VIDEOSUITE_SETTINGS=str(tmp_path / 'settings.json'),
               VIDEOSUITE_CALIBRATION=str(tmp_path / 'calibration.json'))
    result = subprocess.run([sys.executable, '-B', '-m', 'videosuite', 'version', '--json'],
                            cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    emitted = json.loads(result.stdout)
    assert emitted['tool_version'] == '0.7.0'
    assert emitted['facts_version'] == 3 and emitted['engine_tag'] == '6661bb8f'
    root, pointer, manifest = release_tree(tmp_path)
    manifest['suite'] = {'version': emitted['tool_version'], **{key: emitted[key] for key in
                        ('capabilities', 'schemas', 'facts_version', 'engine_tag', 'rules_versions')}}
    data = json.dumps(manifest).encode('utf-8')
    release = root / pointer['release']
    (release / 'release.json').write_bytes(data)
    import hashlib
    pointer['manifest_sha256'] = hashlib.sha256(data).hexdigest()
    (root / 'app/current.json').write_text(json.dumps(pointer), encoding='utf-8')
    selected = launcher.resolve_release(root)
    assert selected['manifest']['suite'] == manifest['suite']
