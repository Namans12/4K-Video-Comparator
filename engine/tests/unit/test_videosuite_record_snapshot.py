import copy
import json

import pytest

from videosuite.record import new_record


def snapshot(tmp_path):
    from videosuite.comparison_plan import build_candidates
    from videosuite.record_snapshot import make_record_snapshot
    paths, records = [], []
    for name in ('A.mkv', 'Б & %.mkv'):
        p = tmp_path / name
        p.write_bytes(b'x')
        paths.append(str(p))
        st = p.stat()
        records.append(new_record(str(p), st.st_size, st.st_mtime_ns))
    return paths, make_record_snapshot(records, build_candidates(paths, records))


def test_snapshot_rejects_changed_file_stat_or_partial_full_input(tmp_path):
    from videosuite.record_snapshot import read_record_snapshot, make_record_snapshot
    paths, doc = snapshot(tmp_path)
    transport = tmp_path / 'records.json'
    transport.write_text(json.dumps(doc), encoding='utf-8')
    assert read_record_snapshot(transport, paths) == doc
    from pathlib import Path
    Path(paths[0]).write_bytes(b'changed')
    with pytest.raises(ValueError, match='stat|changed'):
        read_record_snapshot(transport, paths)
    doc['records'][0]['source']['partial'] = True
    with pytest.raises(ValueError, match='partial|full'):
        make_record_snapshot(doc['records'], doc['candidates'])


@pytest.mark.parametrize('change', ['digest', 'duplicate', 'nan', 'version', 'extra'])
def test_snapshot_rejects_invalid_transport(tmp_path, change):
    from videosuite.record_snapshot import read_record_snapshot
    paths, doc = snapshot(tmp_path)
    if change == 'digest':
        doc['records_digest'] = '0' * 64
    elif change == 'duplicate':
        doc['records'].append(copy.deepcopy(doc['records'][0]))
    elif change == 'nan':
        doc['records'][0]['video']['fps'] = float('nan')
    elif change == 'version':
        doc['facts_version'] = 0
    else:
        paths.append(str(tmp_path / 'unexpected.mkv'))
    transport = tmp_path / 'records.json'
    transport.write_text(json.dumps(doc), encoding='utf-8')
    with pytest.raises(ValueError):
        read_record_snapshot(transport, paths)
