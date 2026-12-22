"""Replay frozen evidence from an isolated checkout, even with -O."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


DOCS = Path(__file__).resolve().parents[2] / 'docs' / 'svd_compression'
ARCHIVE = DOCS / 'results' / 'independent-m0-a100-2026-10-30'


def test_interrupted_replay_is_pinned_and_never_promoted(tmp_path):
    root = shutil.copytree(ARCHIVE, tmp_path / 'snapshot')
    command = [sys.executable, '-I', '-O', str(root / 'replay.py')]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)
    summary = json.loads((root / 'analysis/audit.json').read_bytes())
    assert summary['status'] == 'interrupted_infrastructure'
    assert summary['confirmed_baseline_updates'] == 3521
    assert summary['searches_started'] == 0 and summary['Random_vs_Evo_delta_ce'] is None
    assert not summary['main_result_available']
    manifest = json.loads((root / 'manifest.json').read_bytes())
    for name in ('analysis/audit.json', 'analysis/reviewed-report.json'):
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == manifest['files'][name]['sha256']
    app = 'independent-m0-report-source/src/data.json'
    expected = manifest['repository_reports']['docs/svd_compression/' + app]
    assert hashlib.sha256((DOCS / app).read_bytes()).hexdigest() == expected['sha256']

    name = 'raw/control/series-1-supervision.jsonl'
    with zipfile.ZipFile(root / 'frozen-inputs.zip') as archive:
        telemetry = archive.read(name)
    (root / name).write_bytes(telemetry + b' ')
    failed = subprocess.run(command, cwd=tmp_path, capture_output=True)
    assert failed.returncode and name.encode() in failed.stderr
    (root / name).write_bytes(telemetry)
    (root / 'validation/user-requested-stop.json').write_bytes(b'{}')
    failed = subprocess.run(command, cwd=tmp_path, capture_output=True)
    assert failed.returncode and b'user-requested-stop.json' in failed.stderr
