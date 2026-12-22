"""Offline P6 receipts are archival. Current modules require independent validation."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'
QUANT = DOCS / 'quantization_graph'


def test_installed_source_check_compares_current_grammar_even_with_optimizations(tmp_path):
    target = tmp_path / 'installed'
    source = ROOT / 'fedcore'
    shutil.copytree(source / 'algorithm/quantization', target / 'fedcore/algorithm/quantization')
    names = json.loads((QUANT / 'results/installed_package.json').read_bytes())['source_hashes']
    for name in names:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target / name)
    command = [sys.executable, '-I', '-O', str(QUANT / 'verify_installed.py'), str(target), '--sources-only']
    check = subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)
    report = json.loads(check.stdout)
    key = 'fedcore/algorithm/low_rank/grammar_search.py'
    assert report['profile'] == 'sources-only'
    assert report['source_hashes'][key] == hashlib.sha256((ROOT / key).read_bytes()).hexdigest()
    (target / key).write_bytes(b'changed')
    mismatch = subprocess.run(command, cwd=tmp_path, capture_output=True)
    assert mismatch.returncode and b'grammar_search.py' in mismatch.stderr


def test_quantization_math_receipt_is_strict_json_and_all_scripts_are_present():
    directory = QUANT / 'review20261027/math'
    results = json.loads((directory / 'final_verification.json').read_bytes())
    json.dumps(results, allow_nan=False)
    assert len(results['runs']) == 5
    assert all((directory / row['script']).is_file() for row in results['runs'])
    checks = results['results']['verify_moment_underflow_results.json']['checks']
    overflow, = [item for item in checks if item['name'] == 'overflow_and_tiny_same_gram']
    assert overflow['raw_gram'][0][0] == 'Infinity'
    assert overflow['actual'][0][0] == 1e308


def test_heterogeneous_receipts_link_to_pinned_fork_objects():
    docs = DOCS / 'heterogeneous_compression'
    base = 'https://github.com/integra-research/FedCore/'
    for name, target in [
        ('VALIDATION', 'validation/VALIDATION.json'),
        ('A100_CONTAINER_PILOT_RESULT', 'validation/container-2026-11-04'),
        ('A100_CONTAINER_REPEAT_RESULT', 'validation/repeat-2026-11-04'),
        ('A100_QONLY_DIAGNOSTIC_RESULT', 'validation/qonly-diagnostic-2026-11-05/logit-pairs.jsonl'),
        ('CPU_BLOCK_ORACLE_RESULT', 'validation/cpu-block-oracle-2026-11-05/ANALYSIS.json'),
        ('A100_QDQ_PLACEMENT_ADMISSION', 'validation/placement-admission-preparation-2026-11-06/CPU_PREPARATION.json'),
        ('README', 'local-cpu-rtx4080-report.html'),
    ]:
        content = (docs / (name + '.md')).read_text(encoding='utf-8')
        pattern = re.escape(base) + r'(blob|tree)/[a-f0-9]{40}/docs/heterogeneous_compression/' + re.escape(target)
        assert re.search(pattern + r'\)', content), name
