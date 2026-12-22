"""Report generation must fail closed even with Python assertions disabled."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


RESULTS = Path(__file__).resolve().parents[2] / 'docs' / 'svd_compression' / 'results'
DIAGNOSTIC = RESULTS / 'bn-ts-diagnostic-2026-10-26' / 'tools' / 'build_bn_ts_report.py'
RECOVERY = RESULTS / 'recovery-bn-matrix-2026-10-26' / 'tools' / 'build_recovery_bn_report.py'
EVALUATION = RESULTS / 'saved-model-evaluation-2026-10-26' / 'tools' / 'build_saved_evaluation_report.py'


def run_report(tmp_path, script, analysis):
    (tmp_path / 'analysis.json').write_text(json.dumps(analysis))
    (tmp_path / 'report.json').write_text(json.dumps({'timing': {'AB': {}}}))
    inputs = [tmp_path] if script.name == RECOVERY.name else [tmp_path, tmp_path]
    output = tmp_path / 'new'
    result = subprocess.run([sys.executable, '-O', script, *inputs, output], capture_output=True, text=True)
    assert result.returncode != 0
    assert not output.exists()
    return result.stderr


@pytest.mark.parametrize('script,template', [
    (DIAGNOSTIC, 'bn-ts-report.template.html'),
    (RECOVERY, 'recovery-bn.template.html'),
    (EVALUATION, 'saved-evaluation.template.html'),
])
def test_report_template_shipped_and_required_before_writing(tmp_path, script, template):
    assert script.with_name(template).is_file()
    local = tmp_path / script.name
    shutil.copyfile(script, local)
    assert template in run_report(tmp_path, local, {})


def test_diagnostic_refuses_unadmitted_or_changed_comparisons(tmp_path):
    analysis = dict(status='completed', verification_consistent=True, AB_sessions=2)
    assert 'three admitted' in run_report(tmp_path, DIAGNOSTIC, analysis)
    analysis.update(AB_sessions=3, AB=[{'observed_A_over_B': 100}])
    assert 'reviewed diagnostic packet' in run_report(tmp_path, DIAGNOSTIC, analysis)


@pytest.mark.parametrize('count,admitted', [(0, False), (4, False), (0, True)])
def test_saved_evaluation_requires_final_gate_even_with_all_measurements(tmp_path, count, admitted):
    analysis = dict(status='completed', verification_consistent=True, failed_checks=[], checks=454,
                    latency_pairs=440, training_updates=0, AB_comparisons_admitted=count,
                    AB=[{'comparison_admitted': admitted}] * 16)
    assert 'four final A/B admissions' in run_report(tmp_path, EVALUATION, analysis)
