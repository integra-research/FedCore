"""The process terminal state has priority over disappearing telemetry."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

import pytest

from fedcore.experiments.cv_sparse_supervision import (
    MonitorAction, ProcessObservation, monitor_action,
)


def decide(**values):
    return monitor_action(ProcessObservation(**values), max_seconds=100., max_rss_bytes=1000)


def test_successful_exit_is_not_reclassified_as_unknown_rss_or_foreign_gpu():
    assert decide(returncode=0, elapsed=5., rss_bytes=None, gpu_process_count=None,
                  telemetry_failures=3) is MonitorAction.FINISHED
    assert decide(returncode=1, elapsed=5., rss_bytes=None, gpu_process_count=2) is MonitorAction.FINISHED


def test_only_running_owned_worker_can_be_stopped_by_resource_observations():
    assert decide(returncode=None, elapsed=5., rss_bytes=500, gpu_process_count=1) is MonitorAction.WAIT
    assert decide(returncode=None, elapsed=100., rss_bytes=500, gpu_process_count=1) is MonitorAction.DEADLINE
    assert decide(returncode=None, elapsed=5., rss_bytes=1001, gpu_process_count=1) is MonitorAction.MEMORY
    assert decide(returncode=None, elapsed=5., rss_bytes=500, gpu_process_count=2) is MonitorAction.CONTENTION
    assert decide(returncode=None, elapsed=5., rss_bytes=None, gpu_process_count=None,
                  telemetry_failures=3) is MonitorAction.TELEMETRY


@pytest.mark.skipif(os.name != 'posix', reason='The real supervisor uses Linux process groups')
def test_fast_child_exit_before_psutil_attach_retains_success(monkeypatch, tmp_path):
    import psutil
    import fedcore.experiments.cv_sparse_supervision as module

    class FinishedChild:
        pid = 999999999
        returncode = 0

        def poll(self):
            return 0

    def vanished(pid):
        raise psutil.NoSuchProcess(pid)

    monkeypatch.setattr(module, 'gpu_processes', lambda: [])
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *a, **kw: FinishedChild())
    monkeypatch.setattr(psutil, 'Process', vanished)
    manifest = tmp_path / 'source.json'
    manifest.write_text('{}', encoding='utf-8')
    assert module.supervise(tmp_path / 'data', tmp_path / 'run', manifest) == 0
    state = json.loads((tmp_path / 'run-supervision.json').read_text(encoding='utf-8'))
    assert state['status'] == 'finished' and state['reason'] == 'child_exit'
    assert state['returncode'] == 0 and state['rss_bytes'] is None


@pytest.mark.skipif(os.name != 'posix', reason='Supervisor process groups require Linux')
def test_diagnostic_worker_dispatch_and_limit_are_bound_before_one_Popen(monkeypatch, tmp_path):
    import psutil
    import fedcore.experiments.cv_sparse_supervision as module
    commands=[]
    class FinishedChild:
        pid=999999999
        returncode=0
        def poll(self):return 0
    def launch(command, **kwargs):commands.append(command);return FinishedChild()
    def vanished(pid):raise psutil.NoSuchProcess(pid)
    monkeypatch.setattr(module,'gpu_processes',lambda:[])
    monkeypatch.setattr(module.subprocess,'Popen',launch)
    monkeypatch.setattr(module,'terminate_owned_group',lambda *args:None)
    monkeypatch.setattr(psutil,'Process',vanished)
    manifest=tmp_path/'source.json';manifest.write_text('{}')
    assert module.supervise(tmp_path/'data',tmp_path/'run',manifest,
        diagnostic_completion=tmp_path/'completed',completion_inventory=tmp_path/'inventory')==0
    state=json.loads((tmp_path/'run-supervision.json').read_text())
    assert len(commands)==1 and commands[0][2]=='fedcore.experiments.cv_sparse_diagnostics'
    assert commands[0][commands[0].index('--completion-root')+1]==str((tmp_path/'completed').resolve())
    assert commands[0][commands[0].index('--completion-inventory')+1]==str((tmp_path/'inventory').resolve())
    assert state['max_slot_seconds']==1800 and state['worker_limit_seconds']==1790
    assert len(state['diagnostic_protocol_sha256'])==64


@pytest.mark.skipif(os.name != 'posix', reason='Supervisor process groups require Linux')
@pytest.mark.parametrize('extra',[
    {'diagnostic_completion':'completed'},
    {'completion_inventory':'inventory'},
    {'diagnostic_completion':'completed','completion_inventory':'inventory','continuation_parent':'parent','parent_inventory':'old_inventory'},
])
def test_invalid_diagnostic_supervision_never_creates_a_lock_or_worker(tmp_path,monkeypatch,extra):
    import fedcore.experiments.cv_sparse_supervision as module
    def forbidden(*args,**kwargs):pytest.fail('Invalid profile launched a numerical worker')
    monkeypatch.setattr(module.subprocess,'Popen',forbidden)
    with pytest.raises(ValueError):module.supervise(tmp_path/'data',tmp_path/'output',tmp_path/'source',**extra)
    assert not (tmp_path/'.fedcore-sparse-cv.lock').exists() and not (tmp_path/'output').exists()


def test_diagnostic_CLI_dispatch_preserves_all_arguments(monkeypatch):
    import fedcore.experiments.cv_sparse_supervision as module
    calls=[]
    monkeypatch.setattr(module,'supervise',lambda *a,**kw:calls.append((a,kw)) or 0)
    assert module.main(['--execute','--data-root','data','--output-root','out','--source-manifest','source',
                        '--diagnostic-completion','completed','--completion-inventory','inventory'])==0
    assert calls==[(('data','out','source'),{'continuation_parent':None,'parent_inventory':None,
                     'diagnostic_completion':'completed','completion_inventory':'inventory'})]


def test_deadline_callback_after_success_does_not_turn_it_into_a_timeout(monkeypatch):
    import fedcore.experiments.cv_sparse_supervision as module
    completed = type('Completed', (), {'poll': lambda self: 0})()
    active = type('Active', (), {'poll': lambda self: None})()
    cleanup = []
    monkeypatch.setattr(module, 'terminate_owned_group', cleanup.append)
    flag = threading.Event()
    module.expire_owned_worker(completed, 71, flag)
    assert not flag.is_set() and cleanup == [71]
    module.expire_owned_worker(active, 72, flag)
    assert flag.is_set() and cleanup == [71, 72]


@pytest.mark.skipif(os.name != 'posix', reason='Actual descendant cleanup requires Linux process groups')
def test_group_cleanup_terminates_a_descendant_after_its_leader_has_exited():
    from fedcore.experiments.cv_sparse_supervision import terminate_owned_group
    code = ('import subprocess,sys; '
            'child=subprocess.Popen([sys.executable,"-c","import time;time.sleep(60)"]); '
            'print(child.pid,flush=True)')
    leader = subprocess.Popen([sys.executable, '-c', code], start_new_session=True,
                              stdout=subprocess.PIPE, text=True)
    try:
        descendant = int(leader.stdout.readline().strip())
        assert leader.wait(timeout=5) == 0
        terminate_owned_group(leader.pid)
        for _ in range(100):
            path = Path('/proc') / str(descendant) / 'stat'
            if not path.exists():
                break
            try:
                if path.read_text().rsplit(') ', 1)[1].split()[0] == 'Z':
                    break
            except FileNotFoundError:
                break
            time.sleep(.01)
        else:
            pytest.fail('Owned descendant survived group cleanup after leader exit')
    finally:
        terminate_owned_group(leader.pid)
        leader.stdout.close()


def test_exit_during_third_gpu_timeout_wins_over_telemetry_failure(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import psutil
    import fedcore.experiments.cv_sparse_supervision as module

    child = SimpleNamespace(pid=1234, returncode=None, wait=lambda **kw: 0)
    child.poll = lambda: child.returncode
    calls = []

    def telemetry():
        calls.append(True)
        if len(calls) == 1:
            return []
        if len(calls) == 4:
            child.returncode = 0
        raise subprocess.TimeoutExpired('nvidia-smi', 8)

    monkeypatch.setattr(module, 'os', SimpleNamespace(name='posix', getpid=os.getpid,
                                                    environ=os.environ, replace=os.replace))
    monkeypatch.setattr(module, 'terminate_owned_group', lambda pgid: None)
    monkeypatch.setattr(module, 'gpu_processes', telemetry)
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *a, **kw: child)
    monkeypatch.setattr(psutil, 'Process', lambda pid: SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1)))
    monkeypatch.setattr(module.time, 'sleep', lambda delay: None)
    manifest = tmp_path / 'source.json'
    manifest.write_text('{}')
    original = signal.getsignal(signal.SIGTERM)
    assert module.supervise(tmp_path, tmp_path / 'run', manifest) == 0
    assert signal.getsignal(signal.SIGTERM) == original
    state = json.loads((tmp_path / 'run-supervision.json').read_text())
    assert (state['status'], state['returncode'], state['telemetry_failures']) == ('finished', 0, 3)


@pytest.mark.skipif(sys.platform != 'linux', reason='Requires Linux process groups')
def test_sigterm_to_supervisor_reaps_its_private_worker_and_unlocks(tmp_path):
    manifest = tmp_path / 'source.json'
    manifest.write_text('{}')
    code = """
import os, signal, subprocess, sys
from pathlib import Path
from fedcore.experiments import cv_sparse_supervision as supervisor
spawn = subprocess.Popen
def worker(command, **kw):
    child = spawn([sys.executable, '-c', 'import time; time.sleep(60)'], **kw)
    Path(sys.argv[1], 'pid').write_text(str(child.pid))
    os.kill(os.getpid(), signal.SIGTERM)
    return child
supervisor.subprocess.Popen = worker
supervisor.gpu_processes = lambda: []
raise SystemExit(supervisor.supervise(*sys.argv[1:]))
"""
    pid_file = tmp_path / 'pid'
    try:
        supervisor = subprocess.run([sys.executable, '-c', code, tmp_path, tmp_path / 'run', manifest],
                                    start_new_session=True, timeout=15)
        assert supervisor.returncode == 128 + signal.SIGTERM
        state = json.loads((tmp_path / 'run-supervision.json').read_text())
        assert (state['status'], state['reason']) == ('stopped', 'SIGTERM')
        assert state['owned_pid'] == int(pid_file.read_text())
        assert not (tmp_path / '.fedcore-sparse-cv.lock').exists()
        with pytest.raises(ProcessLookupError):
            os.killpg(state['owned_pid'], 0)
    finally:
        if pid_file.exists():
            from fedcore.experiments.cv_sparse_supervision import terminate_owned_group
            terminate_owned_group(int(pid_file.read_text()))


@pytest.mark.parametrize('immutable,profile', [
    ('diagnostic_completion', dict(diagnostic_completion='completed', completion_inventory='inventory')),
    ('recovery_completion', dict(recovery_completion='completed', completion_inventory='inventory',
                                 recovery_diagnostic='diagnostic', diagnostic_inventory='second')),
    ('recovery_diagnostic', dict(recovery_completion='completed', completion_inventory='inventory',
                                 recovery_diagnostic='diagnostic', diagnostic_inventory='second')),
    ('evaluation_parent', dict(evaluation_parent='recovery', evaluation_inventory='inventory')),
    ('data_root', dict(evaluation_parent='recovery', evaluation_inventory='inventory')),
])
def test_supervision_rejects_nested_output_before_any_write(tmp_path, immutable, profile):
    from fedcore.experiments.cv_sparse_supervision import supervise

    inputs = {key: tmp_path / name for key, name in profile.items()}
    inputs['data_root'] = tmp_path / 'data'
    parent = inputs[immutable]
    parent.mkdir()
    manifest = tmp_path / 'source.json'
    manifest.write_text('{}')
    with pytest.raises(ValueError, match='disjoint'):
        supervise(**inputs, output_root=parent / 'new' / 'output', manifest=manifest)
    assert list(parent.iterdir()) == []
