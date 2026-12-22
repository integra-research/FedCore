"""Audit this interrupted series from immutable files; no ML/CUDA imports.

Run with Python 3.10+ from any directory. This is an evidence replay, never a
numerical experiment/resume command. It writes only analysis/audit.json and
analysis/reviewed-report.json alongside this script.
"""
from collections import Counter
import datetime
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(f'Invalid independent M0 evidence: {detail}')


def verified_inputs(destination):
    """Materialize only the pinned raw files. Never execute archived scripts."""
    manifest = ROOT / 'manifest.json'
    archive = ROOT / 'frozen-inputs.zip'
    require(sha(manifest) == '36b658e06e57daeb60c9d81cf803890c26e8639109748c98065aeeb6274fde54', 'manifest.json')
    require(sha(archive) == '104f02338cf6cd92efa856dc21b5e3caf90d6635a179fac7c8f8523f66c981b0', 'frozen-inputs.zip')
    files = json.loads(manifest.read_bytes())['files']
    stop = 'validation/user-requested-stop.json'
    require(sha(ROOT / stop) == files[stop]['sha256'], stop)
    require(not (RAW / 'global_seal.json').exists()
            and not any(RAW.rglob('*.npz')) and not any(RAW.rglob('*.pt')), 'unexpected saved models')
    with ZipFile(archive) as source:
        for name, metadata in files.items():
            if not name.startswith('raw/'):
                continue
            path = ROOT / name
            data = path.read_bytes() if path.exists() else source.read(name)
            require(len(data) == metadata['bytes'] and
                    hashlib.sha256(data).hexdigest() == metadata['sha256'], name)
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


def audit():
    with TemporaryDirectory() as work:
        verified_inputs(Path(work))
        return _audit(Path(work) / 'raw')


def _audit(raw):
    def read(name):return json.loads((raw/name).read_text(encoding='utf-8'))
    def journal(name):
        rows=[]
        for number,line in enumerate((raw/name).read_text(encoding='utf-8').splitlines(),1):
            try:rows.append(json.loads(line))
            except json.JSONDecodeError as error:raise ValueError(f'{name}:{number}: torn evidence') from error
        return rows

    packet=read('control/launch-packet.json');guard=read('control/series-1-budget-guard.json')
    closure=read('control/interruption-closure.json');budget=read('control/manual-export-budget.json')
    manifest=read('control/source-manifest.json');protocol=read('protocol.json')
    inventory=read('independent-file-inventory.json')['files']
    for name,meta in inventory.items():
        path=raw/name
        require(path.resolve().is_relative_to(raw.resolve()) and path.is_file(), name)
        require(sha(path)==meta['sha256'] and path.stat().st_size==meta['bytes'], name)
    for name,value in packet['external_files_sha256'].items():require(sha(raw/'control'/name)==value, name)
    require(sha(raw/'control/source-manifest.json')==packet['source_manifest_sha256'], 'source manifest checksum')
    require(manifest['source_commit']==packet['source_commit']=='a23bc9ecf43d05e468ecf40979a5425873772b18', 'source revision')
    canonical=lambda obj:hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    require(canonical(protocol)==manifest['protocol_sha256']==packet['protocol_sha256'], 'protocol digest')
    roles=read('workers/manifest/data_roles.json')
    require(roles==read('workers/baseline_M1/data_roles.json'), 'role assignments between workers')
    expected={'train':40000,'calibration':1000,'search_validation':4000,'report_validation':5000}
    seen=set()
    for name,count in expected.items():
        values=roles[name];require(len(values)==len(set(values))==count, 'role cardinality')
        require(not seen.intersection(values), 'disjoint roles');seen.update(values)
    require(seen==set(range(50000)) and roles['seed']==140100, 'partition or seed')
    require(canonical(roles)==read('data_manifest.json')['roles_sha256'], 'data role digest')
    master=journal('ledger.jsonl');worker=journal('workers/baseline_M1/ledger.jsonl')
    updates=[r for r in worker if r['event']=='baseline_update']
    epochs=[r for r in worker if r['event']=='baseline_epoch']
    require([r['update'] for r in updates]==list(range(1,len(updates)+1)), 'update sequence')
    require([r['epoch'] for r in epochs]==list(range(1,len(epochs)+1)), 'epoch sequence')
    for r in updates:
        require(r['epoch']==(r['update']-1)//313+1, 'update epoch')
        require(r['batch_index']==(r['update']-1)%313, 'batch index')
        require(r['rows']==(64 if r['batch_index']==312 else 128), 'batch rows')
        require(math.isfinite(r['cross_entropy']) and r['cross_entropy']>=0, 'training loss')
        require(r['model']=='M1', 'baseline id')
    require(all(r['updates']==313*r['epoch'] for r in epochs), 'updates per epoch')
    require(len(updates)==closure['confirmed_counts']['baseline_M1']['baseline_update']==3521, 'confirmed update count')
    require(len(epochs)==11 and updates[-1]['epoch']==12, 'last epoch')
    require(all(a['timestamp']<b['timestamp'] for a,b in zip(updates,updates[1:])), 'monotonic update times')
    event_counts=Counter(r['event'] for r in master+worker+journal('workers/manifest/ledger.jsonl'))
    for name in ('candidate_charged','recovery_update','latency_pair','evaluation_batch','evaluation_progress'):
        require(event_counts[name]==0, name)
    require(not (raw/'global_seal.json').exists() and not list(raw.rglob('*.npz')) and not list(raw.rglob('*.pt')), 'unexpected saved models')
    require({r['worker'] for r in master if r['event']=='child_started'}=={'manifest','baseline'}, 'unexpected worker')
    require(guard['returncode']==-15 and guard['within_authorized_window'], 'guard exit status or deadline')
    require(closure['remaining_live_owned_processes']==0, 'unresolved child processes')
    require(closure['new_numerical_launches']==0, 'unreported launch')
    require(budget['additional_numerical_launches']==0 and budget['manual_close_within_14_minutes'] and budget['within_original_8_hours'], 'manual close budget')
    require(not budget['outer_guard_covered_export'], 'incorrect guard coverage')
    supervision=journal('control/series-1-supervision.jsonl')
    multi=[r for r in supervision if r.get('gpu') is not None and len(r['gpu'])>1]
    require(multi and multi[0]['elapsed_seconds']==closure['first_multiple_gpu_seconds'], 'first concurrent GPU observation')
    require(len(multi)==closure['multiple_gpu_observations']==173, 'concurrent GPU observations')
    require(all(r['stop_reason'] is None for r in multi), 'unexpected guard decision')
    preservation=read('control/postrun-preservation.json')
    require(preservation['old_files_verified']==1762 and preservation['new_package_files_verified']==325 and preservation['new_wheel_verified'], 'preservation receipt')
    installed=read('control/installed-checks-receipt.json')
    require(installed['installed_cpu_checks_passed'] and installed['dependencies_match'] and not installed['gpu_started'], 'CPU install receipt')
    require('468 passed' in (raw/'control/installed-cpu-tests.log').read_text(encoding='utf-8'), 'CPU test log')
    launch=packet['launch_monotonic']
    progress={int(r['timestamp']-launch):r for r in updates}
    progress_rows=[{'seconds':r['timestamp']-launch,'minutes':(r['timestamp']-launch)/60,
        'updates':r['update'],'epoch':r['epoch'],'training_ce':r['cross_entropy']} for r in progress.values()]
    telemetry_rows=[{'seconds':r['elapsed_seconds'],'minutes':r['elapsed_seconds']/60,
        'gpu_rows':len(r['gpu']) if r.get('gpu') is not None else None,
        'gpu_total_mib':sum(x['used_bytes'] for x in r['gpu'])/1024**2 if r.get('gpu') is not None else None,
        'tree_rss_mib':r['tree_rss_bytes']/1024**2 if r.get('tree_rss_bytes') is not None else None} for r in supervision]
    phases=[{'stage':'Разбиение и допуск','status':'Завершено','done':1,'planned':1,'unit':'стадия'},
        {'stage':'Независимые M0','status':'M1 прервана; M2/M3 не начаты','done':0,'planned':3,'unit':'готовые модели'},
        {'stage':'Обновления исходных моделей','status':'Подтверждённый префикс','done':len(updates),'planned':75120,'unit':'обновления SGD'},
        {'stage':'Фиксированные контроли','status':'Не начаты','done':0,'planned':12,'unit':'траектории'},
        {'stage':'Random / Evo','status':'Не начаты','done':0,'planned':18,'unit':'поиски'},
        {'stage':'Оплаченные кандидаты','status':'Не начаты','done':0,'planned':576,'unit':'попытки'},
        {'stage':'Восстановление','status':'Не начато','done':0,'planned':117600,'unit':'обновления SGD'},
        {'stage':'Измерения скорости','status':'Не начаты','done':0,'planned':7560,'unit':'пары; верхний предел'}]
    summary={'status':'interrupted_infrastructure','source_commit':manifest['source_commit'],
        'protocol_sha256':manifest['protocol_sha256'],'wheel_sha256':manifest['wheel_sha256'],
        'launch_utc':packet['launch_utc'],'guard_seconds':guard['elapsed_seconds'],
        'launch_to_export_closed_seconds':budget['launch_to_export_closed_seconds'],
        'manual_close_seconds':budget['manual_close_after_guard_seconds'],
        'first_multiple_gpu_seconds':multi[0]['elapsed_seconds'],
        'guard_stop_delay_from_multiple_seconds':guard['elapsed_seconds']-multi[0]['elapsed_seconds'],
        'multiple_gpu_observations':len(multi),'confirmed_baseline_updates':len(updates),
        'completed_epochs_M1':len(epochs),'last_started_epoch_M1':updates[-1]['epoch'],
        'training_row_presentations':sum(r['rows'] for r in updates),'completed_independent_M0':0,
        'searches_started':0,'charged_attempts':0,'recovery_updates':0,'evaluation_rows':0,'timing_pairs':0,
        'Random_vs_Evo_delta_ce':None,'test_top1':None,'speedup':None,
        'peak_tree_rss_bytes':guard['peak_tree_rss_bytes'],
        'peak_total_gpu_used_bytes_includes_foreign':guard['peak_gpu_used_bytes'],
        'raw_report_status_is_stale':read('report.json')['status']=='started',
        'postrun_old_files_verified':1762,'postrun_package_files_verified':325,
        'original_inventory_files_verified':len(inventory),'live_owned_processes_after':0,
        'new_numerical_repeats':0,'gpu_exclusivity_verified':False,
        'primary_panel_complete':False,'main_result_available':False,
        'preparation_checks':{'windows_main_passed':395,'windows_skipped':20,'windows_facade_passed':53,
            'installed_linux_passed':468,'modules':18}}
    user_stop=json.loads((ROOT/'validation/user-requested-stop.json').read_text(encoding='utf-8'))
    require(user_stop['remaining_live_owned_processes']==[] and user_stop['new_numerical_launches']==0, 'owner stop receipt')
    summary.update(cluster_stopped_by_user=True,cluster_stop_utc=user_stop['utc'])
    queries={}
    rows_by_id={'progress':progress_rows,'telemetry':telemetry_rows,'stages':phases,
        'epochs':[{'epoch':r['epoch'],'updates':r['updates'],'seconds':r['timestamp']-launch,'next_lr':r['next_lr']} for r in epochs],
        'summary':[summary]}
    paths={'progress':'workers/baseline_M1/ledger.jsonl','epochs':'workers/baseline_M1/ledger.jsonl',
        'telemetry':'control/series-1-supervision.jsonl','stages':'control/interruption-closure.json','summary':'control/manual-export-budget.json'}
    for name,rows in rows_by_id.items():
        relative=paths[name]
        source_files=[relative]
        if name=='summary':
            source_files += ['control/interruption-closure.json','control/source-manifest.json',
                'control/postrun-preservation.json','control/installed-checks-receipt.json',
                'control/installed-cpu-tests.log','control/series-1-budget-guard.json',
                'workers/baseline_M1/ledger.jsonl','control/series-1-supervision.jsonl']
        if name=='stages':source_files += ['protocol.json','workers/baseline_M1/ledger.jsonl']
        queries[name]={'rows':rows,'methods':[{'language':'Python','code':'Run replay.py; every assertion must pass. Progress uses the last confirmed update in each integer second; full raw records remain in ledger.jsonl. No GPU or model execution.'}],
            'source':{'label':f'PR #140 · {relative}','kind':'local-experiment-evidence','classification':'observed',
                'files':[f'results/independent-m0-a100-2026-10-30/raw/{path}' for path in source_files],
                'executedAt':budget['export_closed_utc'],
                'evidenceFlow':[{'title':'Источник '+str(i+1),'detail':path+'; SHA256 '+sha(raw/path)} for i,path in enumerate(source_files)]+[
                    {'title':'Проверка','detail':'replay.py проверяет хеши, непрерывность SGD, непересечение ролей, отсутствие поиска и оценок; значения без моделей/CUDA.'}],
                'caveats':['Серия прервана; частичное обучение не измеряет итоговое качество.',
                    'NVML использует PID хоста; прежняя проверка ошибочно отбрасывала недоступные PID.',
                    'Нулевые счётчики означают отсутствие запуска, не нулевую точность или нулевой эффект.'],
                'metricDefinitions':[{'label':'Подтверждённые обновления SGD','definition':'Записи baseline_update с непрерывными номерами; только завершённые optimizer.step.',
                    'componentIds':['run-progress','stages','opening','methodology']},
                    {'label':'GPU-процессы','definition':'Число сырых строк NVML без фильтрации через пространство PID контейнера.',
                     'componentIds':['gpu-contexts','incident','opening']} ]}}
        if name=='summary':
            stop_ref='results/independent-m0-a100-2026-10-30/validation/user-requested-stop.json'
            queries[name]['source']['files'].append(stop_ref)
            queries[name]['source']['evidenceFlow'].append({'title':'Остановка владельцем',
                'detail':stop_ref+'; SHA256 '+sha(ROOT/'validation/user-requested-stop.json')})
    snapshot={'surface':'report','title':'Сравнение Random/Evo прервано до поиска: контроль GPU пропустил второй процесс',
        'generatedAt':user_stop['utc'],'status':'reviewed','filters':[],
        'report':{'asOf':'2026-10-30'},'queries':queries}
    dest=ROOT/'analysis';dest.mkdir(exist_ok=True)
    # The published snapshots used CRLF on Windows. Be byte-stable on Linux too.
    expected = json.loads((ROOT / 'manifest.json').read_bytes())['files']
    for name, value in (('audit.json', summary), ('reviewed-report.json', snapshot)):
        serialized = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
        payload = serialized.replace('\n', '\r\n').encode('utf-8')
        require(hashlib.sha256(payload).hexdigest() == expected['analysis/' + name]['sha256'], name)
        (dest / name).write_bytes(payload)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary

if __name__=='__main__':audit()
