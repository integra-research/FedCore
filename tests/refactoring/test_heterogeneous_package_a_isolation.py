"""Test isolation and the environment control without loading models or reading CIFAR-10."""
import json

import pytest

from scripts import finish_heterogeneous_package_a as finish
from scripts import package_a_report_prefix as prefix


def write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_cpu311_requires_complete_control_and_unique_positions():
    from scripts.verify_package_a_cpu311 import ORDER, SECONDS, matches
    metric = dict(rows=4000, accuracy=.94125, cross_entropy=.225)
    assert ORDER == (1, 2, 3, 8) and SECONDS == 900 - 566
    assert matches(metric, metric)
    for bad in (None, dict(metric, rows=3999), dict(metric, accuracy=.941), dict(metric, cross_entropy=.225000001)):
        assert not matches(metric, bad)


def test_report_single_use_and_shared_budget(tmp_path, monkeypatch):
    old = tmp_path / "run"
    old.mkdir()
    selection = {"packages": {str(i): {} for i in range(9)}}
    records = [{"manifest_sha": "0"}, {"manifest_sha": "1"}]
    monkeypatch.setattr(finish, "check_report_prefix", lambda _: (
        {"source_files": {}, "stage": "a_report"}, selection, records, records[:1]))
    monkeypatch.setattr(finish, "_revision", lambda: "fixed")
    monkeypatch.setattr(finish, "_source_files", lambda stage: {})
    monkeypatch.setattr(finish, "_verify_source", lambda plan: None)
    monkeypatch.setattr(finish, "verify_job", lambda *args: {"key": args[2]})
    calls = []

    def worker(file, work, deadline):
        plan = json.loads(file.read_text())
        assert plan["uuid"] is None and plan["gpu_observer"] is None and plan["stage"] == "a_report"
        assert plan["hard_deadline"] == deadline == plan["outer_deadline"]
        calls.append((plan["single_report"], plan["position"], deadline))

    monkeypatch.setattr(finish, "_run_child", worker)
    finish.finish(old)
    with pytest.raises(FileExistsError):
        finish.finish(old)
    info = json.loads((tmp_path / "run-report" / "protocol.json").read_text())
    assert info["deadline"] - info["started_at"] == pytest.approx(823)
    assert info["initial_seconds"] == 2462
    assert calls == [(str(i), i, info["deadline"]) for i in range(1, 9)]


@pytest.mark.parametrize("damage", ["none", "duplicate", "worker", "selection", "runtime", "deadline"])
def test_worker_binds_charge_process_input_and_score(tmp_path, damage):
    folder, old = tmp_path / "1", tmp_path / "a_report" / "work"
    work = folder / "work"
    for path in (work, old):
        path.mkdir(parents=True)
        write(path / "runtime.json", {"gpu": None})
        write(path / "data.json", {"data": 1})
    plan = dict(source_revision="code", source_files={}, uuid=None, hard_deadline=12, outer_deadline=12,
                position=1, single_report="A", stage="a_report", inputs={"selection": prefix.SELECTION})
    if damage == "selection":
        plan["inputs"]["selection"] = "other"
    if damage == "deadline":
        plan["hard_deadline"] += 1
    if damage == "runtime":
        write(work / "runtime.json", {"gpu": "cuda"})
    write(folder / "plan.json", plan)
    score = dict(rows=4000, accuracy=.91, cross_entropy=.4)
    write(work / "result.json", dict(key="A", status="completed", score=score, pid=42, selection_sha256=prefix.SELECTION))
    write(work / "supervisor.json", dict(status="completed", terminated=False, returncode=0,
                                        owned_gone=True, peak_sampled_rss=28))
    write(work / "report.jsonl", dict(name="A", manifest_sha="A", quality=score))
    charge = json.dumps(dict(name="A", manifest_sha="A", role="Vreport", rows=4000)) + "\n"
    (work / "report-charges.jsonl").write_text(charge * (2 if damage == "duplicate" else 1))
    write(work / "resources.jsonl", dict(gpu=None, members=[dict(pid=10 if damage == "worker" else 42, created_at=55)]))
    args = (tmp_path, folder, "A", {"packages": {"dense": {}, "A": {}}}, 12, {}, "code")
    if damage == "none":
        assert prefix.verify_job(*args)["worker"] == [42, 55]
    else:
        with pytest.raises(ValueError):
            prefix.verify_job(*args)
