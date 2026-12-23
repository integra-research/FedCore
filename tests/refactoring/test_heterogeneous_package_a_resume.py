"""One interrupted cost prefix, one extra quality charge, no second recovery."""
import json
from types import SimpleNamespace

import pytest

from fedcore.experiments import heterogeneous_package_a_resume as resume
from fedcore.experiments.heterogeneous_package_a_checks import A_GPU, _check_charge
from scripts import run_heterogeneous_local as supervisor
from scripts import run_heterogeneous_package_a as runner


def test_ordinary_desktop_context_is_ignored_but_external_compute_and_low_memory_stop():
    assert set(A_GPU) <= supervisor.BACKGROUND_CONTEXT_STAGES
    gpu = dict(pid_births={42: 123.}, free_bytes=13 * supervisor.GIB, compute={})
    assert supervisor._gpu_blocked(gpu, {}, set(), allow_background_contexts=False)
    assert not supervisor._gpu_blocked(gpu, {}, set(), allow_background_contexts=True)
    gpu["compute"] = {"pid_42_compute": 1.}
    assert supervisor._gpu_blocked(gpu, {}, set(), allow_background_contexts=True)
    gpu.update(compute={}, free_bytes=supervisor.GIB)
    assert supervisor._gpu_blocked(gpu, {}, set(), allow_background_contexts=True)


def test_partial_prefix_rescore_is_exactly_once_and_cannot_recover(monkeypatch, tmp_path):
    from fedcore.algorithm.heterogeneous import backend
    from fedcore.experiments import heterogeneous_runtime

    first = SimpleNamespace(fingerprint=resume.FIRST)
    data = SimpleNamespace(roles=SimpleNamespace(sha256="abc"), search_batches=lambda: iter(()))
    cv = SimpleNamespace(space=None, data=data, evaluate=lambda *_: pytest.fail("No SGD or export allowed"))
    adapter = resume.ContinueExact(cv, tmp_path)
    (adapter.original / "artifact").mkdir(parents=True)
    for name in ("model.onnx", "manifest.json"):
        (adapter.original / "artifact" / name).write_bytes(b"placeholder")
    events = [dict(event=f"sgd_{event}", updates=i)
              for i in range(1, 201) for event in ("attempted", "completed")]
    events.extend((dict(event="export_charged", artifact="artifact"),
                   dict(event="quality_charged", artifact="artifact", role="Vsearch", rows=4000)))
    original = adapter.original / "progress.jsonl"
    original.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    monkeypatch.setattr(resume, "PREFIX", resume.sha(original))
    meta = SimpleNamespace(manifest_sha256=resume.MANIFEST, package_bytes=22)
    monkeypatch.setattr(backend, "inspect_deployment_files", lambda p: meta)
    monkeypatch.setattr(backend, "load_deployment", lambda p: "loaded")
    calls = []

    def score(runner, _batches, *, expected_rows, deadline):
        calls.append((runner, expected_rows))
        return dict(rows=expected_rows, accuracy=.94, cross_entropy=.24)

    monkeypatch.setattr(heterogeneous_runtime, "evaluate_loaded", score)
    output = tmp_path / resume.FIRST
    end = resume.time.perf_counter() + 120.
    with pytest.raises(ValueError, match="catalog changed"):
        adapter.evaluate(SimpleNamespace(fingerprint="other"), output, end)
    error, row = adapter.evaluate(first, output, end)
    assert not error and row["quality"]["rows"] == 4000
    assert _check_charge(output, 200)["vsearch_charged"] == 8000
    with pytest.raises(ValueError, match="twice"):
        adapter.evaluate(first, output, end)
    assert calls == [("loaded", 4000)] and resume.sha(original) == resume.PREFIX
    log = output / "progress.jsonl"
    log.write_bytes(log.read_bytes().replace(b"attempted", b"completed", 1))
    with pytest.raises(ValueError, match="prefix"):
        _check_charge(output, 200)


def test_controller_cannot_reset_time_or_start_pilot_on_continuation(tmp_path, monkeypatch):
    old = tmp_path / "interrupted"
    old.mkdir()
    new = tmp_path / "interrupted-continuation"
    args = SimpleNamespace(output=new, resume_exact_from=old, checkpoint=old, data_root=old,
                           uuid="GPU-00000000-0000-0000-0000-000000000000")
    monkeypatch.setattr(runner, "_revision", lambda: "fixed")
    monkeypatch.setattr(runner, "_check_location", lambda root: None)
    monkeypatch.setattr(runner, "validate_interruption", lambda *args: {"seconds_charged": 744})
    monkeypatch.setattr(runner, "_source_files", lambda stage: {})
    monkeypatch.setattr(runner, "_verify_source", lambda plan: None)
    monkeypatch.setattr(runner, "_adopt", lambda *args: {})
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=lambda: 500.))
    monkeypatch.setattr(runner, "require_time", lambda end, **kwargs: None)
    monkeypatch.setattr(runner, "_advance", lambda *args: None)
    starts = []

    def job(plan_path, work, deadline):
        plan = runner._read_receipt(plan_path)
        assert plan["outer_deadline"] == 500 + 7200 - 744
        assert plan["allow_background_gpu_contexts"] == (plan["stage"] in A_GPU)
        starts.append((plan["stage"], deadline - 500))
        work.mkdir()
        runner.publish(work / "result.json", {})

    monkeypatch.setattr(runner, "_run_child", job)
    runner.run(args)
    assert runner._read_receipt(new / "summary.json")["elapsed"] == 744
    with pytest.raises(FileExistsError):
        runner.run(args)
    assert starts == [("a_exact", 1656), ("a_series", 3000), ("a_report", 900)]
    with pytest.raises(FileNotFoundError):
        resume.validate_interruption(old, args.uuid, old, old, {})
