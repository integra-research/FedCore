"""Contract tests only. No CIFAR images, CUDA, training or held-out evaluations."""
import json
import time
from types import SimpleNamespace

import pytest

from fedcore.experiments import heterogeneous_package_c as c
from fedcore.experiments.heterogeneous_local import repeat_ok, sha, publish
from fedcore.experiments.heterogeneous_package_c_selection import select
from scripts import run_heterogeneous_package_c as runner
from scripts.run_heterogeneous_local import C_GPU, GPU_STAGES, BACKGROUND_CONTEXT_STAGES


def test_order_and_budget():
    spec = c.profile()
    order = c.schedule(spec)
    assert len(set(order)) == len(order) == 12
    assert order[:4] == [(31001, k) for k in ("503-D", "503-E0", "601-E0", "601-D")]
    assert order[4:8] == [(31002, k) for k in ("503-E0", "503-D", "601-D", "601-E0")]
    assert set(C_GPU) <= GPU_STAGES & BACKGROUND_CONTEXT_STAGES
    assert "c_report" not in GPU_STAGES
    limits = spec["maxima"]
    windows = spec["seconds"]
    assert sum(windows[k] for k in ("c0", "report")) + 3 * (
        windows["c_train"] + windows["controls"] + windows["c_fixed"] + 4*windows["c_arm"]) == 54000
    assert limits["total_sgd"] == 3*(80*313 + (11+9+3+4*24)*200)
    assert limits["Vsearch"] == 3*(13+9+3+4*24)*4000
    assert limits["Vreport"] == 3*(7+4*3)*4000
    assert set(c.frozen_recipes(spec)) == {"D01", "D02", "D12", "E24", "E16"}


def test_inclusive_pilot_repeat_and_forecast():
    a = dict(bytes=10, quality=dict(accuracy=.941, cross_entropy=.2, rows=4000))
    b = dict(bytes=10, quality=dict(accuracy=.939, cross_entropy=.2+.002, rows=4000))
    assert repeat_ok(a, b, a["quality"])
    b["quality"]["accuracy"] -= .00025
    assert not repeat_ok(a, b, a["quality"])
    assert c.projected_seconds([70], 70) is None
    assert c.projected_seconds([70, 90, 110, 130, 150], 150) == 1710
    assert c.projected_seconds([70, 90, 110, 130, 150] + [900]*5, 900) == 2360


def test_receipt_identity_and_incomplete_step(tmp_path):
    study = dict(profile=c.profile(), source_files={}, source_revision="rev", data_root="data",
                 uuid="GPU", tapes={"31001": "t"}, data=c.DATA_SHA256, roles=c.ROLES_SHA256,
                 calibration=c.CALIBRATION_SHA256, started_at=10, deadline=10000)
    publish(tmp_path / "study.json", study)
    model = tmp_path / "M0"
    model.mkdir()
    publish(model / "training.json", dict(seed=31001))
    (model / "baseline.pt").write_bytes(b"fixture")
    trained = dict(seed=31001, checkpoint_sha=sha(model / "baseline.pt"), training_sha=sha(model / "training.json"),
                   epochs=80, updates=25040, study_sha=sha(tmp_path / "study.json"), tape="t")
    publish(tmp_path / "result.json", trained)
    plan = dict(seed=31001, stage="c_fixed", uuid="GPU", cpu311=False, source_revision="rev",
                source_files={}, data_root="data", inputs={"study": trained["study_sha"]},
                study=tmp_path / "study.json", trained=tmp_path / "result.json",
                started_at=11, hard_deadline=611, gpu_observer="nvml")
    c.verify_job(plan)
    for wrong in ({"seed": 31002}, {"data_root": "new"}, {"hard_deadline": 612}, {"uuid": None}):
        with pytest.raises(ValueError):
            c.verify_job(dict(plan, **wrong))
    (tmp_path / "result.json").write_text(json.dumps(dict(trained, tape="x")))
    with pytest.raises(ValueError, match="recovery tape"):
        c.verify_job(plan)
    (tmp_path / "result.json").write_text(json.dumps(trained))
    (model / "baseline.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="M0"):
        c.verify_job(plan)
    (tmp_path / "partial").write_text('["sgd_attempted",1,1.0]\n["sgd_attempted",2,2.0]\n')
    with pytest.raises(ValueError, match="step"):
        runner.verify_steps(tmp_path / "partial")


def test_report_distinguishes_files_not_genotypes_and_forbids_reselection():
    def row(key):
        return dict(manifest_sha=key, model_sha=key, manifest=key, canonical_attempt_key="common", bytes=100,
                    quality=dict(accuracy=.94, cross_entropy=.2, rows=4000))
    fixed = dict(S0=row("base"), DR=row("recovered"), D01=row("same"), D02=row("same"))
    record = dict(fixed=fixed, arms={}, selection=select(fixed, {}))
    models = {"31001": record}
    assert list(runner.package_index(models)) == ["base", "recovered", "same"]
    with pytest.raises(ValueError, match="different files"):
        runner.package_index({**models, "31002": record})
    record["selection"]["fixed_best"]["primary"] = "D12"
    with pytest.raises(ValueError, match="Slots"):
        runner.package_index(models)


def test_no_report_access_before_complete_seal(tmp_path):
    publish(tmp_path / "seal.json", dict(selection_sha="wrong"))
    publish(tmp_path / "selection.json", {})
    with pytest.raises(ValueError, match="seal"):
        runner.replay(tmp_path, time.perf_counter()+5)
    with pytest.raises(FileExistsError):
        publish(tmp_path / "selection.json", {"new": 1})
    assert not (tmp_path / "report").exists()


def test_placement_receives_new_window_but_no_second_recovery(tmp_path, monkeypatch):
    from fedcore.algorithm import heterogeneous
    from fedcore.experiments import heterogeneous_local as local, heterogeneous_pilot as source

    calls = []
    marker = tmp_path / "active-request.json"
    monkeypatch.setattr(heterogeneous, "genotype_payload", lambda g: g)
    monkeypatch.setattr(source, "fixed_genotypes", lambda _, names: {n: n for n in names})

    def evaluate(workflow, folder, end, **kwargs):
        assert c.read(marker)["deadline"] == end
        calls.append((folder.name, kwargs["recover"]))
        row = dict(seconds=.01, bytes=100, quality=dict(cross_entropy=.1, accuracy=.98, rows=4000))
        if workflow == "Q_only":
            assert c.read(marker)["name"] == "Q_only"
            second = kwargs["next_export"]()
            assert end <= second <= time.perf_counter() + 100
            assert c.read(marker) == dict(name="Q_only_placement", deadline=second)
            row["placement"] = dict(seconds=.01)
        return None, row

    cv = SimpleNamespace(compile=str, placement_variant=str, evaluate=evaluate, space=None,
                         data=SimpleNamespace(roles=SimpleNamespace(sha256="test")), model_sha="new")
    result = local.run_pilot(cv, tmp_path, time.perf_counter()+2400, cycle_seconds=100,
                             placement_seconds=100, charge_before_compile=True)
    assert result["model_sha"] == "new" and not marker.exists()
    assert len(calls) == 12 and sum(recover for _, recover in calls) == 11
    assert [s for s, _ in calls].count("Q_only") == 1
