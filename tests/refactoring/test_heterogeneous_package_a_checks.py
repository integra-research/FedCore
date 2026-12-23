"""Controller limits and independent checks for the five local package A workers."""
from itertools import product
import json
from types import SimpleNamespace

import pytest

from fedcore.algorithm.pruning.sparse.cv_channels import BLOCK_PATHS
from fedcore.experiments import heterogeneous_package_a_checks as checks
from fedcore.experiments.heterogeneous_local import publish
from scripts import run_heterogeneous_package_a as runner


def test_archived_controls_use_vsearch_correct_counts():
    # Report scores use the same package hashes, but different rows.
    assert checks.CONTROLS["uniform_SVD_Q"][-1] == 3751 / 4000
    assert checks.CONTROLS["uniform_P_SVD_Q"][-1] == 3735 / 4000


def test_unsupported_provider_is_charged_but_bad_integrity_still_stops(monkeypatch, tmp_path):
    from fedcore.algorithm.heterogeneous import backend
    from fedcore.experiments import heterogeneous_local as local

    manifest = tmp_path / "manifest.json"
    publish(manifest, {})
    monkeypatch.setattr(local, "_check_artifact", lambda _: manifest)
    monkeypatch.setattr(backend, "load_deployment", lambda _: (_ for _ in ()).throw(NotImplementedError()))
    kwargs = dict(max_finalists=9, optional_load_errors=(NotImplementedError,))
    assert local.report_deployments(None, {"a": {}}, tmp_path, 1, **kwargs) == {"a": None}
    assert json.loads((tmp_path / "report-charges.jsonl").read_text())["rows"] == 4000
    assert json.loads((tmp_path / "unavailable.jsonl").read_text())["name"] == "a"
    monkeypatch.setattr(local, "_check_artifact", lambda _: (_ for _ in ()).throw(ValueError("Changed file")))
    with pytest.raises(ValueError, match="Changed file"):
        local.report_deployments(None, {"b": {}}, tmp_path, 1, **kwargs)
    assert len((tmp_path / "report-charges.jsonl").read_text().splitlines()) == 1


def _cell(i, pair):
    genes = []
    for path in BLOCK_PATHS:
        channels, rank = dict(zip(("layer1.0", "layer2.1"), pair)).get(path, (None, None))
        genes.append(dict(aliases=[path], recipe=dict(keep_channels=channels, rank=rank, ptq=False)))
    return dict(attempt_id=i, fitness=[i, 1], quality_accepted=i > 1, genotype=dict(genes=genes))


@pytest.mark.parametrize("bad", ["duplicate", "changed_block", "changed_rank", "ineligible", "missing"])
def test_pairwise_oracle_rejects_mismatched_cells_and_ineligible_points(bad):
    choices = product(((None, None), (32, None), (None, 14)), ((None, None), (64, None), (None, 28)))
    rows = [_cell(i, pair) for i, pair in enumerate(choices, start=1)]
    table = dict(trace=rows, front=[rows[1]])
    checks._check_cells(table)
    if bad == "duplicate":
        rows[1]["genotype"] = rows[0]["genotype"]
    elif bad == "changed_block":
        rows[-1]["genotype"]["genes"][-1]["recipe"]["rank"] = 14
    elif bad == "changed_rank":
        rows[0]["genotype"]["genes"][0]["recipe"]["rank"] = 16
    elif bad == "ineligible":
        table["front"] = [rows[0]]
    else:
        rows.pop()
    with pytest.raises(ValueError):
        checks._check_cells(table)


def test_second_export_belongs_to_one_recovery_and_needs_both_quality_charges(tmp_path):
    publish(tmp_path / "receipt.json", dict(status="succeeded", sgd_attempted=1, sgd_completed=1))
    events = [dict(event="sgd_attempted", updates=1), dict(event="sgd_completed", updates=1)]
    variants = ("artifact", "placement")
    for artifact in variants:
        events.extend((dict(event="export_charged", artifact=artifact),
                       dict(event="quality_charged", role="Vsearch", rows=4000, artifact=artifact)))
    for count in (len(events), len(events) - 1):
        (tmp_path / "progress.jsonl").write_text("\n".join(map(json.dumps, events[:count])), encoding="utf-8")
        if count == len(events):
            checks._check_charge(tmp_path, 1, variants)
        else:
            with pytest.raises(ValueError, match="accounting"):
                checks._check_charge(tmp_path, 1, variants)


@pytest.mark.parametrize("failure", ["none", "incomplete", "changed", "expired"])
def test_fixed_controller_owns_clock_and_never_renews_a_failed_stage(tmp_path, monkeypatch, failure):
    clock = [1000.]
    monkeypatch.setattr(runner, "_check_location", lambda root: None)
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(runner, "require_time", lambda end, reserve=0: (
        pytest.fail("Clock check reached unexpectedly") if clock[0] + reserve >= end else None))
    monkeypatch.setattr(runner, "_revision", lambda: "abc")
    monkeypatch.setattr(runner, "_source_files", lambda stage: {"x": "y"})
    monkeypatch.setattr(runner, "_verify_source", lambda plan: None)
    root = tmp_path / "result"
    called = []

    def fake_child(plan_path, work, deadline):
        plan = runner._read_receipt(plan_path)
        stage = plan["stage"]
        called.append((stage, deadline))
        assert plan["hard_deadline"] == deadline
        assert (plan["uuid"] is not None) == (stage in checks.A_GPU)
        assert plan["allow_background_gpu_contexts"] == (stage in checks.A_GPU)
        assert "allow_background_contexts" not in plan
        assert plan["outer_deadline"] == 8200.
        assert all(runner.sha(plan[k]) == v for k, v in plan["inputs"].items())
        work.mkdir()
        result = dict(status="completed")
        if stage == "a_pilot":
            result["gate"] = {"ready_for_search": True}
            publish(work / "pilot.json", result)
        if stage == "a_exact":
            result["charged"] = 8 if failure == "incomplete" else 9
            publish(work / "exact-table.json", {})
            if failure == "expired":
                raise TimeoutError("Absolute deadline")
        if stage == "a_series":
            publish(work / "selection.json", {})
            result.update(charged=24, selection_sha256=runner.sha(work / "selection.json"))
            if failure == "changed":
                (work / "selection.json").write_text("null", encoding="utf-8")
        publish(work / "supervisor.json", dict(status="completed", returncode=0, owned_gone=True))
        publish(work / "result.json", result)
        clock[0] += 60.

    monkeypatch.setattr(runner, "_run_child", fake_child)
    params = SimpleNamespace(output=root, checkpoint=tmp_path, data_root=tmp_path,
                             uuid="GPU-00000000-0000-0000-0000-000000000000")
    if failure == "none":
        runner.run(params)
        assert runner._read_receipt(root / "summary.json")["status"] == "completed"
        assert called == list(zip(checks.A_STAGES, [1900., 3460., 3460., 4180., 2140.]))
    else:
        with pytest.raises((ValueError, TimeoutError)):
            runner.run(params)
        assert (root / "failure.json").exists() and not (root / "summary.json").exists()
        assert [x[0] for x in called] == list(checks.A_STAGES[:4 if failure == "changed" else 3])
