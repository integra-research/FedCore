"""CPU regressions for the fixed D series. No training, dataset or Vreport loader."""
import json
import time
from types import SimpleNamespace

import pytest

from fedcore.algorithm.heterogeneous import cv
from fedcore.algorithm.heterogeneous.contracts import fingerprint
from fedcore.algorithm.heterogeneous.search import recipe_family
from fedcore.algorithm.low_rank.grammar_execution import NumericalFailure
from fedcore.algorithm.pruning.sparse.cv_channels import BLOCK_OUTPUTS, BLOCK_PATHS
from fedcore.experiments import heterogeneous_package_a as series
from fedcore.experiments.heterogeneous_local import PILOT_SEQUENCE, RECIPES, pilot_gate, publish, sha
from fedcore.experiments.heterogeneous_pilot import fixed_genotypes
from fedcore.experiments.heterogeneous_runtime import RecoveryConfig, recovery_tape


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def space(monkeypatch):
    # Only bypass structural model preparation. Sampling uses the real ordered G1 domains.
    monkeypatch.setattr(cv, "validate_space", lambda space: None)
    return SimpleNamespace(domains=tuple(cv.HeterogeneousDomain(name, tuple(sorted(choices, key=fingerprint)))
                                         for name, choices in cv.default_alternatives().items()))


def test_d_has_reproducible_start_and_sixteen_exact_single_block_substitutions(space):
    before = series.package_a_genotypes(space)
    assert before == series.package_a_genotypes(space, 307)
    other = series.package_a_genotypes(space, 308)
    assert len(before) == len(set(before)) == 24
    assert before[:3] == other[:3] and before[3:8] != other[3:8] and before[8:] == other[8:]
    assert [len({recipe_family(g.recipe) for g in item.genes}) for item in before[:8]] == [1] * 8
    ranks = (28, 28, 57, 57, 115, 115, 230, 230)
    for i, block in enumerate(BLOCK_PATHS):
        fixed, pruned, ptq = (item.genes[i] for item in before[:3])
        assert fixed.path == pruned.path == ptq.path == block
        assert fixed.recipe == cv.BlockRecipe(rank=ranks[i], ptq=True)
        assert ptq.recipe == cv.BlockRecipe(ptq=True)
        assert pruned.recipe.keep_channels == 3 * BLOCK_OUTPUTS[i] // 4
        assert pruned.recipe.ptq and pruned.recipe.rank is not None
        for attempt, parent, replacement in ((8 + i, 0, ptq), (16 + i, 1, fixed)):
            changes = [b for a, b in zip(before[parent].genes, before[attempt].genes) if a != b]
            assert changes == [replacement]


def test_d_keeps_controls_when_sample_contains_them(monkeypatch, space):
    from fedcore.experiments import heterogeneous_search_comparison as comparison

    original = series.package_a_genotypes(space)
    monkeypatch.setattr(comparison, "common_initial", lambda *args, **kwargs: original[3:8] + original[2::-1])
    assert series.package_a_genotypes(space) == original
    space.domains = tuple(reversed(space.domains))
    with pytest.raises(ValueError, match="catalog"):
        series.package_a_genotypes(space)


def _receipt(directory, genotype, size, ce, updates=200):
    """Tiny self-contained bytes with matching real G1 deployment metadata."""
    artifact = directory / "artifact"
    artifact.mkdir(parents=True)
    workflow = fingerprint(genotype)
    model = artifact / "model.onnx"
    model.write_bytes(b"x" * size)
    path = artifact / "manifest.json"
    selected = []
    for gene in genotype.genes:
        if gene.recipe.ptq:
            suffixes = ("conv1", "conv2.0", "conv2.1") if gene.recipe.rank else ("conv1", "conv2")
            selected.extend(gene.path + "." + suffix for suffix in suffixes)
    representation = dict(version=1, conv2_ranks=[gene.recipe.rank for gene in genotype.genes],
                          block_widths=[g.recipe.keep_channels or w for g, w in zip(genotype.genes, BLOCK_OUTPUTS)])
    publish(path, dict(schema="heterogeneous_deployment_v1", backend="onnxruntime", representation=representation,
                       model_sha256=sha(model), required_files=["model.onnx", "manifest.json"],
                       workflow_fingerprint=workflow, selected_conv_paths=selected, selected_conv_nodes=selected,
                       calibration_fingerprint=series.CALIBRATION_SHA256, recovery=dict(updates=updates)))
    row = dict(manifest=str(path), manifest_sha=sha(path), bytes=model.stat().st_size + path.stat().st_size,
               quality=dict(accuracy=.94, cross_entropy=ce, rows=4000), workflow=workflow, seconds=1.)
    publish(directory / "receipt.json", dict(status="succeeded", workflow_fingerprint=workflow,
            validation_identity=series.ROLES_SHA256 + ":Vsearch", validation_rows=4000,
            sgd_attempted=updates, sgd_completed=updates, **row))
    events = [dict(event=event, updates=i) for i in range(1, updates + 1)
              for event in ("sgd_attempted", "sgd_completed")]
    events.extend([dict(event="export_charged", artifact="artifact"),
                   dict(event="quality_charged", artifact="artifact", rows=4000, role="Vsearch")])
    (directory / "progress.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return row


@pytest.fixture
def run(space, tmp_path, monkeypatch):
    monkeypatch.setattr(series, "_weight_stats", lambda path: dict(parameter_count=5, weight_bytes=8))
    pilot, output = tmp_path / "pilot", tmp_path / "work"
    pilot.mkdir()
    output.mkdir()
    recipes = fixed_genotypes(space, RECIPES)
    publish(pilot / "recipes.json", {name: cv.genotype_payload(g) for name, g in recipes.items()})
    values = {"uniform_SVD_Q": (17000, .2), "uniform_P_SVD_Q": (12000, .21), "Q_only": (26000, .185)}
    rows = {name: _receipt(pilot / name, recipes[recipe], *values.get(recipe, (100000, .2)),
                           updates=0 if name == "S0" else 200)
            for name, recipe in PILOT_SEQUENCE}
    pilot_path = pilot / "pilot.json"
    publish(pilot_path, dict(rows=rows, model_sha=series.MODEL_SHA, status="completed",
                             roles_sha=series.ROLES_SHA256, gate=pilot_gate(rows)))
    fit = tuple(range(256))
    roles = SimpleNamespace(sha256=series.ROLES_SHA256, fit=fit)
    paid = []
    scores = {1: values["uniform_SVD_Q"], 2: values["uniform_P_SVD_Q"], 3: values["Q_only"],
              9: (17100, .19), 10: (10000, .3), 20: (11000, .22)}

    def compile_d(genotype):
        order = _read(output / "d-plan.json")["order"]
        charge = json.loads((output / "search.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        assert charge["event"] == "evaluation_started"
        assert charge["attempt_id"] == len(paid) + 1
        assert len(order) == 24
        assert order[len(paid)]["genotype"] == charge["genotype"] == cv.genotype_payload(genotype)
        return SimpleNamespace(fingerprint=fingerprint(genotype), genotype=genotype)

    def evaluate(workflow, directory, deadline):
        paid.append(workflow.genotype)
        assert directory.name == f"D{len(paid):02d}"
        value = scores.get(len(paid), (30000, .24))
        if isinstance(value, TimeoutError):
            raise value
        if isinstance(value, NumericalFailure):
            directory.mkdir()
            publish(directory / "receipt.json", dict(status="failed", workflow_fingerprint=workflow.fingerprint))
            return value, None
        return None, _receipt(directory, workflow.genotype, *value)

    evaluator = SimpleNamespace(space=space, compile=compile_d, evaluate=evaluate, config=RecoveryConfig(),
                                tape=recovery_tape(fit, model_seed=series.MODEL_SEED),
                                data=SimpleNamespace(fingerprint=series.DATA_SHA256, roles=roles),
                                calibration_sha=series.CALIBRATION_SHA256)
    deadline = time.perf_counter() + 300
    return SimpleNamespace(cv=evaluator, scores=scores, paid=paid, output=output, pilot=pilot,
                           selection=output / "selection.json", deadline=deadline,
                           execute=lambda: series.run_package_a(evaluator, output, pilot_path, deadline))


def test_full_d_paid_order_selection_and_deduplication(run):
    result = run.execute()
    assert result["charged"] == 24
    assert tuple(run.paid) == series.package_a_genotypes(run.cv.space)
    sealed = series.validate_package_a(run.selection, result["selection_sha256"], run.deadline)
    slots = sealed["slots"]
    assert slots["D-20"] == slots["D-25"] == slots["D09"]
    assert slots["D-16"] == slots["uniform_P_SVD_Q"]
    assert slots["D10"] is None
    assert slots["D20"] == sealed["attempts"][19]["manifest_sha"]
    assert sealed["attempts"][19]["block"] == "layer2.1"
    assert set(slots.values()) - {None} == sealed["packages"].keys()
    assert len(sealed["packages"]) == 5
    assert sealed["packages"][slots["uniform_SVD_Q"]]["attempt"] == 1
    assert sealed["caps"] == [sealed["baseline"]["bytes"] * p // 100 for p in (16, 20, 25)]
    progress = sealed["progress"]
    assert [r["attempts"] for r in progress] == [8, 12, 16, 20, 24]
    assert progress[0]["best_attempt"] == [2, 1, 1]
    assert progress[-1]["best_attempt"] == [2, 9, 9]
    assert progress[-1]["first_feasible_attempt"] == [2, 1, 1]
    for metric in ("hypervolume", "hypervolume_25"):
        values = [r[metric] for r in progress]
        assert values == sorted(values) and values[1] > values[0] > 0
    with pytest.raises(FileExistsError):
        run.execute()
    assert len(run.paid) == 24


def test_failed_diagnostic_is_charged_and_never_substituted(run):
    run.scores[9] = NumericalFailure("invalid", "recovery failed")
    result = run.execute()
    sealed = series.validate_package_a(run.selection, result["selection_sha256"], run.deadline)
    assert len(run.paid) == 24 and sealed["progress"][-1]["failed"] == 1
    assert sealed["slots"]["D09"] is None
    assert sealed["slots"]["D-20"] == sealed["slots"]["uniform_SVD_Q"]


def test_ties_and_empty_cap():
    def row(name, size, accepted=True):
        return dict(quality_accepted=accepted, bytes=size, quality=dict(cross_entropy=.23),
                    canonical_attempt_key=name)

    tied = [row("z", 20), row("a", 20), row("b", 21), row("c", 19, False)]
    assert series._winner(tied, 19) is None
    assert series._winner(tied, 20) == tied[1]
    assert series._winner(reversed(tied), 25) == tied[1]
    assert series._winner([row("a", 21), row("z", 20)], 25) == row("z", 20)


@pytest.mark.parametrize("target", ["tape", "pilot"])
def test_unapproved_inputs_rejected_before_payment(run, target):
    if target == "tape":
        run.cv.tape = tuple(reversed(run.cv.tape))
    else:
        (run.pilot / "Q_only" / "artifact" / "model.onnx").write_bytes(b"changed")
    with pytest.raises(ValueError):
        run.execute()
    assert not run.paid and not run.selection.exists()


@pytest.mark.parametrize("score,error", [((12001, .21), ValueError), (TimeoutError("late"), TimeoutError)])
def test_paid_control_mismatch_or_timeout_blocks_next_attempt_and_seal(run, score, error):
    run.scores[2] = score
    with pytest.raises(error):
        run.execute()
    events = [json.loads(line) for line in (run.output / "search.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["event"] for e in events] == ["evaluation_started", "evaluated", "evaluation_started", "stopped"]
    assert events[-1]["charged_evaluations"] == len(run.paid) == 2
    assert not run.selection.exists()


@pytest.mark.parametrize("target", ["selection.json", "d-plan.json", "search.jsonl", "D24/receipt.json",
                                    "D09/artifact/model.onnx"])
def test_any_change_to_sealed_inputs_blocks_report(run, target):
    result = run.execute()
    path = run.output / target
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        series.validate_package_a(run.selection, result["selection_sha256"], run.deadline)


def test_physical_weight_stats_count_stored_bias_and_int8_weights_without_scales(tmp_path):
    onnx = pytest.importorskip("onnx")
    helper, t = onnx.helper, onnx.TensorProto
    nodes = [helper.make_node("DequantizeLinear", ["q", "scale"], ["w"]),
             helper.make_node("Conv", ["x", "w", "bias"], ["y"]),
             helper.make_node("Gemm", ["y", "head"], ["z"])]
    tensors = [helper.make_tensor("q", t.INT8, [2, 3, 1, 1], [1] * 6),
               helper.make_tensor("scale", t.FLOAT, [], [1.]),
               helper.make_tensor("bias", t.FLOAT, [2], [0., 1.]),
               helper.make_tensor("head", t.FLOAT, [2, 3], [1.] * 6)]
    model = helper.make_model(helper.make_graph(nodes, "weights", [], [], initializer=tensors))
    path = tmp_path / "model.onnx"
    path.write_bytes(model.SerializeToString())
    assert series._weight_stats(path) == dict(weight_bytes=38, parameter_count=14)
