"""Package A (ResNet18): one predeclared D series, sealed before CPU Vreport."""
from dataclasses import replace
from itertools import combinations
import json
import math
from pathlib import Path
import time

from fedcore.algorithm.heterogeneous.backend import inspect_deployment_files
from fedcore.algorithm.heterogeneous.contracts import fingerprint
from fedcore.algorithm.heterogeneous.cv import default_alternatives, genotype_payload
from fedcore.algorithm.low_rank.grammar_execution import ResourceFailure
from fedcore.algorithm.pruning.sparse.cv_channels import BLOCK_PATHS
from .heterogeneous_local import (
    MODEL_SEED, MODEL_SHA, RECOVERY_UPDATES, append, bounded_request, publish, quality_ok, repeat_ok, require_time, sha,
)
from .heterogeneous_pilot import fixed_genotypes
from .heterogeneous_qonly_diagnostic import CALIBRATION_SHA256, DATA_SHA256, ROLES_SHA256
from .heterogeneous_runtime import RecoveryConfig, recovery_tape
from .heterogeneous_search_comparison import (
    H1_INITIAL_RECIPES, PAID_ATTEMPTS, POPULATION, STORAGE_PERCENTS,
    _h1_shared_initial, _pilot, _verify_deployed_recipe, storage_caps,
)
from .search import hypervolume_2d


SCHEMA = "heterogeneous_package_a_v1"
SEED = 307
CONTROLS = (*H1_INITIAL_RECIPES, "Q_only")
ROWS = 4000


def package_a_genotypes(space, seed=SEED):
    """Return D in paid order. The two substitutions copy complete standard recipes."""
    catalog = default_alternatives()
    if (tuple(domain.path for domain in space.domains) != BLOCK_PATHS
            or any(domain.alternatives != tuple(sorted(catalog[domain.path], key=fingerprint))
                   for domain in space.domains)):
        raise ValueError("D requires the original canonical eight-block catalog")
    fixed = fixed_genotypes(space, ("Q_only", *H1_INITIAL_RECIPES))
    anchors = tuple(fixed[name] for name in CONTROLS)
    svd, hybrid, ptq = anchors
    start = _h1_shared_initial(space, POPULATION, seed, anchors)
    changes = tuple(replace(parent, genes=parent.genes[:i] + (donor.genes[i],) + parent.genes[i + 1:])
                    for parent, donor in ((svd, ptq), (hybrid, svd)) for i in range(len(BLOCK_PATHS)))
    series = start + changes
    if len(series) != PAID_ATTEMPTS or len(set(series)) != PAID_ATTEMPTS:
        raise ValueError("D requires exactly 24 distinct genotypes")
    return series


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _weight_stats(path):
    """Physical deployed Conv/Gemm weights and biases, excluding Q/DQ metadata."""
    import onnx

    graph = onnx.load(str(path), load_external_data=False).graph
    tensors = {t.name: t for t in graph.initializer}
    links = {node.output[0]: node.input[0] for node in graph.node
             if node.op_type in ("DequantizeLinear", "Identity")}
    names = set()
    for node in graph.node:
        if node.op_type not in ("Conv", "Gemm"):
            continue
        for name in node.input[1:]:
            if not name:
                continue
            while name in links:
                name = links[name]
            names.add(name)
    if not names or not names.issubset(tensors) or not any(node.op_type == "Gemm" for node in graph.node):
        raise ValueError("Expected a folded ResNet18 with stored Conv/Gemm parameters")
    widths = {onnx.TensorProto.FLOAT: 4, onnx.TensorProto.INT8: 1}
    counts = {name: math.prod(tensors[name].dims) for name in names}
    return dict(parameter_count=sum(counts.values()),
                weight_bytes=sum(count * widths[tensors[name].data_type] for name, count in counts.items()))


def _measurement(directory, row, genotype, dense, *, updates=RECOVERY_UPDATES):
    """Bind one evaluated recipe to its own paid receipt and exact deployment bytes."""
    receipt_path = directory / "receipt.json"
    receipt = _read(receipt_path)
    quality = row["quality"]
    path = Path(row["manifest"]).resolve(strict=True)
    if (path != directory.resolve() / "artifact" / "manifest.json"
            or receipt["status"] != "succeeded" or receipt["workflow_fingerprint"] != row["workflow"]
            or receipt["validation_identity"] != ROLES_SHA256 + ":Vsearch"
            or receipt["validation_rows"] != ROWS or quality["rows"] != ROWS
            or not 0 <= quality["accuracy"] <= 1 or not 0 <= quality["cross_entropy"] < math.inf
            or receipt["sgd_attempted"] != updates or receipt["sgd_completed"] != updates
            or any(receipt[k] != row[k] for k in ("workflow", "manifest", "manifest_sha", "quality", "bytes"))):
        raise ValueError(f"Vsearch receipt differs from its paid evaluation in {directory}")
    files = inspect_deployment_files(path)
    manifest = _read(path)
    if (files.backend != "onnxruntime" or files.package_bytes != row["bytes"]
            or files.manifest_sha256 != row["manifest_sha"]
            or manifest["calibration_fingerprint"] != CALIBRATION_SHA256
            or manifest["recovery"]["updates"] != updates):
        raise ValueError(f"Deployment differs from its receipt in {directory}")
    _verify_deployed_recipe(path, files.manifest_sha256, row["workflow"], genotype)
    return dict(genotype=genotype, canonical_attempt_key=fingerprint(genotype), workflow=row["workflow"],
                receipt_sha256=sha(receipt_path), manifest=files.manifest_path, manifest_sha=files.manifest_sha256,
                model_sha=files.model_sha256, bytes=files.package_bytes, onnx_bytes=files.onnx_bytes,
                quality=quality, quality_accepted=quality_ok(quality, dense),
                **_weight_stats(path.parent / "model.onnx"))


def _pilot_evidence(pilot_path, rows, deadline):
    recipes = _read(pilot_path.parent / "recipes.json")
    evidence = {}
    for name in ("S0", "dense_recovery", *CONTROLS):
        require_time(deadline)
        recipe = recipes["dense_recovery" if name == "S0" else name]
        evidence[name] = _measurement(pilot_path.parent / name, rows[name], recipe,
                                      rows["dense_recovery"]["quality"],
                                      updates=0 if name == "S0" else RECOVERY_UPDATES)
    return evidence


def _entry(attempt, genotype):
    recipe = genotype_payload(genotype)
    parent = None if attempt <= 8 else 1 if attempt <= 16 else 2
    return dict(attempt=attempt, genotype=recipe, canonical_attempt_key=fingerprint(recipe),
                parent=parent, block=BLOCK_PATHS[(attempt - 1) % 8] if parent else None)


def _winner(rows, cap):
    return min((row for row in rows if row["quality_accepted"] and row["bytes"] <= cap),
               key=lambda row: (row["quality"]["cross_entropy"], row["bytes"], row["canonical_attempt_key"]),
               default=None)


def _snapshot(rows, dense_ce, s0, caps):
    scale = max(dense_ce, .05)
    x_ref = (dense_ce + .05) / scale + .1
    points = [(row["quality"]["cross_entropy"] / scale, row["bytes"] / s0)
              for row in rows if row["quality_accepted"]]
    winners = [_winner(rows, cap) for cap in caps]
    first = [next((row["attempt"] for row in rows if row["quality_accepted"] and row["bytes"] <= cap), None)
             for cap in caps]
    recipes = [[gene["recipe"] for gene in row["genotype"]["genes"]] for row in rows]
    families = {tuple((g["keep_channels"] is not None, g["rank"] is not None, g["ptq"]) for g in recipe)
                for recipe in recipes}
    distances = [sum(a != b for a, b in zip(left, right)) for left, right in combinations(recipes, 2)]
    unique = len({row["canonical_attempt_key"] for row in rows})
    return dict(attempts=len(rows), eligible=len(points), rejected=len(rows) - len(points),
                failed=sum("failure" in row for row in rows), unique_genotypes=unique, duplicates=len(rows) - unique,
                distinct_family_assignments=len(families), block_hamming_min=min(distances),
                block_hamming_max=max(distances), block_hamming_mean=sum(distances) / len(distances),
                first_feasible_attempt=first, coverage=sum(item is not None for item in winners) / len(caps),
                best_ce=[row["quality"]["cross_entropy"] if row else None for row in winners],
                best_bytes=[row["bytes"] if row else None for row in winners],
                best_attempt=[row["attempt"] if row else None for row in winners],
                hypervolume=hypervolume_2d(points, (x_ref, 1.10)),
                hypervolume_25=hypervolume_2d(points, (x_ref, .25)))


def _selection(plan, attempts):
    baseline, control = (plan["pilot"][name] for name in ("S0", "dense_recovery"))
    caps = plan["caps"]
    progress = [_snapshot(attempts[:n], control["quality"]["cross_entropy"], baseline["bytes"], caps)
                for n in (8, 12, 16, 20, 24)]
    slots, packages = {}, {}

    def pin(name, row):
        if not row or not row["quality_accepted"]:
            slots[name] = None
            return
        key = row["manifest_sha"]
        previous = packages.setdefault(key, row)
        if any(previous[k] != row[k] for k in ("model_sha", "bytes", "quality")):
            raise ValueError("A single deployment has inconsistent Vsearch measurements")
        slots[name] = key

    pin("dense_recovery", control)
    for name, attempt in zip((*H1_INITIAL_RECIPES, "D09", "D10", "D20"), (1, 2, 9, 10, 20)):
        pin(name, attempts[attempt - 1])
    for percent, cap in zip(STORAGE_PERCENTS, caps):
        pin(f"D-{percent}", _winner(attempts, cap))
    return dict(schema=SCHEMA, seed=SEED, pilot_sha256=plan["pilot_sha256"], tape_sha256=plan["tape_sha256"],
                data_sha256=DATA_SHA256, roles_sha256=ROLES_SHA256, caps=caps, baseline=baseline, control=control,
                attempts=attempts, progress=progress, slots=slots, packages=packages)


def _check_evidence(output, plan, plan_sha, attempts, deadline):
    """Replay the paid order and rebind every receipt before sealing or opening Vreport."""
    pilot_path = Path(plan["pilot_path"])
    if (sha(output / "d-plan.json") != plan_sha or sha(pilot_path) != plan["pilot_sha256"]
            or _pilot_evidence(pilot_path, _read(pilot_path)["rows"], deadline) != plan["pilot"]):
        raise ValueError("D plan or pilot evidence changed")
    journal = output / "search.jsonl"
    events = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    if (len(events) != 2 * PAID_ATTEMPTS or len(attempts) != PAID_ATTEMPTS
            or len(plan["order"]) != PAID_ATTEMPTS):
        raise ValueError("D needs exactly 24 complete paid attempts")
    for index, (entry, item) in enumerate(zip(plan["order"], attempts), 1):
        require_time(deadline)
        start, finish = events[2 * index - 2:2 * index]
        if (entry["attempt"] != index or fingerprint(entry["genotype"]) != entry["canonical_attempt_key"]
                or any(item[key] != value for key, value in entry.items())
                or start["event"] != "evaluation_started" or finish["event"] != "evaluated"
                or start["genotype"] != entry["genotype"] or finish["measurement"] != item
                or finish["workflow_fingerprint"] != item["workflow"]
                or any(event["attempt_id"] != index or event["charged_evaluations"] != index
                       or event["canonical_attempt_key"] != entry["canonical_attempt_key"]
                       for event in (start, finish))
                or finish["measurement_sha256"] != fingerprint(item)):
            raise ValueError(f"D{index:02d} disagrees with the paid order")
        directory = output / f"D{index:02d}"
        receipt = directory / "receipt.json"
        if "failure" in item:
            failed = _read(receipt)
            if (sha(receipt) != item["receipt_sha256"] or failed["status"] != "failed"
                    or failed["workflow_fingerprint"] != item["workflow"]
                    or item["quality_accepted"]):
                raise ValueError("Failed attempt lacks its paid receipt")
        else:
            evidence = _measurement(directory, item, entry["genotype"], plan["pilot"]["dense_recovery"]["quality"])
            if any(item[key] != value for key, value in evidence.items()):
                raise ValueError(f"D{index:02d} package or receipt changed")
    return sha(journal)


def validate_package_a(selection_path, selection_sha256, deadline):
    """Verify the complete immutable D decision without constructing a data loader."""
    selection_path = Path(selection_path)
    output = selection_path.parent
    if sha(selection_path) != selection_sha256:
        raise ValueError("D selection changed before Vreport")
    sealed = _read(selection_path)
    plan = _read(output / "d-plan.json")
    journal_sha = _check_evidence(output, plan, sealed["plan_sha256"], sealed["attempts"], deadline)
    expected = _selection(plan, sealed["attempts"])
    expected.update(plan_sha256=sealed["plan_sha256"], journal_sha256=journal_sha)
    if sealed != expected:
        raise ValueError("D finalists or journal differ from the sealed Vsearch evidence")
    return sealed


def _evaluate(cv, work, genotype, entry, pilot, deadline):
    workflow = cv.compile(genotype)
    index = entry["attempt"]
    control = pilot[CONTROLS[index - 1]] if index <= len(CONTROLS) else None
    if (genotype_payload(workflow.genotype) != entry["genotype"]
            or control and workflow.fingerprint != control["workflow"]):
        raise ValueError("D workflow differs from the frozen recipe")
    error, row = cv.evaluate(workflow, work, deadline)
    if error is not None:
        if control or isinstance(error, ResourceFailure):
            raise RuntimeError(f"D control or resource failure: {error}")
        return dict(entry, workflow=workflow.fingerprint, receipt_sha256=sha(work / "receipt.json"),
                    failure=str(error), quality_accepted=False, quality=None, bytes=None)
    if row["workflow"] != workflow.fingerprint:
        raise ValueError("D evaluation returned a different compiled workflow")
    item = _measurement(work, row, entry["genotype"], pilot["dense_recovery"]["quality"])
    if control and (any(item[key] != control[key] for key in ("model_sha", "manifest_sha"))
                    or not repeat_ok(item, control, pilot["dense_recovery"]["quality"])):
        raise ValueError(f"Paid D{index:02d} differs from the admitted pilot control")
    return dict(entry, **item, seconds=row["seconds"])


def run_package_a(cv, output, pilot_path, deadline):
    """Execute D once. Any interrupted charge remains in search.jsonl, with no retry."""
    require_time(deadline)
    output, pilot_path = Path(output).resolve(), Path(pilot_path).resolve(strict=True)
    if ((cv.data.fingerprint, cv.data.roles.sha256, cv.calibration_sha) !=
            (DATA_SHA256, ROLES_SHA256, CALIBRATION_SHA256)
            or cv.config != RecoveryConfig() or cv.tape != recovery_tape(cv.data.roles.fit, model_seed=MODEL_SEED)):
        raise ValueError("D requires the local M0 split, calibration and frozen recovery tape")
    pilot_sha = sha(pilot_path)
    pilot = _pilot_evidence(pilot_path, _pilot(cv, pilot_path)["rows"], deadline)
    genotypes = package_a_genotypes(cv.space)
    order = [_entry(i, genotype) for i, genotype in enumerate(genotypes, 1)]
    if any(entry["genotype"] != pilot[name]["genotype"] for entry, name in zip(order, CONTROLS)):
        raise ValueError("D controls differ from the fixed pilot genotypes")
    plan = dict(schema=SCHEMA, seed=SEED, model_sha256=MODEL_SHA, data_sha256=DATA_SHA256,
                roles_sha256=ROLES_SHA256, calibration_sha256=CALIBRATION_SHA256,
                tape_sha256=fingerprint(cv.tape), pilot_path=str(pilot_path), pilot_sha256=pilot_sha,
                pilot=pilot, caps=list(storage_caps(pilot["S0"]["bytes"])), order=order)
    plan_path, journal = output / "d-plan.json", output / "search.jsonl"
    publish(plan_path, plan)
    plan_sha = sha(plan_path)
    journal.touch(exist_ok=False)
    attempts = []
    for entry, genotype in zip(order, genotypes):
        require_time(deadline)
        if sha(plan_path) != plan_sha or sha(pilot_path) != pilot_sha or fingerprint(cv.tape) != plan["tape_sha256"]:
            raise ValueError("D plan, pilot or recovery tape changed before payment")
        index = entry["attempt"]
        label = f"D{index:02d}"
        charge = dict(attempt_id=index, canonical_attempt_key=entry["canonical_attempt_key"],
                      charged_evaluations=index, started_at=time.perf_counter())
        request_end = min(deadline, charge["started_at"] + 360.)
        with bounded_request(output, label, request_end):
            append(journal, event="evaluation_started", genotype=entry["genotype"], **charge)
            try:
                item = _evaluate(cv, output / label, genotype, entry, pilot, request_end)
                require_time(request_end)
            except Exception as error:
                append(journal, event="stopped", failure=repr(error), ended_at=time.perf_counter(), **charge)
                raise
            attempts.append(item)
            append(journal, event="evaluated", workflow_fingerprint=item["workflow"],
                   measurement_sha256=fingerprint(item), measurement=item, ended_at=time.perf_counter(), **charge)
    journal_sha = _check_evidence(output, plan, plan_sha, attempts, deadline)
    sealed = _selection(plan, attempts)
    sealed.update(plan_sha256=plan_sha, journal_sha256=journal_sha)
    require_time(deadline)
    selection_path = output / "selection.json"
    publish(selection_path, sealed)
    return dict(status="completed", charged=len(attempts), selection_sha256=sha(selection_path))
