"""Receipt checks for one fixed ResNet18 package A run. No imports trigger ML work."""
import json
from itertools import product
from pathlib import Path

from .heterogeneous_local import (
    MODEL_SHA, PILOT_SEQUENCE, _check_artifact, pilot_gate, report_deployments, require_time, run_pilot, sha,
)

A_GPU = ("a_pilot", "a_exact", "a_series")
A_STAGES = ("a_inputs", *A_GPU, "a_report")
TAPE_SHA = "c586d258e263f04e431e07ab1b2261b21224fb00566789bc930796c31837e02e"
# Pinned deployment controls from 05-qonly-resumed/work/pilot.json (b8abdee7).
# Re-export all packages locally. No original deployment participates in selection.
CONTROLS = {
    "uniform_SVD_Q": (8687979, "e2b5968c73705e951cc070054706fd1fc1a31a0905d7ae736ef486b5aa7095e2",
                      "461cae25fddbfa834abf662f5d8b0b76a2481903561f8ff4a1d03f9eb2195e00",
                      .24105800366401672, .93775),
    "uniform_P_SVD_Q": (6709712, "dbc4fe7f54f7261c98424a03f8e0b952b5543c2fd1f0fe95b87130fc4b683538",
                        "c648ba29b19b3a0b245d092a0180feeb605a5034e9b2a9f5dd479847bfebfaf8",
                        .2634876329898834, .93375),
}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check_charge(folder, expected_steps, variants=("artifact",)):
    receipt = _read(folder / "receipt.json")
    events = [json.loads(line) for line in (folder / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    steps = [(e["event"], e["updates"]) for e in events if e["event"].startswith("sgd_")]
    expected = [(event, i) for i in range(1, expected_steps + 1) for event in ("sgd_attempted", "sgd_completed")]
    exports = [e["artifact"] for e in events if e["event"] == "export_charged"]
    scores = [(e["artifact"], e["role"], e["rows"]) for e in events if e["event"] == "quality_charged"]
    expected_scores = [(name, "Vsearch", 4000) for name in variants]
    if "resumed_from" in receipt:
        from .heterogeneous_package_a_resume import verify_rescore
        verify_rescore(folder, receipt, events)
        expected_scores.append(("artifact", "Vsearch", 4000))
    if (receipt["status"] != "succeeded" or receipt["sgd_attempted"] != expected_steps
            or receipt["sgd_completed"] != expected_steps or steps != expected
            or exports != list(variants) or scores != expected_scores):
        raise ValueError(f"Recovery, export or Vsearch accounting differs for {folder.name}")
    return receipt


def _verify_pilot(work, calibration_sha, roles_sha, *, model_sha=MODEL_SHA):
    from .heterogeneous_qonly_local import _verify_pair

    pilot = _read(work / "pilot.json")
    charges = (work / "pilot-charges.jsonl").read_text(encoding="utf-8").splitlines()
    if tuple((r["name"], r["recipe"]) for r in map(json.loads, charges)) != PILOT_SEQUENCE:
        raise ValueError("The order of pilot charges changed")
    rows = pilot["rows"]
    gate = pilot_gate(rows)
    if (pilot["status"] != "completed" or pilot["model_sha"] != model_sha or pilot["roles_sha"] != roles_sha
            or list(rows) != [name for name, _ in PILOT_SEQUENCE] or not gate["ready_for_search"]
            or pilot["gate"] != gate or pilot["calibration_rows"] != 2000):
        raise ValueError("Package A requires a fresh, complete, repeatable pilot")
    for name, row in rows.items():
        variants = ("artifact", "placement") if name == "Q_only" else ("artifact",)
        receipt = _check_charge(work / name, 0 if name == "S0" else 200, variants)
        manifest = _check_artifact(row, pilot_root=work / name)
        if (receipt["validation_identity"] != roles_sha + ":Vsearch" or row["quality"]["rows"] != 4000
                or any(receipt[key] != row[key] for key in ("quality", "bytes", "manifest_sha", "manifest", "workflow"))
                or _read(manifest)["workflow_fingerprint"] != row["workflow"]):
            raise ValueError(f"Pilot receipt does not support {name}")
        if name == "Q_only":
            if receipt["placement"] != row["placement"]:
                raise ValueError("Second Q-only export differs from its receipt")
            other = row["placement"]
            _verify_pair(row.copy(), other.copy(), work / name, calibration_sha)
            lineage = _read(other["manifest"])["ptq_placement"]["calibration_lineage"]
            if lineage["standard_qdq_onnx_sha256"] != _read(manifest)["model_sha256"]:
                raise ValueError("The second Q-only export does not descend from the standard Q/DQ graph")
        if model_sha == MODEL_SHA and name in CONTROLS:
            size, expected_sha, manifest_sha, ce, accuracy = CONTROLS[name]
            if ((row["bytes"], _read(manifest)["model_sha256"], row["manifest_sha"]) != (size, expected_sha, manifest_sha)
                    or abs(row["quality"]["cross_entropy"] - ce) > .002
                    or abs(row["quality"]["accuracy"] - accuracy) > .002):
                raise ValueError(f"Investigate the difference from the archived control {name} before proceeding")
    return pilot


def _check_cells(table):
    """Independent exhaustive oracle, including duplicate objectives and weak dominance."""
    from fedcore.algorithm.pruning.sparse.cv_channels import BLOCK_PATHS
    recipes = {"layer1.0": ((None, None), (32, None), (None, 14)),
               "layer2.1": ((None, None), (64, None), (None, 28))}
    cells = []
    for row in table["trace"]:
        genes = row["genotype"]["genes"]
        if [g["aliases"] for g in genes] != [[block] for block in BLOCK_PATHS]:
            raise ValueError("Each cell needs eight original blocks")
        pair = []
        for gene in genes:
            name, = gene["aliases"]
            recipe = gene["recipe"]
            choice = (recipe["keep_channels"], recipe["rank"])
            if (recipe != dict(keep_channels=choice[0], rank=choice[1], ptq=False)
                    or choice not in recipes.get(name, ((None, None),))):
                raise ValueError("Unexpected third block, width, rank or PTQ in the exact table")
            if name in recipes:
                pair.append(choice)
        cells.append(tuple(pair))
    if len(cells) != 9 or set(cells) != set(product(*recipes.values())):
        raise ValueError("Incomplete 3x3 cell coverage")
    eligible = [r for r in table["trace"] if r["quality_accepted"]]

    def dominated(point):
        a, b = point["fitness"]
        return any(x <= a and y <= b and (x < a or y < b) for x, y in (r["fitness"] for r in eligible))

    front = {r["attempt_id"] for r in eligible if not dominated(r)}
    if len(table["front"]) != len(front) or front != {r["attempt_id"] for r in table["front"]}:
        raise ValueError("Independent pairwise oracle disagrees with the archived front")


def _exact(path, pilot):
    from .heterogeneous_search_comparison import validate_exact_table

    validate_exact_table(path, pilot)
    table = _read(path)
    _check_cells(table)
    for workflow in table["artifacts"]:
        _check_charge(path.parent / "exact-cells" / workflow, 200)
    return table


def _report(cv, plan, work, deadline):
    from onnxruntime.capi.onnxruntime_pybind11_state import EPFail, NotImplemented as OrtNotImplemented
    from .heterogeneous_package_a import validate_package_a

    digest = plan["inputs"]["selection"]
    selected = validate_package_a(Path(plan["selection"]), digest, deadline)
    packages = selected["packages"]
    if (selected["data_sha256"] != cv.data.fingerprint or selected["roles_sha256"] != cv.data.roles.sha256
            or selected["tape_sha256"] != TAPE_SHA or selected["pilot_sha256"] != plan["inputs"]["pilot"]
            or not 1 <= len(packages) <= 9 or len(cv.data.roles.report) != 4000
            or set(selected["slots"].values()) - {None} != packages.keys()
            or any(h != p["manifest_sha"] for h, p in packages.items())):
        raise ValueError("Invalid Vreport population or deployment identities")
    control = selected["slots"]["uniform_SVD_Q"]
    control_fits = bool(control and packages[control]["bytes"] <= selected["caps"][1])
    scores = report_deployments(cv.data, packages, work, deadline, max_finalists=9,
                                optional_load_errors=(EPFail, OrtNotImplemented))
    missing = [key for key, value in scores.items() if value is None]
    return dict(status="completed", selection_sha256=digest, slots=selected["slots"],
                rows=4000 * (len(scores) - len(missing)), charged_rows=4000 * len(scores),
                control_fits_20=control_fits, unavailable=missing,
                packages={key: dict(bytes=p["bytes"], model_sha=p["model_sha"], vsearch=p["quality"],
                                    vreport=scores[key]) for key, p in packages.items()})


def execute_stage(cv, plan, work, deadline):
    """Run only the next phase. Stage receipts are sealed by the Windows controller."""
    from fedcore.algorithm.heterogeneous.contracts import fingerprint
    from .heterogeneous_package_a import package_a_genotypes, run_package_a
    from .heterogeneous_search_comparison import run_local_exact_table

    require_time(deadline)
    if fingerprint(cv.tape) != TAPE_SHA:
        raise ValueError("The recovery batches do not match the original M0 tape")
    stage = plan["stage"]
    if stage == "a_inputs":
        population = package_a_genotypes(cv.space, seed=307)
        workflows = [cv.compile(genotype).fingerprint for genotype in population]
        if len(set(workflows)) != 24:
            raise ValueError("Package A requires exactly 24 distinct workflows")
        return dict(status="completed", tape_sha256=TAPE_SHA, workflows=workflows)
    if stage == "a_pilot":
        run_pilot(cv, work, deadline, charge_before_compile=True)
        return _verify_pilot(work, cv.calibration_sha, cv.data.roles.sha256)
    pilot = Path(plan["pilot"])
    _verify_pilot(pilot.parent, cv.calibration_sha, cv.data.roles.sha256)
    if stage == "a_exact":
        if plan.get("continuation"):
            from .heterogeneous_package_a_resume import ContinueExact
            cv = ContinueExact(cv, plan["continuation"]["previous"])
        run_local_exact_table(cv, work, pilot, deadline)
        table = _exact(work / "exact-table.json", pilot)
        return dict(status="completed", front=len(table["front"]), charged=table["charged_evaluations"])
    _exact(Path(plan["exact_table"]), pilot)
    if stage == "a_series":
        result = run_package_a(cv, work, pilot, deadline)
        selected = _read(work / "selection.json")
        scheduled = _read(plan["inputs_record"])["workflows"]
        if [row["workflow"] for row in selected["attempts"]] != scheduled:
            raise ValueError("D differs from the preflight workflow order")
        for item in selected["attempts"]:
            if item["quality"] is not None:
                _check_charge(work / f"D{item['attempt']:02d}", 200)
        return result
    if stage == "a_report":
        return _report(cv, plan, work, deadline)
    raise ValueError("Unknown package A stage")
