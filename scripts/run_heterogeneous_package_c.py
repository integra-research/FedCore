"""Run C in a fresh directory, then open its sealed report exactly once in the CPU interpreter."""
import argparse
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedcore.experiments.heterogeneous_local import append, publish, require_time, sha  # noqa: E402
from fedcore.experiments.heterogeneous_package_a_checks import _check_charge, _exact, _verify_pilot  # noqa: E402
from fedcore.experiments.heterogeneous_package_b import read  # noqa: E402
from fedcore.experiments.heterogeneous_package_c import (  # noqa: E402
    CALIBRATION_SHA256, DATA_SHA256, EXTRA, PILOT_NAMES, ROLES_SHA256, frozen_recipes, load_inputs,
    profile, schedule, tape_digest, validate_owner,
)
from fedcore.experiments.heterogeneous_package_c_selection import conclusions, progress, select  # noqa: E402
from scripts.run_heterogeneous_local import _completed_worker, _run_child, _source_files, _verify_source  # noqa: E402
from scripts.run_heterogeneous_package_a import _revision  # noqa: E402
from scripts.run_heterogeneous_package_b import environment, verify_arm  # noqa: E402


def now():
    return time.perf_counter()


def hashes(files):
    return {f.name: sha(f) for f in files}


def job(root, stage, seed, folder, end, *, label=None, position=None, key=None, **extra):
    start = now()
    study = read(root / "study.json")
    clean = stage == "c_report"
    if _revision() != study["source_revision"]:
        raise RuntimeError("Revision changed after preflight")
    if clean:
        end = min(end, start + study["profile"]["seconds"]["c_report"])
    require_time(end, 10)
    inputs = dict(study=root / "study.json", **extra)
    if stage != "c_train":
        inputs["trained"] = root / str(seed) / "train/work/result.json"
    plan = dict(stage=stage, seed=seed, label=label, source_files=study["source_files"],
                source_revision=study["source_revision"], started_at=start, hard_deadline=end, outer_deadline=end,
                data_root=study["data_root"], uuid=None if clean else study["uuid"],
                gpu_observer=None if clean else "nvml", gpu_utilization_limit_pct=None,
                allow_background_gpu_contexts=not clean, cpu311=clean, single_report=key, position=position,
                versions=environment(clean), inputs={k: sha(v) for k, v in inputs.items()},
                **{k: str(v) for k, v in inputs.items()})
    if plan["inputs"]["study"] != read(root / "admission.json")["study_sha"]:
        raise ValueError("Initial study changed")
    if not clean and plan["versions"] != study["versions"]:
        raise ValueError("Search environment changed")
    if stage != "c_train":
        trained = read(plan["trained"])
        _check_training(root / str(seed), trained, seed, plan["inputs"]["study"])
    _verify_source(plan)
    folder.mkdir()
    publish(folder / "plan.json", plan)
    stage_id = folder.relative_to(root).as_posix()
    log = (root / "report" if clean else root) / "clock.jsonl"
    print("Starting", stage_id, flush=True)
    append(log, job=stage_id, start=start, deadline=end, plan=sha(folder / "plan.json"))
    _run_child(folder / "plan.json", folder / "work", deadline=end)
    result, receipts = _completed_worker(folder / "work")
    _verify_source(plan)
    if result["status"] != "completed" and not (clean and result["status"] == "unavailable"):
        raise ValueError("Worker did not complete")
    if result.get("peak_torch_reserved_bytes", 0) > 10 * 1024**3:
        raise MemoryError("Peak reserved VRAM exceeded 10 GiB")
    work = folder / "work"
    digest = hashes([folder / "plan.json", *receipts, work / "runtime.json", work / "resources.jsonl",
                     work / "preflight.json"])
    require_time(end)
    append(log, job=stage_id, end=now(), hashes=digest)
    print("Completed", stage_id, round(now()-start, 2), "s", flush=True)
    return result


def _check_training(folder, trained, seed, study_sha):
    work = folder / "train/work"
    if (trained["seed"] != seed or trained["study_sha"] != study_sha or trained["updates"] != 25040
            or trained["epochs"] != 80 or sha(work / "sgd.jsonl") != trained["sgd_sha"]
            or sha(work / "M0/baseline.pt") != trained["checkpoint_sha"]
            or sha(work / "M0/training.json") != trained["training_sha"]):
        raise ValueError("Training receipt changed")
    if sha(work / "result.json") != read(folder / "train/trained.json")["result_sha"]:
        raise ValueError("Training receipt lost its initial seal")


def verify_steps(file):
    with file.open(encoding="utf-8") as lines:
        for epoch in range(80):
            for i in range(1, 314):
                for event in ("sgd_attempted", "sgd_completed"):
                    if json.loads(next(lines))[:2] != [event, 313 * epoch + i]:
                        raise ValueError("Missing or repeated training step")
            if json.loads(next(lines))[:2] != ["epoch_completed", epoch+1]:
                raise ValueError("Missing baseline epoch")
        if next(lines, None) is not None:
            raise ValueError("Excess training steps")


def admit(root, data_root, uuid):
    from fedcore.experiments.heterogeneous_device import validate_gpu_uuid
    start = now()
    root.mkdir()
    spec = profile()
    env = environment(False)
    data = load_inputs(data_root)
    tapes = {str(seed): tape_digest(data, seed) for seed in spec["model_seeds"]}
    if len(set(tapes.values())) != 3:
        raise ValueError("Each baseline needs its own recovery tape")
    study = dict(profile=spec, uuid=validate_gpu_uuid(uuid), data_root=str(data_root),
                 data=DATA_SHA256, roles=ROLES_SHA256, calibration=CALIBRATION_SHA256, tapes=tapes,
                 source_files=_source_files("c_train"), source_revision=_revision(), versions=env,
                 started_at=start, started_utc=datetime.now(timezone.utc).isoformat(),
                 deadline=start+spec["maxima"]["total_minutes"]*60, recipes=frozen_recipes(spec))
    publish(root / "study.json", study)
    require_time(start + spec["seconds"]["c0"])
    publish(root / "admission.json", dict(study_sha=sha(root / "study.json"), seconds=now()-start))
    return study


def _prepare_model(root, seed, study):
    folder = root / str(seed)
    spec = study["profile"]["seconds"]
    trained = read(folder / "train/work/result.json")
    end = now() + spec["controls"]
    controls = job(root, "c_pilot", seed, folder / "pilot", end)
    pilot_file = folder / "pilot/work/pilot.json"
    if sha(pilot_file) != controls["pilot_sha"]:
        raise ValueError("Unbound pilot")
    exact = job(root, "c_exact", seed, folder / "exact", end, pilot=pilot_file)
    context = dict(trained_sha=sha(folder / "train/work/result.json"), orders=controls["orders"],
                   pilot=controls["pilot"], pilot_sha=controls["pilot_sha"], table_sha=exact["table_sha"],
                   recipes=study["recipes"])
    publish(folder / "context.json", context)
    require_time(end)
    end = now() + spec["c_fixed"]
    result = job(root, "c_fixed", seed, folder / "fixed", end, context=folder / "context.json")
    fixed = {name: controls["pilot"][key] for name, key in PILOT_NAMES.items()}
    for name in EXTRA:
        validate_owner(result["fixed"][name], trained)
    fixed.update(result["fixed"])
    require_time(end)
    return dict(trained=trained, fixed=fixed, arms={}, diagnostics={}, context_sha=sha(folder / "context.json"))


def package_index(models):
    packages = {}
    for model, record in models.items():
        fixed, arms = record["fixed"], record["arms"]
        picks = select(fixed, arms)
        if record["selection"] != picks:
            raise ValueError("Slots differ from the paid history")
        rows = list(fixed.values())
        for label, levels in picks["arms"].items():
            rows.extend(arms[label][pos-1] for pos in levels.values() if pos is not None)
        for row in rows:
            key = row["manifest_sha"]
            package = dict(seed=int(model), **{k: row[k] for k in ("manifest", "manifest_sha", "model_sha", "bytes")})
            other = packages.setdefault(key, package)
            if any(other[k] != package[k] for k in ("seed", "bytes", "model_sha")):
                raise ValueError("Report key refers to different files or M0")
    return packages


def search(root, data_root, uuid):
    study = admit(root, data_root, uuid)
    spec = study["profile"]
    sources = set()
    for seed in spec["model_seeds"]:
        end = now() + spec["seconds"]["c_train"]
        folder = root / str(seed)
        folder.mkdir()
        trained = job(root, "c_train", seed, folder / "train", end)
        publish(folder / "train/trained.json", dict(result_sha=sha(folder / "train/work/result.json")))
        _check_training(folder, trained, seed, sha(root / "study.json"))
        verify_steps(folder / "train/work/sgd.jsonl")
        if trained["source"] in sources or study["tapes"][str(seed)] != trained["tape"]:
            raise ValueError("Repeated M0 or mismatched tape")
        sources.add(trained["source"])
        require_time(end)
    models = {str(s): _prepare_model(root, s, study) for s in spec["model_seeds"]}
    for seed, label in schedule(spec):
        end = now() + spec["seconds"]["c_arm"]
        folder = root / str(seed)
        model = models[str(seed)]
        context = folder / "context.json"
        if sha(context) != model["context_sha"]:
            raise ValueError("Admitted M0 controls changed")
        result = job(root, "c_arm", seed, folder / label, end, label=label, context=context)
        if result["label"] != label:
            raise ValueError("Wrong arm or search seed")
        verify_arm(folder / label / "work", read(context), result, end)
        model["arms"][label] = result["attempts"]
        model["diagnostics"][label] = {k: result[k] for k in ("search", "progress", "journal")}
        require_time(end)
    for record in models.values():
        record["selection"] = select(record["fixed"], record["arms"])
    panel = dict(study_sha=sha(root / "study.json"), models=models, packages=package_index(models))
    publish(root / "selection.json", panel)
    publish(root / "seal.json", dict(selection_sha=sha(root / "selection.json"), study_sha=panel["study_sha"],
            clock_sha=sha(root / "clock.jsonl"), elapsed=now()-study["started_at"]))
    require_time(min(end, study["deadline"]))
    print("Sealed", len(panel["packages"]), "unique packages", flush=True)


def replay(root, end):
    """No scoring. Replay paid histories and verify the full panel before any held-out access."""
    seal = read(root / "seal.json")
    if (sha(root / "selection.json") != seal["selection_sha"] or sha(root / "study.json") != seal["study_sha"]
            or sha(root / "clock.jsonl") != seal["clock_sha"]):
        raise ValueError("Broken global seal")
    study = read(root / "study.json")
    spec = profile()
    panel = read(root / "selection.json")
    models = panel["models"]
    names = [str(s) for s in spec["model_seeds"]]
    if (list(models) != names or panel["study_sha"] != seal["study_sha"] or study["profile"] != spec
            or study["recipes"] != frozen_recipes(spec) or study["source_revision"] != _revision()
            or package_index(models) != panel["packages"] or not 1 <= len(panel["packages"]) <= 57):
        raise ValueError("Report scope changed")
    expected = [f"{s}/train" for s in names] + [f"{s}/{p}" for s in names for p in ("pilot", "exact", "fixed")]
    expected += [f"{s}/{label}" for s, label in schedule(spec)]
    events = [json.loads(line) for line in (root / "clock.jsonl").read_text(encoding="utf-8").splitlines()]
    if [v["job"] for v in events] != [p for p in expected for _ in range(2)]:
        raise ValueError("Not the planned sequence of processes")
    previous = study["started_at"]
    for start, finish in zip(events[::2], events[1::2]):
        folder = root / start["job"]
        plan = read(folder / "plan.json")
        work = folder / "work"
        result, receipts = _completed_worker(work)
        actual = hashes([folder / "plan.json", *receipts, work / "runtime.json", work / "resources.jsonl",
                         work / "preflight.json"])
        if (finish["hashes"] != actual or start["plan"] != actual["plan.json"]
                or not previous <= start["start"] <= finish["end"] <= start["deadline"]
                or plan["inputs"]["study"] != seal["study_sha"] or plan["seed"] != int(folder.parent.name)):
            raise ValueError("Job integrity failure")
        previous = finish["end"]
        _verify_source(plan)
        model = models[folder.parent.name]
        trained = model["trained"]
        if folder.name == "train":
            if trained != result:
                raise ValueError("Training receipt changed")
            _check_training(folder.parent, trained, plan["seed"], seal["study_sha"])
            verify_steps(work / "sgd.jsonl")
        elif folder.name == "pilot":
            if sha(work / "pilot.json") != result["pilot_sha"]:
                raise ValueError("Pilot file changed")
            _verify_pilot(work, CALIBRATION_SHA256, ROLES_SHA256, model_sha=trained["checkpoint_sha"])
            if any(model["fixed"][k] != result["pilot"][name] for k, name in PILOT_NAMES.items()):
                raise ValueError("Invalid fixed control")
        elif folder.name == "exact":
            if sha(work / "exact-table.json") != result["table_sha"]:
                raise ValueError("Exact table changed")
            _exact(work / "exact-table.json", Path(plan["pilot"]))
        elif folder.name == "fixed":
            if list(result["fixed"]) != list(EXTRA):
                raise ValueError("Unexpected fixed cohort")
            for name in EXTRA:
                row = model["fixed"][name]
                _check_charge(work / name, 200)
                if (row != result["fixed"][name] or row["genotype"] != study["recipes"][name]
                        or row["receipt_sha256"] != sha(work / name / "receipt.json")):
                    raise ValueError("Invalid transfer record")
        else:
            label = folder.name
            rows = model["arms"][label]
            if (result["label"] != label or result["attempts"] != rows
                    or progress(rows, model["fixed"]["S0"], model["fixed"]["DR"]) != result["progress"]):
                raise ValueError("Different search outcome")
            verify_arm(work, read(plan["context"]), result, end)
            for row in rows:
                if not row.get("failure"):
                    validate_owner(row, trained)
        require_time(end)
    for row in panel["packages"].values():
        validate_owner(row, models[str(row["seed"])]["trained"])
    return panel


def report(root):
    start = now()
    output = root / "report"
    output.mkdir()
    study = read(root / "study.json")
    end = min(start + profile()["seconds"]["report"], study["deadline"])
    env = environment(True)
    if env["python"] != "3.11.5":
        raise RuntimeError("Report requires the isolated Python 3.11.5 environment")
    require_time(end)
    panel = replay(root, end)
    digest = sha(root / "selection.json")
    publish(output / "admission.json", dict(started=start, deadline=end, versions=env, selection=digest))
    scores, receipts, failed, predictions = {}, {}, {}, {}
    for i, (key, package) in enumerate(panel["packages"].items(), 1):
        if sha(root / "selection.json") != digest:
            raise ValueError("Panel changed after replay")
        folder = output / str(i)
        result = job(root, "c_report", package["seed"], folder, end,
                     key=key, position=i, seal=root / "selection.json")
        path = folder / "work"
        charge = path / "report-charges.jsonl"
        if (result["manifest_sha"] != key or result["seal"] != digest
                or read(charge) != dict(name=key, role="Vreport", rows=4000, manifest_sha=key)):
            raise ValueError("Report charge or key changed")
        receipts[key] = hashes([charge, path / "result.json", path / "supervisor.json"])
        if result["status"] == "unavailable":
            failed[key] = result["reason"]
            continue
        vector = path / "classes.bin"
        if (len(vector.read_bytes()) != 4000 or result["prediction_sha"] != sha(vector)
                or result["quality"]["rows"] != 4000):
            raise ValueError("Incomplete report or unbound predictions")
        scores[key] = result["quality"]
        predictions[key] = vector.read_bytes()
        receipts[key]["classes.bin"] = sha(vector)
    disagreements = []
    for a, b in combinations(predictions, 2):
        if panel["packages"][a]["seed"] == panel["packages"][b]["seed"]:
            disagreements.append([a, b, sum(x != y for x, y in zip(predictions[a], predictions[b]))])
    outcome = conclusions(panel["models"], scores)
    publish(output / "result.json", dict(selection=digest, scores=scores, failed=failed, receipts=receipts,
            disagreements=disagreements, decision=outcome, seconds=now()-start, versions=env))
    require_time(end)
    print("Completed C4", len(scores), "files", outcome["decisions"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("search", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--uuid")
    args = parser.parse_args()
    if args.stage == "search" and args.data and args.uuid:
        search(args.root.resolve(), args.data.resolve(strict=True), args.uuid)
    elif args.stage == "report" and not args.data and not args.uuid:
        report(args.root.resolve(strict=True))
    else:
        parser.error("--data and --uuid are required only for search")


if __name__ == "__main__":
    main()
