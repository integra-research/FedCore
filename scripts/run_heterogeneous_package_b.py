"""Run one sequential Package B search, then open its sealed panel once in CPU-only Python."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedcore.experiments.heterogeneous_local import (  # noqa: E402
    LocalCV, append, publish, require_time, sha,
)
from fedcore.experiments.heterogeneous_package_a import _measurement, validate_package_a  # noqa: E402
from fedcore.experiments.heterogeneous_package_a_checks import (  # noqa: E402
    _check_charge, _exact, _verify_pilot,
)
from fedcore.experiments.heterogeneous_package_b import (  # noqa: E402
    SEEDS, decision, named_order, profile, read, schedule, seal_panel, validate_proposals,
)
from scripts.run_heterogeneous_local import (  # noqa: E402
    _completed_worker, _run_child, _source_files, _verify_source,
)
from scripts.run_heterogeneous_package_a import _revision  # noqa: E402


def environment(clean):
    names = ("torch", "numpy", "onnx", "onnxruntime")
    if not clean:
        names += ("torchvision", "thegolem", "fedot")
    result = dict(python=platform.python_version(), **{name: version(name) for name in names})
    if (sys.version_info[:2] != ((3, 11) if clean else (3, 10))
            or result["torch"] != ("2.2.0+cpu" if clean else "2.2.0+cu121")
            or result["numpy"] != "1.26.4" or result["onnx"] != "1.16.2" or result["onnxruntime"] != "1.18.1"
            or (not clean and (result["thegolem"], result["fedot"], result["torchvision"])
                != ("0.4.1", "0.7.5", "0.17.0+cu121"))
            or (clean and any("export-deps" in item.lower() for item in sys.path))):
        raise ValueError(f"Incorrect interpreter for package B: {result}")
    return result


def admit(previous, deadline):
    spec = profile()
    env = environment(False)
    series = previous / "a_series"
    work = series / "work"
    path = series / "plan.json"
    if sha(path) != spec["archive_plan"] or sha(work / "supervisor.json") != spec["archive_supervisor"]:
        raise ValueError("Unrecognized package A")
    _completed_worker(work)
    old = read(path)
    sources = _source_files("b_search")
    archived = dict(old["source_files"])
    wrapper = "scripts/run_heterogeneous_local.py"
    if (archived.pop(wrapper) != spec["archive_wrapper"]
            or any(sources.get(k) != v for k, v in archived.items())
            or any(sha(old[k]) != v for k, v in old["inputs"].items())):
        raise ValueError("The A evaluator or its inputs changed")
    selection = validate_package_a(work / "selection.json", spec["selection"], deadline)
    pilot = Path(old["pilot"])
    _verify_pilot(pilot.parent, read(work / "data.json")["calibration_sha"], selection["roles_sha256"])
    _exact(Path(old["exact_table"]), pilot)
    for i in range(1, 25):
        _check_charge(work / f"D{i:02d}", 200)
    cv = LocalCV(old["checkpoint"], old["data_root"], deadline)
    orders = {str(seed): named_order(cv.space, seed) for seed in SEEDS}
    if orders["307"] != [r["canonical_attempt_key"] for r in selection["attempts"]]:
        raise ValueError("The archived control is not D307")
    return dict(profile=spec, orders=orders, tape=selection["tape_sha256"], data=selection["data_sha256"],
                roles=selection["roles_sha256"], uuid=old["uuid"], pilot=read(work / "d-plan.json")["pilot"],
                source_files=sources, source_revision=_revision(), versions=env,
                checkpoint=old["checkpoint"], data_root=old["data_root"], archive=str(work / "selection.json"))


def job(root, folder, study, start, end, *, label=None, key=None, position=None):
    clean = key is not None
    if end - start <= 30 or _revision() != study["source_revision"]:
        raise RuntimeError("Insufficient time or changed checkout")
    inputs = dict(study=root / "study.json")
    if clean:
        inputs["seal"] = root / "selection.json"
    plan = dict(stage="b_report" if clean else "b_search", source_files=study["source_files"],
                source_revision=study["source_revision"], started_at=start, hard_deadline=end, outer_deadline=end,
                checkpoint=study["checkpoint"], data_root=study["data_root"], label=label,
                uuid=None if clean else study["uuid"], gpu_observer=None if clean else "nvml",
                gpu_utilization_limit_pct=None, allow_background_gpu_contexts=not clean,
                cpu311=clean, single_report=key, position=position, versions=environment(clean),
                inputs={k: sha(v) for k, v in inputs.items()}, **{k: str(v) for k, v in inputs.items()})
    _verify_source(plan)
    folder.mkdir()
    publish(folder / "plan.json", plan)
    _run_child(folder / "plan.json", folder / "work", deadline=end)
    result, receipts = _completed_worker(folder / "work")
    _verify_source(plan)
    if result["status"] != "completed":
        raise RuntimeError("Worker did not complete")
    return result, {p.name: sha(p) for p in (folder / "plan.json", *receipts)}


def verify_arm(work, study, result, deadline):
    label = result["label"]
    seed, mode = label.split("-")
    journal = work / "search.jsonl"
    events = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    proposals = [e for e in events if e["event"] == "proposal"]
    stats, rows = result["search"], result["attempts"]
    if (sha(journal) != result["journal"] or [e["measurement"] for e in events if e["event"] == "measured_b"] != rows
            or [(e["position"], e["key"]) for e in events if e["event"] == "charged_b"]
            != [(r["attempt"], r["canonical_attempt_key"]) for r in rows]
            or stats["charged_evaluations"] != len(rows) or stats["proposals"] != len(proposals)
            or sorted(e["proposal_id"] for e in proposals) != list(range(1, len(proposals)+1))):
        raise ValueError(f"Inconsistent payment journal: {label}")
    validate_proposals(mode, rows, proposals, study["orders"][seed])
    for row in rows:
        require_time(deadline)
        folder = work / f"attempt-{row['attempt']:02d}"
        if sha(folder / "receipt.json") != row["receipt_sha256"]:
            raise ValueError("Receipt changed")
        if "failure" not in row:
            _check_charge(folder, 200)
            measured = _measurement(folder, row, row["genotype"], study["pilot"]["dense_recovery"]["quality"])
            if any(row[k] != value for k, value in measured.items()):
                raise ValueError("Paid assessment differs from artifacts")

def archived(study):
    path = Path(study["archive"])
    if sha(path) != profile()["selection"]:
        raise ValueError("Archived D307 changed")
    return dict(attempts=read(path)["attempts"], search=dict(status="succeeded", charged_evaluations=24,
                                                            proposals=24, cache_hits=0))


def search(previous, root):
    root.mkdir()
    start = time.perf_counter()
    spec = profile()
    study = admit(previous, start + spec["seconds"]["B1"] - 30)
    publish(root / "study.json", study)
    results = {spec["archived"]: archived(study)}
    receipts = {}
    spent = dict(B1=time.perf_counter()-start, B2=0.)
    for label, group in schedule(spec):
        began = time.perf_counter()
        end = began + min(spec["per_arm"], spec["seconds"][group] - spent[group])
        print("Starting", label, group, spent, flush=True)
        append(root / "clock.jsonl", label=label, group=group, started=began, deadline=end, spent=spent)
        result, hashes = job(root, root / label, study, began, end, label=label)
        if result["label"] != label:
            raise ValueError("Unexpected arm")
        verify_arm(root / label / "work", study, result, end)
        results[label] = result
        receipts[label] = dict(hashes, journal=result["journal"])
        spent[group] += time.perf_counter() - began
        require_time(end)
        append(root / "clock.jsonl", label=label, done=time.perf_counter(), spent=spent, hashes=receipts[label])
        print("Completed", label, result["search"], spent, flush=True)
    closing = time.perf_counter()
    digest = sha(root / "study.json")
    panel = seal_panel(study, digest, results)
    publish(root / "selection.json", panel)
    spent[group] += time.perf_counter() - closing
    if any(total > spec["seconds"][g] for g, total in spent.items()):
        raise TimeoutError("Search envelope expired")
    publish(root / "search-summary.json", dict(study=digest, seal=sha(root / "selection.json"),
                                               spent=spent, receipts=receipts, clock=sha(root / "clock.jsonl")))
    print("Selected", panel["choice"], "unique", len(panel["packages"]), flush=True)


def open_panel(root, study, recorded, deadline):
    if (recorded["study"] != sha(root / "study.json") or recorded["seal"] != sha(root / "selection.json")
            or study["profile"] != profile() or recorded["clock"] != sha(root / "clock.jsonl")):
        raise ValueError("Changed experiment before Vreport")
    results = {study["profile"]["archived"]: archived(study)}
    for label, _ in schedule(profile()):
        folder = root / label
        plan = read(folder / "plan.json")
        result, files = _completed_worker(folder / "work")
        if (plan["inputs"]["study"] != recorded["study"] or plan["label"] != label or result["label"] != label
                or recorded["receipts"][label] != dict({p.name: sha(p) for p in (folder / "plan.json", *files)},
                                                       journal=result["journal"])):
            raise ValueError("Unbound arm")
        _verify_source(plan)
        verify_arm(folder / "work", study, result, deadline)
        results[label] = result
    panel = seal_panel(study, recorded["study"], results)
    if panel != read(root / "selection.json"):
        raise ValueError("Replayed selection differs")
    return panel


def report(root):
    output = root / "report"
    output.mkdir()
    start = time.perf_counter()
    end = start + profile()["seconds"]["report"]
    env = environment(True)
    study = read(root / "study.json")
    recorded = read(root / "search-summary.json")
    panel = open_panel(root, study, recorded, end-30)
    publish(output / "admission.json", dict(selection=recorded["seal"], summary=sha(root / "search-summary.json"),
                                             versions=env, started=start, deadline=end))
    scores, receipts = {}, {}
    for i, (key, package) in enumerate(panel["packages"].items(), 1):
        if sha(root / "selection.json") != recorded["seal"] or sha(root / "study.json") != recorded["study"]:
            raise ValueError("Seal changed")
        folder = output / str(i)
        print("Vreport", i, len(panel["packages"]), key[:12], flush=True)
        result, hashes = job(root, folder, study, time.perf_counter(), end, key=key, position=i)
        charge = folder / "work/report-charges.jsonl"
        if (result["seal"] != recorded["seal"] or result["manifest_sha"] != key or result["quality"]["rows"] != 4000
                or read(charge) != dict(name=key, role="Vreport", rows=4000, manifest_sha=key)):
            raise ValueError("Unexpected Vreport debit")
        scores[key] = dict(result["quality"], bytes=package["bytes"])
        receipts[key] = dict(hashes, charge=sha(charge))
    outcome = decision(panel, scores, study["pilot"]["S0"]["bytes"])
    require_time(end)
    publish(output / "result.json", dict(selection=recorded["seal"], decision=outcome, scores=scores,
                                         versions=env, receipts=receipts, seconds=time.perf_counter()-start))
    print("Mean W-D", outcome["mean"], "C", outcome["proceed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("search", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "search" and args.previous:
        search(args.previous.resolve(strict=True), root)
    elif args.stage == "report" and not args.previous:
        report(root)
    else:
        parser.error("--previous is required only for search")


if __name__ == "__main__":
    main()
