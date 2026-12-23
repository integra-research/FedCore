"""Create a portable package A result from completed receipts, without inference."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fedcore.experiments.heterogeneous_local import sha  # noqa: E402
from fedcore.experiments.heterogeneous_package_a import validate_package_a  # noqa: E402
from fedcore.experiments.heterogeneous_package_a_checks import (  # noqa: E402
    A_GPU, A_STAGES, TAPE_SHA, _check_charge, _exact, _verify_pilot,
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def isolated_results(root, selection, scores, charges, audit):
    """Merge separately supervised scores with the dense result, retaining both D01 charges."""
    from scripts.package_a_report_prefix import (
        REMAINING, REPORT_DEBIT, REPORT_SNAPSHOT, SELECTION, objects, verify_job,
    )
    folder = root.with_name(root.name + "-report")
    if not folder.exists():
        return
    protocol = read(folder / "protocol.json")
    from scripts.finish_heterogeneous_package_a_tail import interrupted
    tail = read(folder / "tail.json")
    summary = read(folder / "tail-summary.json")
    keys = list(selection["packages"])[1:]
    start, end = protocol["started_at"], protocol["deadline"]
    if (summary["status"] != "accounted" or sha(folder / "protocol.json") != summary["protocol_sha"]
            or sha(folder / "tail.json") != summary["continuation"] or tail["protocol"] != summary["protocol_sha"]
            or tail["failure"] != sha(folder / "failure.json") or tail["attempts"] != keys[2:]
            or tail["first_unstarted"] != 3 or tail["deadline"] != end
            or tail["source"] != "76a3c95909e428a1cb4eff83e96706532dccdb3ffca984cd0ff8259fe4f5e4b8"
            or sha(folder / "tail-summary.json") != "47aecb31b1a14c4d2fc79b74f28e1efa7c23ac1ca4b672b65bd4e81a01ac257a"
            or not 0 < summary["elapsed"] <= REMAINING or end != start + REMAINING
            or protocol["initial_seconds"] != REPORT_DEBIT or protocol["snapshot"] != REPORT_SNAPSHOT
            or protocol["selection_sha256"] != SELECTION or protocol["order"] != keys
            or len(keys) != 8 or len(summary["jobs"]) != 8):
        raise ValueError("Isolated report schedule or shared time budget changed")
    cold = folder / "8" / "work"
    startup = read(folder / "startup" / "load.json")
    if (sha(folder / "startup" / "load.json") != summary["startup"]
            or startup["supervisor"] != sha(cold / "supervisor.json") or startup["prior"] != sha(cold.parent / "plan.json")
            or startup["deadline"] != end or startup["prior_charges"] != 9 or startup["unstarted"] != keys[7]
            or any((cold / n).exists() for n in ("data.json", "report-charges.jsonl", "report.jsonl", "result.json"))):
        raise ValueError("Unexpected charge before the final worker loaded data")
    audit.update(startup_returncode=startup["code"], startup_sha=summary["startup"])
    processes, records = set(), []
    boundary = start
    for i, key in enumerate(keys, 1):
        job = (folder / "startup" if i == 8 else folder) / str(i)
        work = job / "work"
        plan = read(job / "plan.json")
        failed = "interrupted" in summary["jobs"][i-1]
        receipt = (interrupted(job, key) if failed else verify_job(
            root, job, key, selection, end, protocol["source_files"], protocol["source_revision"]))
        began = plan["started_at"]
        samples = objects(work / "resources.jsonl")
        ids = {(m["pid"], m["created_at"]) for row in samples for m in row["members"]}
        if (receipt != summary["jobs"][i-1] or not ids or ids & processes or not boundary <= began < end
                or plan["single_report"] != key or plan["position"] != i or plan["hard_deadline"] != end
                or plan["source_files"] != protocol["source_files"] or plan["source_revision"] != protocol["source_revision"]
                or plan["inputs"]["selection"] != SELECTION or plan["uuid"] or any(r["gpu"] is not None for r in samples)
                or any(sha(work / f) != sha(root / "a_report" / "work" / f) for f in ("runtime.json", "data.json"))):
            raise ValueError("Changed, shared or concurrent CPU report worker")
        boundary = began + read(work / "supervisor.json")["elapsed"]
        if boundary > start + summary["elapsed"]:
            raise ValueError("Worker outside the shared report window")
        processes.update(ids)
        if not failed:
            scores["packages"][key]["vreport"] = read(work / "result.json")["score"]
        charges.extend(objects(work / "report-charges.jsonl"))
        audit["stage"]["peak_rss"] = max(audit["stage"]["peak_rss"], receipt["peak"])
        records.append(dict(manifest=key, result=receipt["hashes"].get("work/result.json"),
                            returncode=receipt.get("interrupted", 0),
                            observer=receipt["hashes"]["work/supervisor.json"],
                            charge=receipt["hashes"]["work/report-charges.jsonl"]))
    scores["charged_rows"] = 4000 * len(charges)
    scores["rows"] = 4000 * sum(bool(r["vreport"]) for r in scores["packages"].values())
    audit.update(elapsed=REPORT_DEBIT + summary["elapsed"], isolated_seconds=summary["elapsed"],
                 isolated_workers=len(records), jobs=records, report_revision=protocol["source_revision"],
                 report_summary=sha(folder / "tail-summary.json"), tail_script=tail["source"], report_protocol=summary["protocol_sha"])
    audit["stage"].update(completed=scores["rows"] // 4000, elapsed=77 + summary["elapsed"])


def load_results(root):
    protocol = read(root / "protocol.json")
    partial = not (root / "summary.json").exists()
    if partial:
        from scripts.package_a_report_prefix import check_report_prefix
        check_report_prefix(root)
        summary = read(root / "failure.json")
        summary["stages"] = summary["completed"]
    else:
        summary = read(root / "summary.json")
    expected = A_STAGES[:-1] if partial else A_STAGES
    if (summary["status"] != ("incomplete" if partial else "completed")
            or summary["elapsed"] > 7200 or tuple(summary["stages"]) != expected):
        raise ValueError("An incomplete run is not eligible for the full report")
    stages = {}
    paths = {name: root / name / "work" for name in A_STAGES}
    continuation = protocol.get("continuation")
    interrupted = None
    if continuation:
        from fedcore.experiments.heterogeneous_package_a_resume import FIRST, OLD_STAGES, validate_interruption
        previous = Path(continuation["previous"])
        config = read(paths["a_exact"].parent / "plan.json")
        if (validate_interruption(previous, config["uuid"], Path(config["checkpoint"]), Path(config["data_root"]),
                                  protocol["source_files"]) != continuation
                or config["continuation"] != continuation or summary["elapsed"] < continuation["seconds_charged"]):
            raise ValueError("Invalid evidence for the one interrupted export")
        prior = read(previous / "protocol.json")
        paths.update({k: previous / k / "work" for k in OLD_STAGES})
        initial = previous / "a_exact" / "work"
        stopped = read(initial / "supervisor.json")
        interrupted = {k: v for k, v in continuation.items() if k != "previous"}
        interrupted.update(workflow=FIRST, supervisor_sha256=sha(initial / "supervisor.json"),
                           failed_stage_seconds=stopped["elapsed"], operation=stopped["failure_operation"])
    gpu, settings = None, None
    data = read(paths["a_inputs"] / "data.json")
    for stage, work in paths.items():
        if partial and stage == "a_report":
            continue
        owner = prior if continuation and stage in OLD_STAGES else protocol
        plan = read(work.parent / "plan.json")
        result = read(work / "result.json")
        supervisor = read(work / "supervisor.json")
        meta = summary["stages"][stage]
        runtime = read(work / "runtime.json")
        if bool(plan.get("continuation")) != bool(owner.get("continuation")):
            raise ValueError("Unexpected change in continuation policy")
        if (result["status"] != "completed" or supervisor["status"] != "completed" or supervisor["returncode"]
                or not supervisor["owned_gone"] or supervisor["terminated"]
                or plan["source_revision"] != owner["source_revision"]
                or plan["source_files"] != owner["source_files"] or data != read(work / "data.json")
                or sha(work / "result.json") != meta["result_sha256"]
                or sha(work.parent / "plan.json") != meta["plan_sha256"]
                or any(sha(plan[k]) != h for k, h in plan["inputs"].items())
                or plan["hard_deadline"] > owner["hard_deadline"]
                or plan["started_at"] + meta["elapsed"] > plan["hard_deadline"]):
            raise ValueError(f"Unverified stage {stage}")
        stages[stage] = dict(meta, peak_rss=supervisor["peak_sampled_rss"],
                             supervisor_sha256=sha(work / "supervisor.json"))
        if stage in A_GPU:
            if gpu is None:
                gpu = plan["uuid"]
            environment = {k: v for k, v in runtime.items() if k != "gpu"}
            if settings is None:
                settings = environment
            if (plan["uuid"].lower() != gpu.lower() or runtime["gpu"]["actual_uuid"].lower() != gpu.lower()
                    or environment != settings or runtime["matmul_tf32"] or runtime["cudnn_tf32"]):
                raise ValueError("Inconsistent GPU identity")
            samples = (work / "resources.jsonl").read_text(encoding="utf-8").splitlines()
            available = [json.loads(row)["gpu"]["free_bytes"] for row in samples]
            stages[stage].update(peak_torch_bytes=result["peak_torch_reserved_bytes"],
                                 minimum_free_gpu_bytes=min(available), observations=len(available))
        elif runtime["gpu"] is not None:
            raise ValueError("CPU-only stage ran with GPU")
    pilot_root, series, report = paths["a_pilot"], paths["a_series"], paths["a_report"]
    pilot = _verify_pilot(pilot_root, data["calibration_sha"], data["roles_sha"])
    table = _exact(paths["a_exact"] / "exact-table.json", pilot_root / "pilot.json")
    digest = read(series / "result.json")["selection_sha256"]
    selection = validate_package_a(series / "selection.json", digest, time.perf_counter() + 600)
    report_audit = None
    if partial:
        from scripts.package_a_report_prefix import report_evidence
        scores, charges, report_audit = report_evidence(root, selection)
        isolated_results(root, selection, scores, charges, report_audit)
        stages["a_report"] = report_audit["stage"]
        summary["elapsed"] = report_audit["elapsed"]
    else:
        scores = read(report / "result.json")
        charges = [json.loads(line) for line in (report / "report-charges.jsonl").read_text().splitlines()]
    identities = [row["manifest_sha"] for row in charges]
    if ((not partial and (len(identities) != len(set(identities)) or len(identities) > 9
                           or set(identities) != set(selection["packages"])))
            or set(selection["packages"]) != set(scores["packages"])
            or any(row["rows"] != 4000 or row["role"] != "Vreport" for row in charges)
            or scores["charged_rows"] != 4000 * len(charges)
            or scores["rows"] != 4000 * sum(p["vreport"] is not None for p in scores["packages"].values())
            or selection["slots"] != scores["slots"] or digest != scores["selection_sha256"]
            or selection["tape_sha256"] != TAPE_SHA or selection["pilot_sha256"] != sha(pilot_root / "pilot.json")):
        raise ValueError("The report does not match the sealed package identities")
    for key, artifact in selection["packages"].items():
        result = scores["packages"][key]
        if (artifact["model_sha"] != result["model_sha"] or result["vsearch"] != artifact["quality"]
                or result["bytes"] != artifact["bytes"]
                or (result["vreport"] is not None and result["vreport"]["rows"] != 4000)):
            raise ValueError("Invalid reported package")
    attempts = selection["attempts"]
    if [a["workflow"] for a in attempts] != read(paths["a_inputs"] / "result.json")["workflows"]:
        raise ValueError("Changed attempt order")
    for attempt in attempts:
        if attempt["quality"] is not None:
            _check_charge(series / f"D{attempt['attempt']:02d}", 200)
    receipts = [read(f) for work in (pilot_root, paths["a_exact"], series)
                for f in work.rglob("receipt.json")]
    events = [json.loads(line) for work in (pilot_root, paths["a_exact"], series)
              for f in work.rglob("progress.jsonl") for line in f.read_text(encoding="utf-8").splitlines()]
    cost = dict(cycles=len(receipts), updates=sum(r["sgd_attempted"] for r in receipts),
                completed_steps=sum(r["sgd_completed"] for r in receipts),
                exports=sum(e["event"] == "export_charged" for e in events),
                vsearch=sum(e["rows"] for e in events if e["event"] == "quality_charged"),
                vreport=scores["rows"], charged_vreport=sum(row["rows"] for row in charges))
    expected_rows = 188000 if continuation else 184000
    if (cost["cycles"] != 45 or cost["updates"] > 8800 or cost["exports"] > 46 or cost["vsearch"] != expected_rows
            or cost["charged_vreport"] > (40000 if partial else 36000) or summary["elapsed"] > 7200):
        raise ValueError("Package A cost bounds violated")

    def compact(row):
        return dict(bytes=row["bytes"], quality=row["quality"], manifest_sha=row["manifest_sha"],
                    onnx_bytes=(Path(row["manifest"]).parent / "model.onnx").stat().st_size,
                    model_sha=read(Path(row["manifest"]))["model_sha256"], seconds=row["seconds"],
                    seconds_scope=row.get("seconds_scope", "cycle"))

    controls = {k: compact(v) for k, v in pilot["rows"].items()}
    controls["Q_alternative"] = compact(pilot["rows"]["Q_only"]["placement"])
    cells = []
    for row in table["trace"]:
        artifact = table["artifacts"][row["workflow_fingerprint"]]
        cells.append(dict(cell=row["attempt_id"], front=row in table["front"], quality_accepted=row["quality_accepted"],
                          choices={g["aliases"][0]: g["recipe"] for g in row["genotype"]["genes"]
                                   if g["aliases"][0] in table["blocks"]},
                          **compact(artifact)))
    public = [{k: v for k, v in a.items() if k not in ("manifest", "failure")} for a in attempts]
    comparisons = []
    for row in public[8:]:
        parent = public[0 if row["attempt"] <= 16 else 1]
        block = row["genotype"]["genes"][(row["attempt"] - 9) % 8]["aliases"][0]
        delta = {}
        if row["quality"] is not None:
            delta = dict(delta_ce=row["quality"]["cross_entropy"] - parent["quality"]["cross_entropy"],
                         delta_top1_pp=100 * (row["quality"]["accuracy"] - parent["quality"]["accuracy"]),
                         delta_bytes=row["bytes"] - parent["bytes"],
                         fits_size=[row["bytes"] <= limit for limit in selection["caps"]])
        comparisons.append(dict(attempt=row["attempt"], parent=parent["attempt"], block=block, **delta))
    return dict(schema="fedcore-pareto-a-report-v1", source=protocol["source_revision"], data=data,
                runtime=settings, stages=stages, elapsed=summary["elapsed"], continuation=interrupted,
                report_audit=report_audit, seed=selection["seed"], caps=selection["caps"], cost=cost, controls=controls, exact=cells,
                gate=pilot["gate"], attempts=public, comparisons=comparisons, progress=selection["progress"],
                slots=selection["slots"],
                packages=scores["packages"], control_fits_20=scores["control_fits_20"],
                evidence=dict(selection=digest, tape=TAPE_SHA, journal=selection["journal_sha256"],
                              order=selection["plan_sha256"], pilot=selection["pilot_sha256"],
                              table=sha(paths["a_exact"] / "exact-table.json"),
                              report_charges=sha(report / "report-charges.jsonl"), summary=sha(root / ("failure.json" if partial else "summary.json"))))


def portable_json(evidence):
    """Keep long lists reviewable as one record per line, without changing float precision."""
    def encode(item):
        return json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True)

    def format_field(value):
        if isinstance(value, dict):
            return "{\n    " + ",\n    ".join(encode(k) + ": " + encode(v) for k, v in value.items()) + "\n  }"
        if isinstance(value, list):
            return "[\n    " + ",\n    ".join(encode(v) for v in value) + "\n  ]"
        return encode(value)

    return "{\n  " + ",\n  ".join(encode(k) + ": " + format_field(v) for k, v in evidence.items()) + "\n}\n"


def include_cpu311(root, evidence):
    """Attach independent scores while keeping the original environment's nulls and D01 intact."""
    import hashlib
    from scripts.verify_package_a_cpu311 import PRIOR, SECONDS, ORDER, SELECTION, check_one, matches
    folder = root.with_name(root.name + "-cpu311")
    if not folder.exists():
        return
    protocol = read(folder / "protocol.json")
    summary = read(folder / "summary.json")
    elapsed, start = summary["elapsed"], protocol["start"]
    if (hashlib.sha256(portable_json(evidence).encode()).hexdigest() != PRIOR or protocol["prior"] != PRIOR
            or protocol["selection"] != SELECTION or protocol["order"] != list(ORDER)
            or not protocol["python"].startswith("3.11.") or len(summary["jobs"]) != 4
            or protocol["deadline"] != start + SECONDS or not 0 < elapsed <= SECONDS
            or summary["protocol"] != sha(folder / "protocol.json") or sha(folder / "summary.json") != "8aa6673499cb7c4e3b9d737433e5185a9caf54f09cc0d9a503018a07c37e25c4"):
        raise ValueError("Invalid CPU recheck protocol")
    selection = read(root / "a_series/work/selection.json")
    stage = evidence["stages"]["a_report"].copy()
    cost = evidence["cost"]
    boundary, workers, jobs = start, set(), []
    for pos, original in zip(ORDER, summary["jobs"]):
        job = folder / str(pos)
        record = check_one(root, job, protocol, selection)
        began = read(job / "plan.json")["started_at"]
        if record != original or began < boundary or not record["score"] or tuple(record["worker"]) in workers:
            raise ValueError("Missing or concurrent CPU recheck")
        boundary = began + read(job / "work/supervisor.json")["elapsed"]
        workers.add(tuple(record["worker"]))
        key, score = record["key"], record["score"]
        package = evidence["packages"][key]
        if (boundary > start + elapsed or (pos == 1 and not matches(package["vreport"], score))
                or (pos != 1 and package["vreport"])):
            raise ValueError("CPU recheck control, deadline or slot mismatch")
        package["vreport_cpu311"] = score
        cost["charged_vreport"] += 4000
        cost["vreport"] += 4000 * (pos != 1)
        stage["peak_rss"] = max(stage["peak_rss"], record["peak"])
        jobs.append(dict(manifest=key, hashes=record["hashes"]))
    if cost["charged_vreport"] != 56000 or cost["vreport"] != 36000 or stage["elapsed"] + elapsed > 900:
        raise ValueError("Invalid CPU totals")
    evidence["cpu311"] = dict(python=protocol["python"], prior=PRIOR, revision=protocol["revision"], elapsed=elapsed,
        runtime=read(folder / "1/work/runtime.json"), jobs=jobs, protocol=summary["protocol"], summary=sha(folder / "summary.json"))
    evidence["elapsed"] += elapsed
    evidence["stages"]["a_report"] = dict(stage, completed=cost["vreport"] // 4000, elapsed=stage["elapsed"] + elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    evidence = load_results(args.run)
    include_cpu311(args.run, evidence)
    with args.destination.open("x", encoding="utf-8", newline="\n") as file:
        file.write(portable_json(evidence))
