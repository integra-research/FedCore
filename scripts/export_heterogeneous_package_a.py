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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    evidence = load_results(args.run)
    with args.destination.open("x", encoding="utf-8", newline="\n") as file:
        file.write(portable_json(evidence))
