"""Audit one sealed report interrupted during D01. No GPU or model execution here."""
import hashlib
import json
from pathlib import Path
import time

from fedcore.experiments.heterogeneous_local import sha
from fedcore.experiments.heterogeneous_package_a import validate_package_a


REPORT_SNAPSHOT = "56120eb47ecf4a58588432164918d8a61e5959fac1fb9129a7cdb116df1eaad6"
SELECTION = "a85e62ebd4b934161f67702958bb5722593ff66aaf76e136a6ad8533f2bd2a37"
REPORT_DEBIT = 2462
REMAINING = 823  # 900 - ceil(76.9221), including admission


def read(path):
    return Path(path).read_text(encoding="utf-8")


def objects(path):
    return [json.loads(row) for row in read(path).splitlines()]


def check_report_prefix(root):
    paths = ("failure.json", "protocol.json", "a_report/plan.json", "a_report/work/supervisor.json",
             "a_report/work/report-charges.jsonl", "a_report/work/report.jsonl", "a_report/work/data.json",
             "a_report/work/runtime.json", "a_series/work/selection.json")
    files = {f: sha(root / f) for f in paths}
    observed = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if observed != REPORT_SNAPSHOT or (root / "summary.json").exists():
        raise ValueError("The report prefix does not match the recorded interruption")
    work = root / "a_report" / "work"
    plan = json.loads(read(work.parent / "plan.json"))
    if (any(sha(plan[k]) != h for k, h in plan["inputs"].items()) or plan["inputs"]["selection"] != SELECTION
            or (work / "result.json").exists() or plan["uuid"] is not None):
        raise ValueError("Recorded CPU report inputs changed")
    selection = validate_package_a(root / "a_series" / "work" / "selection.json", SELECTION, time.perf_counter() + 300.)
    charges, rows = objects(work / "report-charges.jsonl"), objects(work / "report.jsonl")
    keys = list(selection["packages"])
    if (len(keys) != 9 or [r["manifest_sha"] for r in charges] != keys[:2] or len(rows) != 1
            or rows[0]["manifest_sha"] != keys[0] or rows[0]["quality"]["rows"] != 4000
            or selection["slots"]["uniform_SVD_Q"] != keys[1]):
        raise ValueError("Changed report order or missing dense control")
    return plan, selection, charges, rows


def single_score(cv, plan, work, deadline):
    """Only one immutable CPU deployment is loaded into this worker."""
    import os
    from onnxruntime.capi.onnxruntime_pybind11_state import EPFail, NotImplemented as OrtNotImplemented
    from fedcore.experiments.heterogeneous_local import report_deployments
    from fedcore.experiments.heterogeneous_package_a_checks import TAPE_SHA
    from fedcore.algorithm.heterogeneous.contracts import fingerprint

    path = Path(plan["selection"])
    raw = path.read_bytes()
    if (hashlib.sha256(raw).hexdigest() != SELECTION or plan["inputs"]["selection"] != SELECTION
            or plan["uuid"] is not None or plan["stage"] != "a_report"):
        raise ValueError("Only the frozen CPU report can be resumed")
    selection = json.loads(raw)
    key, index = plan["single_report"], plan["position"]
    packages = selection["packages"]
    if (not 1 <= index <= 8 or list(packages)[index] != key or packages[key]["manifest_sha"] != key
            or selection["data_sha256"] != cv.data.fingerprint or selection["roles_sha256"] != cv.data.roles.sha256
            or len(cv.data.roles.report) != 4000 or selection["pilot_sha256"] != plan["inputs"]["pilot"]
            or fingerprint(cv.tape) != TAPE_SHA or selection["tape_sha256"] != TAPE_SHA):
        raise ValueError("Invalid isolated CPU report position or data")
    result = report_deployments(cv.data, {key: packages[key]}, work, deadline, max_finalists=1,
                                optional_load_errors=(EPFail, OrtNotImplemented))
    return dict(status="completed", key=key, score=result[key], pid=os.getpid(), selection_sha256=SELECTION)


def verify_job(root, folder, key, selection, deadline, sources, revision, *, cpu311=False):
    """Check one completed process against the original data, role and single charge."""
    import math
    work = folder / "work"
    old = root / "a_report" / "work"
    plan = json.loads(read(folder / "plan.json"))
    result = json.loads(read(work / "result.json"))
    supervisor = json.loads(read(work / "supervisor.json"))
    charges = objects(work / "report-charges.jsonl")
    measured = objects(work / "report.jsonl")
    runtime = json.loads(read(old / "runtime.json"))
    if cpu311:
        runtime = dict(runtime, torch="2.2.0+cpu")
    if (plan["source_revision"] != revision or plan["source_files"] != sources or plan["uuid"] is not None
            or plan["hard_deadline"] != deadline or plan["outer_deadline"] != deadline
            or plan["position"] != int(folder.name) or list(selection["packages"])[plan["position"]] != key
            or plan["single_report"] != key or plan["stage"] != "a_report" or plan["inputs"]["selection"] != SELECTION
            or plan.get("cpu311", False) is not cpu311 or json.loads(read(work / "runtime.json")) != runtime
            or sha(work / "data.json") != sha(old / "data.json")
            or supervisor["status"] != "completed" or supervisor["terminated"] or not supervisor["owned_gone"]
            or supervisor["returncode"] != 0 or result["status"] != "completed" or result["key"] != key
            or result["selection_sha256"] != SELECTION):
        raise ValueError("Unverified report worker or input")
    score = result["score"]
    if (charges != [dict(name=key, role="Vreport", rows=4000, manifest_sha=key)]
            or measured != [dict(name=key, manifest_sha=key, quality=score)]
            or (score is None and not (work / "unavailable.jsonl").exists())
            or (score is not None and (score["rows"] != 4000 or not 0 <= score["accuracy"] <= 1
                                        or not 0 <= score["cross_entropy"] < math.inf))):
        raise ValueError("Unexpected charge or invalid CPU measurement")
    samples = objects(work / "resources.jsonl")
    identities = {m["created_at"] for row in samples for m in row["members"] if m["pid"] == result["pid"]}
    if len(identities) != 1 or any(row["gpu"] is not None for row in samples):
        raise ValueError("No matching isolated CPU process")
    return dict(key=key, worker=[result["pid"], identities.pop()], peak=supervisor["peak_sampled_rss"],
                hashes={item: sha(folder / item) for item in
                        ("plan.json", "work/report-charges.jsonl", "work/report.jsonl", "work/data.json",
                         "work/result.json", "work/runtime.json", "work/supervisor.json", "work/resources.jsonl")})

def report_evidence(root, selection):
    """Report each real cost, even if a process failed before returning its metric."""
    plan, sealed, charges, rows = check_report_prefix(root)
    if sealed != selection:
        raise ValueError("Selection differs from the original report")
    old = root / "a_report" / "work"
    stop = json.loads(read(old / "supervisor.json"))
    failure = json.loads(read(root / "failure.json"))
    elapsed = failure["elapsed"]
    peak = stop["peak_sampled_rss"]
    report_seconds = elapsed - 744 - (plan["started_at"] - json.loads(read(root / "protocol.json"))["started_at"])
    proof = dict(snapshot=REPORT_SNAPSHOT, returncode=stop["returncode"], initial_seconds=report_seconds,
                 supervisor_sha256=sha(old / "supervisor.json"), first_charge_sha256=sha(old / "report-charges.jsonl"),
                 first_score_sha256=sha(old / "report.jsonl"), initial_debit=REPORT_DEBIT)
    completed = {r["manifest_sha"]: r["quality"] for r in rows}
    if (len(completed) != len(rows) or len(charges) > 10 or
            any(r["rows"] != 4000 or r["role"] != "Vreport" for r in charges)):
        raise ValueError("Unexpected validation cost or duplicate score")
    packages = {key: dict(bytes=item["bytes"], model_sha=item["model_sha"], vsearch=item["quality"],
                          vreport=completed.get(key)) for key, item in selection["packages"].items()}
    reference = selection["slots"]["uniform_SVD_Q"]
    scores = dict(packages=packages, slots=selection["slots"], selection_sha256=SELECTION,
                  rows=sum(bool(r) for r in completed.values()) * 4000, charged_rows=len(charges)*4000,
                  control_fits_20=packages[reference]["bytes"] <= selection["caps"][1])
    proof.update(elapsed=elapsed, stage=dict(elapsed=report_seconds, peak_rss=peak, completed=len(completed)))
    return scores, charges, proof
