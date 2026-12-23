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
