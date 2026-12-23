"""One CPU-only environment control and at most three previously missing scores."""
import argparse
import hashlib
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.export_heterogeneous_package_a import read, load_results, portable_json
from scripts.finish_heterogeneous_package_a import (
    SELECTION, _revision, _run_child, _source_files, _verify_source, publish, require_time, sha, verify_job,
)
from scripts.finish_heterogeneous_package_a_tail import interrupted

PRIOR = "293c7641819d0296b02e2d34f15e87049e836359b16b349fcc075d26cec36d58"
ORDER = (1, 2, 3, 8)
SECONDS = 334


def matches(control, score):
    return bool(score and score["rows"] == control["rows"] == 4000 and score["accuracy"] == control["accuracy"]
                and abs(score["cross_entropy"] - control["cross_entropy"]) <= 1e-12)


def check_one(root, folder, protocol, selection):
    pos = int(folder.name)
    key = list(selection["packages"])[pos]
    plan, work = read(folder / "plan.json"), folder / "work"
    runtime = read(root / "a_report/work/runtime.json")
    if (plan["position"] != pos or plan["single_report"] != key or plan["cpu311"] is not True
            or plan["hard_deadline"] != protocol["deadline"] or plan["source_files"] != protocol["sources"]
            or plan["source_revision"] != protocol["revision"] or plan["uuid"] is not None
            or plan["inputs"]["selection"] != SELECTION or read(work / "runtime.json") != dict(runtime, torch="2.2.0+cpu")
            or sha(work / "data.json") != sha(root / "a_report/work/data.json")):
        raise ValueError("Invalid environment or input")
    if read(work / "supervisor.json")["returncode"]:
        return dict(interrupted(folder, key), score=None)
    receipt = verify_job(root, folder, key, selection, protocol["deadline"], protocol["sources"],
                         protocol["revision"], cpu311=True)
    return dict(receipt, score=read(work / "result.json")["score"])


def run(root):
    root = root.resolve(strict=True)
    prior = load_results(root)
    if (sys.version_info[:2] != (3, 11) or hashlib.sha256(portable_json(prior).encode()).hexdigest() != PRIOR):
        raise ValueError("Expected Python 3.11 and the sealed six-score snapshot")
    old = root.with_name(root.name + "-report")
    selection = read(root / "a_series/work/selection.json")
    source = _source_files("a_report")
    files = read(old / "protocol.json")["source_files"]
    if any(source.get(k) != files.get(k) for k in (source.keys() | files.keys()) - {
            "scripts/run_heterogeneous_local.py", "scripts/package_a_report_prefix.py"}):
        raise ValueError("Numerical code changed")
    out = root.with_name(root.name + "-cpu311")
    out.mkdir(exist_ok=False)
    start, jobs = time.perf_counter(), []
    end = start + SECONDS
    protocol = dict(start=start, deadline=end, prior=PRIOR, python=sys.version.split()[0], selection=SELECTION,
                    sources=source, revision=_revision(), script=sha(Path(__file__)), order=ORDER)
    publish(out / "protocol.json", protocol)
    try:
        for i in ORDER:
            require_time(end, reserve=45.)
            job = out / str(i)
            plan = dict(read(old / str(i) / "plan.json"), started_at=time.perf_counter(), cpu311=True,
                        source_revision=protocol["revision"], source_files=source, outer_deadline=end, hard_deadline=end)
            if (plan["position"] != i or plan["single_report"] != list(selection["packages"])[i]
                    or plan["stage"] != "a_report" or plan["uuid"] is not None or plan["inputs"]["selection"] != SELECTION
                    or plan["gpu_observer"] is not None or _revision() != protocol["revision"]):
                raise ValueError("Changed job")
            _verify_source(plan)
            job.mkdir()
            publish(job / "plan.json", plan)
            try:
                _run_child(job / "plan.json", job / "work", deadline=end)
            except RuntimeError:
                interrupted(job, plan["single_report"])
            _verify_source(plan)
            record = check_one(root, job, protocol, selection)
            jobs.append(record)
            print(i, record["score"], "seconds remaining", round(end-time.perf_counter(), 1), flush=True)
            if i == 1 and not matches(prior["packages"][record["key"]]["vreport"], record["score"]):
                raise ValueError("D01 did not reproduce")
        require_time(end)
    finally:
        publish(out / "summary.json", dict(elapsed=math.ceil(time.perf_counter()-start), jobs=jobs,
                                          protocol=sha(out / "protocol.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    run(cli.parse_args().run)
