"""Evaluate only previously unstarted Vreport jobs under the original absolute CPU deadline."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.finish_heterogeneous_package_a import (
    REMAINING, REPORT_SNAPSHOT, SELECTION, check_report_prefix, verify_job, publish, require_time, sha,
    _revision, _source_files, _verify_source, _run_child,
)
from scripts.package_a_report_prefix import objects


def interrupted(folder, key):
    work = folder / "work"
    state = json.loads((work / "supervisor.json").read_text())
    paid = objects(work / "report-charges.jsonl")
    if (state["returncode"] not in (0xC0000005, 0xC0000409) or not state["owned_gone"] or state["terminated"]
            or state["status"] != "failed" or state["failure_operation"] != "check_owned_processes"
            or paid != [dict(name=key, role="Vreport", rows=4000, manifest_sha=key)]
            or any((work / f).exists() for f in ("result.json", "report.jsonl"))):
        raise ValueError("Unexpected interruption. No further work.")
    return dict(key=key, interrupted=state["returncode"], peak=state["peak_sampled_rss"],
                hashes={item: sha(folder / item) for item in
                        ("plan.json", "work/report-charges.jsonl", "work/data.json", "work/runtime.json",
                         "work/supervisor.json", "work/resources.jsonl", "work/stderr.log")})


def remaining(root):
    root = root.resolve(strict=True)
    old, selection, charges, previous = check_report_prefix(root)
    out = root.with_name(root.name + "-report")
    protocol = json.loads((out / "protocol.json").read_text())
    deadline, revision, sources = protocol["deadline"], protocol["source_revision"], protocol["source_files"]
    keys = list(selection["packages"])[1:]
    if (protocol["order"] != keys or deadline != protocol["started_at"] + REMAINING
            or protocol["snapshot"] != REPORT_SNAPSHOT or protocol["selection_sha256"] != SELECTION
            or revision != _revision() or _source_files("a_report") != sources or len(keys) != 8
            or (out / "summary.json").exists() or any((out / str(i)).exists() for i in range(3, 9))):
        raise ValueError("Only unstarted report jobs in the original window are eligible")
    first = verify_job(root, out / "1", keys[0], selection, deadline, sources, revision)
    if json.loads((out / "failure.json").read_text())["jobs"] != [first]:
        raise ValueError("Invalid completed prefix")
    jobs = [first, interrupted(out / "2", keys[1])]
    require_time(deadline, reserve=30.)
    publish(out / "tail.json", dict(first_unstarted=3, deadline=deadline, protocol=sha(out / "protocol.json"),
            failure=sha(out / "failure.json"), source=sha(Path(__file__)), attempts=keys[2:]))
    for index, key in enumerate(keys[2:], 3):
        require_time(deadline, reserve=30.)
        if _revision() != revision:
            raise ValueError("Revision changed")
        folder = out / str(index)
        folder.mkdir()
        plan = dict(old, single_report=key, position=index, source_revision=revision, source_files=sources,
                    hard_deadline=deadline, outer_deadline=deadline, started_at=time.perf_counter(), uuid=None,
                    gpu_observer=None)
        _verify_source(plan)
        file, work = folder / "plan.json", folder / "work"
        publish(file, plan)
        original = sha(file)
        try:
            _run_child(file, work, deadline=deadline)
        except RuntimeError:
            record = interrupted(folder, key)
        else:
            record = verify_job(root, folder, key, selection, deadline, sources, revision)
        _verify_source(plan)
        if sha(file) != original:
            raise ValueError("Report plan changed")
        jobs.append(record)
        print(index, record.get("interrupted", "completed"), flush=True)
    require_time(deadline)
    publish(out / "tail-summary.json", dict(status="accounted", jobs=jobs, protocol_sha=sha(out / "protocol.json"),
            elapsed=time.perf_counter()-protocol["started_at"], continuation=sha(out / "tail.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    remaining(cli.parse_args().run)
