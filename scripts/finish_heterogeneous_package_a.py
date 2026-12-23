"""Resume the sealed CPU report once, using one isolated job per remaining model."""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fedcore.experiments.heterogeneous_local import publish, require_time, sha  # noqa: E402
from scripts.package_a_report_prefix import (  # noqa: E402
    REMAINING, REPORT_DEBIT, REPORT_SNAPSHOT, SELECTION, check_report_prefix, verify_job,
)
from scripts.run_heterogeneous_local import _run_child, _source_files, _verify_source  # noqa: E402
from scripts.run_heterogeneous_package_a import _revision  # noqa: E402


def finish(root):
    root = root.resolve(strict=True)
    old, selection, charges, previous = check_report_prefix(root)
    out = root.with_name(root.name + "-report")
    keys = list(selection["packages"])[1:]
    if (len(keys) != 8 or keys[0] != charges[1]["manifest_sha"]
            or len(previous) != 1 or previous[0]["manifest_sha"] in keys):
        raise ValueError("Invalid resumption order")
    revision, sources = _revision(), _source_files("a_report")
    allowed = {"scripts/run_heterogeneous_local.py", "scripts/package_a_report_prefix.py",
               "scripts/finish_heterogeneous_package_a.py"}
    original = old["source_files"]
    if any(sources.get(k) != original.get(k) for k in (sources.keys() | original.keys()) - allowed):
        raise ValueError("The original numerical code must not change")
    _verify_source(dict(old, source_files=sources))
    out.mkdir(exist_ok=False)
    start = time.perf_counter()
    deadline = start + REMAINING
    publish(out / "protocol.json", dict(started_at=start, deadline=deadline, source_revision=revision, order=keys,
            source_files=sources, snapshot=REPORT_SNAPSHOT, selection_sha256=SELECTION, initial_seconds=REPORT_DEBIT))
    jobs = []
    try:
        for index, key in enumerate(keys, 1):
            require_time(deadline, reserve=30.)
            if _revision() != revision:
                raise ValueError("Revision changed during report")
            folder = out / str(index)
            folder.mkdir()
            plan = dict(old, single_report=key, position=index, source_revision=revision, source_files=sources, hard_deadline=deadline,
                        outer_deadline=deadline, started_at=time.perf_counter(), uuid=None, gpu_observer=None)
            _verify_source(plan)
            file, work = folder / "plan.json", folder / "work"
            publish(file, plan)
            original = sha(file)
            _run_child(file, work, deadline=deadline)
            _verify_source(plan)
            if sha(file) != original:
                raise ValueError("Report plan changed")
            jobs.append(verify_job(root, folder, key, selection, deadline, sources, revision))
            print(f"CPU report {index}/{len(keys)} verified", flush=True)
        require_time(deadline)
        publish(out / "summary.json", dict(status="completed", jobs=jobs, protocol_sha=sha(out / "protocol.json"),
                                            elapsed=time.perf_counter() - start))
    except Exception as exc:
        publish(out / "failure.json", dict(status="incomplete", jobs=jobs, elapsed=time.perf_counter() - start,
                                            reason=repr(exc)))
        raise


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    finish(cli.parse_args().run)
