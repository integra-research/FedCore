"""Run one Windows ResNet18 package A under a single non-renewable wall clock."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedcore.experiments.heterogeneous_local import MODEL_SHA, publish, require_time, sha  # noqa: E402
from fedcore.experiments.heterogeneous_package_a_checks import A_GPU, A_STAGES  # noqa: E402
from fedcore.experiments.heterogeneous_package_a_resume import (  # noqa: E402
    DEBIT_SECONDS, OLD_STAGES, validate_interruption,
)
from scripts.run_heterogeneous_local import (  # noqa: E402
    _completed_worker, _read_receipt, _run_child, _source_files, _verify_source,
)

WINDOWS = ((900, ("a_inputs",)), (2400, ("a_pilot", "a_exact")),
           (3000, ("a_series",)), (900, ("a_report",)))
ARTIFACTS = {
    "a_inputs": ("inputs_record", "result.json"),
    "a_pilot": ("pilot", "pilot.json"),
    "a_exact": ("exact_table", "exact-table.json"),
    "a_series": ("selection", "selection.json"),
}


def _revision():
    return subprocess.check_output(("git", "rev-parse", "HEAD"), cwd=ROOT, text=True).strip()


def _advance(work, stage, plan, paths, digests):
    """Only an accepted job from this run can issue inputs to the next job."""
    result, receipts = _completed_worker(work)
    if result["status"] != "completed":
        raise RuntimeError(f"Incomplete stage {stage}")
    _verify_source(plan)
    for row, path in zip(("supervisor", "result"), receipts):
        name = f"{stage}_{row}"
        paths[name], digests[name] = str(path), sha(path)
    if stage not in ARTIFACTS:
        return
    name, file = ARTIFACTS[stage]
    path = work / file
    digest = sha(path)
    if stage == "a_pilot" and (not result["gate"]["ready_for_search"] or
                               any(result[k] != v for k, v in _read_receipt(path).items())):
        raise ValueError("Pilot admission is not supported by the completed worker")
    if stage == "a_exact" and result["charged"] != 9:
        raise ValueError("The exact table needs nine independent evaluations")
    if stage == "a_series" and (result["charged"] != 24 or result["selection_sha256"] != digest):
        raise ValueError("Selection is not bound to the 24 paid evaluations")
    paths[name], digests[name] = str(path), digest


def _check_location(root):
    if sys.platform != "win32" or root.drive.upper() != "D:":
        raise ValueError("Use a new local directory on D: under Windows")


def _adopt(previous, paths, digests):
    stages = _read_receipt(previous / "failure.json")["completed"]
    for stage in OLD_STAGES:
        work = previous / stage / "work"
        _completed_worker(work)
        for name, file in (("supervisor", "supervisor.json"), ("result", "result.json")):
            paths[f"{stage}_{name}"] = str(work / file)
        name, file = ARTIFACTS[stage]
        paths[name] = str(work / file)
    digests.update({name: sha(path) for name, path in paths.items()})
    return stages


def run(args):
    from fedcore.experiments.heterogeneous_device import validate_gpu_uuid

    validate_gpu_uuid(args.uuid)
    root = args.output.resolve()
    _check_location(root)
    checkpoint, data_root = args.checkpoint.resolve(strict=True), args.data_root.resolve(strict=True)
    revision = _revision()
    sources = _source_files("a_inputs")
    previous = getattr(args, "resume_exact_from", None)
    continuation, debit, windows = None, 0, WINDOWS
    stages, paths, digests = {}, {}, {}
    if previous:
        previous = previous.resolve(strict=True)
        if root != previous.with_name(previous.name + "-continuation"):
            raise ValueError("Only one sibling continuation directory is allowed")
        continuation = validate_interruption(previous, args.uuid, checkpoint, data_root, sources)
        stages = _adopt(previous, paths, digests)
        debit = DEBIT_SECONDS
        windows = ((2400 - debit, ("a_exact",)), *WINDOWS[2:])
    root.mkdir(exist_ok=False)
    start = time.perf_counter()
    outer = start + 7200. - debit
    publish(root / "protocol.json", dict(schema="fedcore-pareto-a-v1", source_revision=revision, stages=A_STAGES,
            source_files=sources, windows=windows, started_at=start, hard_deadline=outer, checkpoint_sha=MODEL_SHA,
            continuation=continuation, vsearch_rows=184000 + (4000 if continuation else 0),
            split_seed=20261102, model_seed=20261124, series_seed=307, attempts=45, exports=46, updates=8800))
    try:
        for seconds, group in windows:
            deadline = min(outer, time.perf_counter() + seconds)
            for stage in group:
                began = time.perf_counter()
                require_time(deadline, reserve=30.)
                if _revision() != revision or _source_files(stage) != sources:
                    raise RuntimeError("The executor revision changed within package A")
                gpu = stage in A_GPU
                plan = dict(schema="fedcore-pareto-a-v1", stage=stage, source_revision=revision,
                            source_files=sources, started_at=began, hard_deadline=deadline, outer_deadline=outer,
                            uuid=args.uuid if gpu else None, checkpoint=str(checkpoint), data_root=str(data_root),
                            inputs=digests.copy(), **paths, gpu_utilization_limit_pct=None,
                            allow_background_gpu_contexts=gpu, gpu_observer="nvml" if gpu else None,
                            continuation=continuation)
                _verify_source(plan)
                folder = root / stage
                folder.mkdir()
                plan_path = folder / "plan.json"
                publish(plan_path, plan)
                before = sha(plan_path)
                _run_child(plan_path, folder / "work", deadline=deadline)
                if sha(plan_path) != before:
                    raise ValueError("Stage plan changed during execution")
                _advance(folder / "work", stage, plan, paths, digests)
                require_time(deadline)
                stages[stage] = dict(elapsed=time.perf_counter()-began, plan_sha256=before,
                                     result_sha256=sha(folder / "work" / "result.json"))
                print(json.dumps({stage: stages[stage]}), flush=True)
        require_time(outer)
        publish(root / "summary.json", dict(status="completed", elapsed=debit+time.perf_counter()-start,
                                            stages=stages, source_revision=revision))
    except Exception as error:
        publish(root / "failure.json", dict(status="incomplete", error=repr(error), completed=stages,
                                            elapsed=debit+time.perf_counter()-start))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--resume-exact-from", type=Path, help="Only the approved interrupted first ONNX evaluation")
    for name in ("output", "checkpoint", "data-root"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
