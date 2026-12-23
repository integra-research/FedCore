"""One explicit resumption at the sealed, already exported first exact cell."""
import hashlib
import json
from pathlib import Path
import shutil
import time

from .heterogeneous_local import append, publish, require_time, sha

FIRST = "4ed93347bc0820e63b9d6f05d6495918bef192f5208041b79cbfc52fb178b6c0"
PREFIX = "10d088caf0e70e7c5d81dc0c8b11f872f3c742fa96aa2efa03e94a1d9a74ab43"
MANIFEST = "6388b77ea3c2de409fc47ca67ecde667b05501eca2c725c6fac1f50ee08de0d6"
INTERRUPTION = "d03f3ae2cffab892f98f43efe6653c01622e71ac7ffa9ac810bc6ff026edd078"
DEBIT_SECONDS = 744  # ceil(743.247), including input validation, pilot and stopped cell
OLD_STAGES = ("a_inputs", "a_pilot")
CHANGES = {"scripts/run_heterogeneous_package_a.py", "scripts/run_heterogeneous_local.py",
           "fedcore/experiments/heterogeneous_package_a_checks.py",
           "fedcore/experiments/heterogeneous_package_a_resume.py"}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _capture(root):
    """Hash the unmodified interruption, including the failed supervisor and unfinished cost ledger."""
    exact = "a_exact/work/"
    cell = exact + "exact-cells/" + FIRST + "/"
    names = ["failure.json", "protocol.json", "a_exact/plan.json", "a_pilot/work/pilot.json"]
    names.extend(stage + "/" + name for stage in OLD_STAGES
                 for name in ("plan.json", "work/result.json", "work/supervisor.json"))
    names.extend(exact + name for name in ("supervisor.json", "resources.jsonl", "data.json", "runtime.json",
                                          "exact-table.jsonl", "active-request.json"))
    names.extend(cell + name for name in ("progress.jsonl", "artifact/manifest.json", "artifact/model.onnx"))
    files = {f: sha(root / f) for f in names}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def validate_interruption(root, uuid, checkpoint, data_root, sources):
    """CPU validation only. The original controller must have stopped before returning a score."""
    from .heterogeneous_package_a_checks import _verify_pilot
    from .heterogeneous_search_comparison import _verify_deployed_recipe
    from fedcore.algorithm.heterogeneous.backend import inspect_deployment_files

    exact = root / "a_exact" / "work"
    folder = exact / "exact-cells" / FIRST
    if (_capture(root) != INTERRUPTION or (folder / "receipt.json").exists()
            or (exact / "result.json").exists() or (root / "summary.json").exists()
            or list((exact / "exact-cells").iterdir()) != [folder]):
        raise ValueError("This resumption only covers the saved interrupted first exact cell")
    old = _read(exact.parent / "plan.json")
    previous = old["source_files"]
    if (old["uuid"] != uuid or old["checkpoint"] != str(checkpoint) or old["data_root"] != str(data_root)
            or any(sources.get(k) != previous.get(k) for k in (sources.keys() | previous.keys()) - CHANGES)):
        raise ValueError("Model, data, GPU or numerical source changed since the interrupted evaluation")
    data = _read(exact / "data.json")
    _verify_pilot(root / "a_pilot" / "work", data["calibration_sha"], data["roles_sha"])
    manifest = folder / "artifact" / "manifest.json"
    files = inspect_deployment_files(manifest)
    _verify_deployed_recipe(manifest, files.manifest_sha256, FIRST, _read(exact / "exact-table.jsonl")["genotype"])
    if files.manifest_sha256 != MANIFEST or sha(folder / "progress.jsonl") != PREFIX:
        raise ValueError("Deployment or interrupted charges differ")
    return dict(previous=str(root), interruption=INTERRUPTION, source_revision=old["source_revision"],
                seconds_charged=DEBIT_SECONDS, lost_vsearch_rows=4000, previous_elapsed=_read(root / "failure.json")["elapsed"])


class ContinueExact:
    """The first invocation can only score the retained ONNX. Never call recovery for it."""

    def __init__(self, cv, previous):
        self.cv, self.space, self.data = cv, cv.space, cv.data
        self.original = Path(previous) / "a_exact" / "work" / "exact-cells" / FIRST
        self.used = False

    def evaluate(self, workflow, output, deadline):
        from fedcore.algorithm.heterogeneous.backend import inspect_deployment_files, load_deployment
        from .heterogeneous_runtime import evaluate_loaded

        if self.used:
            if workflow.fingerprint == FIRST:
                raise ValueError("Cannot rescore the interrupted cell twice")
            return self.cv.evaluate(workflow, output, deadline)
        if workflow.fingerprint != FIRST or output.name != FIRST:
            raise ValueError("Exact catalog changed before the interrupted cell")
        self.used = True
        started = time.perf_counter()
        require_time(deadline)
        output.mkdir()
        (output / "artifact").mkdir()
        for name in ("progress.jsonl", "artifact/manifest.json", "artifact/model.onnx"):
            shutil.copyfile(self.original / name, output / name)
        log, path = output / "progress.jsonl", output / "artifact" / "manifest.json"
        files = inspect_deployment_files(path)
        if sha(log) != PREFIX or files.manifest_sha256 != MANIFEST:
            raise ValueError("The continuation did not preserve the export or paid prefix")
        runner = load_deployment(path)
        require_time(deadline)
        append(log, event="quality_charged", artifact="artifact", role="Vsearch", rows=4000,
               at=time.perf_counter(), resumed_from=INTERRUPTION)
        score = evaluate_loaded(runner, self.data.search_batches(), deadline=deadline, expected_rows=4000)
        require_time(deadline)
        ended = time.perf_counter()
        row = dict(manifest=str(path), manifest_sha=MANIFEST, bytes=files.package_bytes, quality=score,
                   workflow=FIRST, seconds=ended-started, seconds_scope="continuation_only")
        publish(output / "receipt.json", dict(schema="heterogeneous-exact-rescore-v1", status="succeeded",
                workflow_fingerprint=FIRST, validation_rows=4000, validation_identity=self.data.roles.sha256 + ":Vsearch",
                sgd_attempted=200, sgd_completed=200, resumed_from=INTERRUPTION, progress_prefix=PREFIX,
                vsearch_charged=8000, started_at=started, ended_at=ended, **row))
        append(log, event="finished", at=time.perf_counter(), status="succeeded")
        return None, row


def verify_rescore(folder, receipt, events):
    raw = (folder / "progress.jsonl").read_bytes().splitlines(keepends=True)
    if (folder.name != FIRST or receipt["resumed_from"] != INTERRUPTION or receipt["manifest_sha"] != MANIFEST
            or receipt["vsearch_charged"] != 8000 or receipt["progress_prefix"] != PREFIX
            or hashlib.sha256(b"".join(raw[:-2])).hexdigest() != PREFIX
            or events[-2].get("resumed_from") != INTERRUPTION or events[-1]["event"] != "finished"):
        raise ValueError("Unexpected second Vsearch charge or changed interrupted prefix")
