"""Bounded C workers. Each new M0 owns its weights, fit tape and calibration binding."""
from pathlib import Path
import hashlib
import json
import time

from fedcore.algorithm.heterogeneous.contracts import fingerprint
from fedcore.algorithm.heterogeneous.cv import genotype_from_payload, genotype_payload
from .heterogeneous_local import (LocalCV, TORCH_VRAM_LIMIT, _check_artifact, append,
                                  bounded_request, publish, require_time, run_pilot, sha)
from .heterogeneous_package_a import _measurement, _pilot_evidence
from .heterogeneous_package_a_checks import _check_charge, _exact, _verify_pilot
from .heterogeneous_package_b import evaluate_arm, named_order, read
from .heterogeneous_package_c_selection import LIMITS, allowed, progress
from .heterogeneous_qonly_diagnostic import DATA_SHA256, ROLES_SHA256, CALIBRATION_SHA256
from .heterogeneous_runtime import recovery_tape

DOCS = Path(__file__).resolve().parents[2] / "docs/heterogeneous_compression"
PROTOCOL_SHA = "46d3c3843875b0ecc1d168aca55f051d0c598a1441c96aa088b256c524d8bcf3"
PILOT_NAMES = {"S0": "S0", "DR": "dense_recovery", "D01": "uniform_SVD_Q", "D02": "uniform_P_SVD_Q"}
EXTRA = {"D12": ("401-D", 12), "E24": ("401-E0", 24), "E16": ("401-E0", 16)}


def _pinned(path, digest):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unrecognized protocol or archive: {path.name}")
    return json.loads(raw)


def profile():
    spec = _pinned(DOCS / "package_c/protocol.json", PROTOCOL_SHA)
    if {k: (v["delta_ce"], v["extra_errors"]) for k, v in spec["limits"].items()} != LIMITS:
        raise ValueError("Selection thresholds do not match the protocol")
    return spec


def frozen_recipes(spec):
    archive = _pinned(DOCS / "package_b/results.json", spec["B_sha256"])
    fixed = {}
    for name, (arm, pos) in {**EXTRA, "D01": ("401-D", 1), "D02": ("401-D", 2)}.items():
        row = archive["arms"][arm]["attempts"][pos-1]
        key = spec["fixed"][f"{arm}-{pos}"]
        if row["attempt"] != pos or row["canonical_attempt_key"] != key or fingerprint(row["genotype"]) != key:
            raise ValueError("Frozen genotype differs from its original B attempt")
        fixed[name] = row["genotype"]
    return fixed


def schedule(spec):
    return [(v["m0_seed"], f"{v['seed']}-{mode}") for v in spec["order"] for mode in v["order"]]


def load_inputs(root):
    from .heterogeneous_data import CifarTrainingData
    from fedcore.algorithm.low_rank.cv_execution import _calibration
    data = CifarTrainingData(root, split_seed=20261102, train_integrity_only=True)
    identity = (data.fingerprint, data.roles.sha256, _calibration(data.calibration_tensor()))
    if identity != (DATA_SHA256, ROLES_SHA256, CALIBRATION_SHA256):
        raise ValueError("CIFAR-10 training files or split changed")
    return data


def tape_digest(data, seed):
    return fingerprint(recovery_tape(data.roles.fit, model_seed=seed))


def verify_job(plan):
    spec = profile()
    study = read(plan["study"])
    seed, stage = plan["seed"], plan["stage"]
    report = stage == "c_report"
    if (study["profile"] != spec or study["source_files"] != plan["source_files"]
            or study["data"] != DATA_SHA256 or study["roles"] != ROLES_SHA256
            or study["calibration"] != CALIBRATION_SHA256
            or not study["started_at"] <= plan["started_at"] < plan["hard_deadline"]
            or not report and (not study["uuid"] or plan["gpu_observer"] != "nvml")
            or study["source_revision"] != plan["source_revision"] or seed not in spec["model_seeds"]
            or study["data_root"] != plan["data_root"] or plan["cpu311"] != report
            or plan["uuid"] != (None if report else study["uuid"])
            or plan["hard_deadline"] - plan["started_at"] > spec["seconds"].get(stage, spec["seconds"]["controls"])
            or plan["hard_deadline"] > study["deadline"]):
        raise ValueError("Unbound C worker or excessive window")
    if stage == "c_arm" and (seed, plan["label"]) not in schedule(spec):
        raise ValueError("Unplanned comparison")
    if stage == "c_train":
        return
    trained = read(plan["trained"])
    model = Path(plan["trained"]).parent / "M0"
    if (trained["seed"] != seed or trained["updates"] != 25040 or trained["epochs"] != 80
            or trained["study_sha"] != plan["inputs"]["study"] or trained["tape"] != study["tapes"][str(seed)]
            or trained["checkpoint_sha"] != sha(model / "baseline.pt")
            or trained["training_sha"] != sha(model / "training.json")
            or read(model / "training.json")["seed"] != seed):
        raise ValueError("M0, seed or recovery tape changed")
    if stage == "c_arm" and read(plan["context"])["trained_sha"] != plan["inputs"]["trained"]:
        raise ValueError("Search belongs to a different training run")


def projected_seconds(times, elapsed):
    # The first epoch includes setup. Keep the forecast rule fixed thereafter.
    if len(times) < 5 or len(times) % 5:
        return None
    return elapsed + (80 - len(times)) * (times[4] - times[0]) / 4 + 60


def train(plan, out, deadline, data):
    import torch
    from fedcore.algorithm.heterogeneous.protocol import ExperimentProtocol
    from fedcore.algorithm.low_rank.cv_execution import _source
    from .heterogeneous_series import train_baseline

    seed = plan["seed"]
    epochs = []
    ledger = out / "sgd.jsonl"
    with ledger.open("x", encoding="utf-8") as stream:
        def record(event, n):
            if event in ("sgd_completed", "epoch_completed"):
                torch.cuda.synchronize(0)
            now = time.perf_counter()
            stream.write(json.dumps([event, n, now]) + "\n")
            stream.flush()
            if torch.cuda.max_memory_reserved(0) > TORCH_VRAM_LIMIT:
                raise MemoryError("Training exceeded 10 GiB of reserved memory")
            if event == "epoch_completed":
                epochs.append(now)
                elapsed = now - plan["started_at"]
                forecast = projected_seconds(epochs, elapsed)
                append(out / "epochs.jsonl", epoch=n, elapsed=elapsed, forecast=forecast)
                if forecast is not None and forecast > 5400:
                    raise TimeoutError("M0 training forecast exceeds its 90 minute window")

        model = train_baseline(data, seed, out / "M0", protocol=ExperimentProtocol(),
                               device="cuda:0", deadline=deadline, clock=time.perf_counter, progress=record)
    if len(epochs) != 80 or model.updates != 25040:
        raise ValueError("Incomplete final epoch")
    return dict(status="completed", seed=seed, updates=model.updates, epochs=len(epochs),
                source=_source(model.model)[0], checkpoint_sha=sha(model.checkpoint_path),
                training_sha=sha(out / "M0/training.json"), tape=tape_digest(data, seed),
                sgd_sha=sha(ledger), study_sha=plan["inputs"]["study"])


def load_onnx(path):
    import onnx
    from fedcore.algorithm.heterogeneous.backend import _check_placement_graph, load_deployment
    graph = onnx.load(str(Path(path).with_name("model.onnx")), load_external_data=False)
    _check_placement_graph(graph)
    runtime = load_deployment(path, ort_threads=2)
    options = runtime.session.get_session_options()
    if (runtime.session.get_providers() != ["CPUExecutionProvider"]
            or options.intra_op_num_threads != 2 or options.inter_op_num_threads != 1):
        raise ValueError("Unexpected ONNX Runtime provider or thread count")
    return runtime


def validate_owner(row, trained):
    path = _check_artifact(row)
    manifest = read(path)
    if (manifest["source_M0"] != trained["source"] or manifest["calibration_fingerprint"] != CALIBRATION_SHA256
            or manifest["model_sha256"] != row.get("model_sha", manifest["model_sha256"])):
        raise ValueError("Deployment ancestry differs from the current M0")
    return path


def pilot(cv, out, deadline, trained):
    run_pilot(cv, out, deadline, charge_before_compile=True, cycle_seconds=100, placement_seconds=100)
    stage = _verify_pilot(out, cv.calibration_sha, cv.data.roles.sha256, model_sha=cv.model_sha)
    rows = stage["rows"]
    for row in rows.values():
        validate_owner(row, trained)
    validate_owner(rows["Q_only"]["placement"], trained)
    for first, second in (("dense_recovery", "dense_repeat"), ("uniform_P_SVD_Q", "hybrid_repeat")):
        if allowed(rows[first], rows["S0"], rows["dense_recovery"]) != allowed(
                rows[second], rows["S0"], rows["dense_recovery"]):
            raise ValueError("Unstable primary quality decision")
    evidence = _pilot_evidence(out / "pilot.json", rows, deadline)
    recipes = frozen_recipes(profile())
    for name in ("D01", "D02"):
        if evidence[PILOT_NAMES[name]]["genotype"] != recipes[name]:
            raise ValueError("Fixed control differs from the package B genotype")
    return dict(status="completed", pilot=evidence, pilot_sha=sha(out / "pilot.json"), gate=stage["gate"])


def extra_recipes(cv, out, deadline, context, trained):
    result = {}
    for name, payload in ((k, context["recipes"][k]) for k in EXTRA):
        end = min(deadline, time.perf_counter()+100)
        with bounded_request(out, name, end):
            append(out / "charges.jsonl", name=name, key=fingerprint(payload))
            genotype = genotype_from_payload(payload, cv.space)
            if genotype_payload(genotype) != payload:
                raise ValueError("The frozen recipe changed on compilation")
            workflow = cv.compile(genotype)
            failure, row = cv.evaluate(workflow, out / name, end)
            if failure is not None:
                raise RuntimeError(f"Fixed recipe failed: {failure}")
            validate_owner(row, trained)
            _check_charge(out / name, 200)
            result[name] = _measurement(out / name, row, payload, context["pilot"]["dense_recovery"]["quality"])
    return dict(status="completed", fixed=result)


def report_one(plan, out, deadline, data, trained):
    import torch
    from onnxruntime.capi.onnxruntime_pybind11_state import EPFail, Fail, NotImplemented, RuntimeException
    from .heterogeneous_runtime import evaluate_loaded
    seal = read(plan["seal"])
    key = plan["single_report"]
    if (seal["study_sha"] != plan["inputs"]["study"]
            or not 1 <= plan["position"] <= len(seal["packages"]) <= 57
            or list(seal["packages"])[plan["position"]-1] != key):
        raise ValueError("Not a sealed C finalist")
    row = seal["packages"][key]
    if row["seed"] != plan["seed"] or row["manifest_sha"] != key:
        raise ValueError("Report input or M0 changed")
    path = validate_owner(row, trained)
    append(out / "report-charges.jsonl", name=key, role="Vreport", rows=4000, manifest_sha=key)
    try:
        runtime = load_onnx(path)
    except (EPFail, Fail, NotImplemented, RuntimeException) as error:
        return dict(status="unavailable", manifest_sha=key, reason=type(error).__name__,
                    message=str(error), seal=plan["inputs"]["seal"])
    predictions = bytearray()

    def predict(x):
        logits = torch.as_tensor(runtime(x))
        predictions.extend(logits.argmax(1).tolist())
        return logits

    def batches():
        for start in range(0, 4000, 128):
            ids = list(data.roles.report[start:start+128])
            yield data._tensor(data.images[ids]), torch.from_numpy(data.labels[ids].copy())

    quality = evaluate_loaded(predict, batches(), deadline=deadline, expected_rows=4000)
    prediction_path = out / "classes.bin"
    prediction_path.write_bytes(predictions)
    return dict(status="completed", manifest_sha=key, quality=quality, prediction_sha=sha(prediction_path),
                seal=plan["inputs"]["seal"])


def execute(plan, out, deadline):
    from .heterogeneous_package_b_search import run_ordered_search
    from .heterogeneous_search_comparison import run_local_exact_table

    stage, seed = plan["stage"], plan["seed"]
    study = read(plan["study"])
    if deadline != plan["hard_deadline"] - study["profile"]["reserve"]:
        raise ValueError("Invalid process deadline")
    if stage == "c_train":
        data = load_inputs(plan["data_root"])
        if tape_digest(data, seed) != study["tapes"][str(seed)]:
            raise ValueError("Recovery tape changed before training")
        return train(plan, out, deadline, data)
    trained = read(plan["trained"])
    if stage == "c_report":
        return report_one(plan, out, deadline, load_inputs(plan["data_root"]), trained)
    cv = LocalCV(Path(plan["trained"]).parent / "M0/baseline.pt", plan["data_root"], deadline,
                 model_seed=seed, model_sha=trained["checkpoint_sha"], deployment_loader=load_onnx)
    if (fingerprint(cv.tape) != trained["tape"] or cv.space.structural_space.source.fingerprint != trained["source"]):
        raise ValueError("Model or recovery provenance mismatch")
    publish(out / "data.json", dict(seed=seed, tape=trained["tape"], source=trained["source"],
                                   checkpoint=trained["checkpoint_sha"], roles=cv.data.roles.sha256))
    if stage == "c_pilot":
        result = pilot(cv, out, deadline, trained)
        result["orders"] = {str(s): named_order(cv.space, s) for s in (503, 601)}
        return result
    if stage == "c_exact":
        path = Path(plan["pilot"])
        run_local_exact_table(cv, out, path, deadline, fail_fast=True)
        table = _exact(out / "exact-table.json", path)
        for row in table["artifacts"].values():
            validate_owner(row, trained)
        return dict(status="completed", table_sha=sha(out / "exact-table.json"), front=len(table["front"]))
    context = read(plan["context"])
    if context["trained_sha"] != plan["inputs"]["trained"] or context["recipes"] != frozen_recipes(study["profile"]):
        raise ValueError("Frozen comparison changed")
    if stage == "c_fixed":
        return extra_recipes(cv, out, deadline, context, trained)
    if stage != "c_arm":
        raise ValueError("Unknown package C phase")
    result = evaluate_arm(cv, context, plan["label"], out, deadline, run_ordered_search)
    controls = context["pilot"]
    result["progress"] = progress(result["attempts"], controls["S0"], controls["dense_recovery"])
    return result
