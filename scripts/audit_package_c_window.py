"""Audit the interrupted package C trajectory. Does not launch a worker."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def verify_prefix(path):
    """Count only mutually paired events. This interruption occurred between two updates."""
    step = epochs = 0
    pending = False
    last = -1
    with path.open(encoding="utf-8") as log:
        for line in log:
            event, number, t = json.loads(line)
            if t < last:
                raise ValueError("Nonmonotonic SGD journal")
            last = t
            if (not pending and step == (epochs + 1) * 313
                    and event == "epoch_completed" and number == epochs + 1):
                epochs += 1
            elif (not pending and step < (epochs + 1) * 313
                  and event == "sgd_attempted" and number == step + 1):
                pending = True
            elif pending and event == "sgd_completed" and number == step + 1:
                pending = False
                step += 1
            else:
                raise ValueError("Missing or repeated SGD event")
    if pending:
        raise ValueError("No matching completion record")
    return step, epochs, last


def incident(root: Path):
    root = root.resolve(strict=True)
    job = root / "31002/train"
    work = job / "work"
    study = read(root / "study.json")
    clock = root / "clock.jsonl"
    log = [json.loads(v) for v in clock.read_text(encoding="utf-8").splitlines()]
    receipt = read(work / "supervisor.json")
    steps, epochs, last_update = verify_prefix(work / "sgd.jsonl")
    with (work / "resources.jsonl").open(encoding="utf-8") as resources:
        last = json.loads(list(resources)[-1])
    if (digest(clock) != "7d7b2e028e06514c3eaf2f3719b70e2e1f9fa5ac4113cdb41f4c87e3fa1e085f"
            or digest(root / "study.json") != "a0adf2c00e5c04e680c0a3e4f6d1c268710c4314702ef4b203a1ed936b51a2ea"
            or digest(work / "sgd.jsonl") != "cd475214b5ec53d72f66a05de13a2c022d3ae44763d48aabd7bbb6b0ec46f6ff"
            or digest(work / "supervisor.json") != "1c660202198c66c38d303fe0e14ad73ff23a1894d4a96b944d416eee050f23d3"
            or digest(work / "resources.jsonl") != "306438ebcdb73c103933562bb67aa5ac997e98e2bed4b9e443b2beb0f6f744a9"
            or digest(job / "plan.json") != log[-1]["plan"] or (steps, epochs) != (20421, 65)
            or receipt["status"] != "failed" or not receipt["owned_gone"] or not receipt["terminated"]
            or last["ram_free"] >= 6 * 2**30 or last["at"] < last_update
            or (work / "result.json").exists() or (work / "M0/baseline.pt").exists()):
        raise ValueError("Not the recorded interruption")
    return dict(job=log[-1]["job"], study_sha=digest(root / "study.json"), clock_sha=digest(clock),
                steps=steps, epochs=epochs, vram_free=last["gpu"]["free_bytes"], ram_free=last["ram_free"],
                limit=6*2**30, start=log[-1]["start"], deadline=log[-1]["deadline"], observed_at=last["at"],
                since_start=last["at"]-study["started_at"], exitcode=receipt["returncode"],
                receipts={str(p.relative_to(job).as_posix()): digest(p)
                          for p in (job / "plan.json", work / "resources.jsonl", work / "sgd.jsonl",
                                    work / "supervisor.json", work / "epochs.jsonl")})


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(root):
    root = root.resolve(strict=True)
    stop = incident(root)
    study = read(root / "study.json")
    log = [json.loads(v) for v in (root / "clock.jsonl").read_text(encoding="utf-8").splitlines()]
    receipt = read(root / "31001/train/work/result.json")
    training = read(root / "31001/train/work/M0/training.json")
    first = root / "31001/train/work"
    if (digest(first / "M0/baseline.pt") != receipt["checkpoint_sha"]
            or digest(first / "M0/training.json") != receipt["training_sha"]
            or digest(first / "sgd.jsonl") != receipt["sgd_sha"]
            or receipt["study_sha"] != stop["study_sha"] or read(root / "admission.json")["study_sha"] != stop["study_sha"]
            or receipt["seed"] != training["seed"] or receipt["seed"] != 31001
            or receipt["tape"] != study["tapes"]["31001"] or receipt["status"] != "completed"
            or verify_prefix(first / "sgd.jsonl")[:2] != (25040, 80)):
        raise ValueError("Completed baseline lost its binding")
    for name, value in log[1]["hashes"].items():
        if digest((first.parent if name == "plan.json" else first) / name) != value:
            raise ValueError("Completed worker file changed")
    trajectories = {}
    for entry in [log[0], log[2]]:
        job = root / entry["job"]
        plan = read(job / "plan.json")
        work = job / "work"
        if (plan["source_revision"] != study["source_revision"] or digest(job / "plan.json") != entry["plan"]
                or plan["inputs"]["study"] != stop["study_sha"] or plan["uuid"] != study["uuid"]
                or plan["seed"] != int(job.parent.name) or read(work / "runtime.json")["gpu"]["actual_uuid"] != study["uuid"]):
            raise ValueError("Worker source mismatch")
        with (work / "resources.jsonl").open(encoding="utf-8") as f:
            obs = [json.loads(line) for line in f]
        if (any(r["gpu"]["uuid"] != study["uuid"] for r in obs) or
                any(r["ram_free"] < 6*2**30 for r in obs[:-1])):
            raise ValueError("Unexpected device, or earlier RAM violation")
        timeline = []
        for i in range(0, len(obs), 10):
            # Report minima in each successive group of ten samples, retaining the actual timestamps.
            low = min(obs[i:i+10], key=lambda v: v["ram_free"])
            timeline.append([round(low["at"]-study["started_at"], 3), low["ram_free"]])
        steps, epochs, _ = verify_prefix(work / "sgd.jsonl")
        trajectories[job.parent.name] = dict(
            steps=steps, epochs=epochs,
            state=read(work / "supervisor.json")["status"], samples=len(obs), timeline=timeline,
            peak_rss=max(r["rss"] for r in obs), min_free_vram=min(r["gpu"]["free_bytes"] for r in obs),
            max_gap=max(r["at"]-prev["at"] for prev, r in zip(obs, obs[1:])),
            seconds=(log[1]["end"] if entry == log[0] else stop["observed_at"]) - entry["start"])
    return dict(schema="fedcore-c-first-window-v1", source=study["source_revision"], started_utc=study["started_utc"],
                versions=study["versions"], roles=study["roles"], calibration=study["calibration"], data=study["data"],
                tapes=study["tapes"], admission_seconds=read(root / "admission.json")["seconds"], training=training,
                baseline=receipt, baseline_hashes=log[1]["hashes"], interrupted=stop, trajectories=trajectories,
                spent=dict(training_sgd=stop["steps"]+receipt["updates"], recovery_sgd=0, exports=0,
                           paid_in_D_and_E0=0, Vsearch=0, Vreport=0))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evidence = audit(args.root)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(evidence, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
