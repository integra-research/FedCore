"""Reconcile local receipts, copy only portable evidence and check both HV areas independently."""
import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fedcore.experiments.heterogeneous_package_b import (  # noqa: E402
    decision, profile, read, schedule, seal_panel, sha, validate_proposals,
)
from fedcore.algorithm.heterogeneous.contracts import fingerprint  # noqa: E402
from fedcore.experiments.heterogeneous_local import MODEL_SHA  # noqa: E402


def check(ok, subject):
    if not ok:
        raise ValueError(f"Unverified evidence: {subject}")


def events(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def package(item):
    path = Path(item["manifest"])
    model = path.with_name("model.onnx")
    check(sha(path) == item["manifest_sha"] and sha(model) == item["model_sha"], "deployment hashes")
    check(model.stat().st_size == item["onnx_bytes"]
          and model.stat().st_size + path.stat().st_size == item["bytes"], "deployment size")
    return {k: v for k, v in item.items() if k != "manifest"}


def assessment(folder, item, dense):
    receipt = folder / "receipt.json"
    rec = read(receipt)
    trace = events(folder / "progress.jsonl")
    check(sha(receipt) == item["receipt_sha256"] and fingerprint(item["genotype"]) == item["canonical_attempt_key"],
          "genotype or receipt")
    check(rec["sgd_attempted"] == sum(t["event"] == "sgd_attempted" for t in trace)
          and rec["sgd_completed"] == sum(t["event"] == "sgd_completed" for t in trace), "SGD accounting")
    cost = dict(attempted=rec["sgd_attempted"], completed=rec["sgd_completed"],
                exports=sum(t["event"] == "export_charged" for t in trace),
                search_rows=sum(t["rows"] for t in trace if t["event"] == "quality_charged" and t["role"] == "Vsearch"),
                progress_sha=sha(folder / "progress.jsonl"), phases=rec.get("phase_seconds", {}))
    if item.get("failure"):
        return dict(item, cost=cost)
    q = item["quality"]
    check(q == rec["quality"] and q["rows"] == 4000 and item["bytes"] == rec["bytes"]
          and item["manifest_sha"] == rec["manifest_sha"] and item["workflow"] == rec["workflow_fingerprint"],
          "validation result")
    eligible = q["cross_entropy"] <= dense["cross_entropy"] + .05 and q["accuracy"] >= dense["accuracy"] - .02
    check(eligible == item["quality_accepted"], "quality threshold")
    return dict(package(item), cost=cost)


def verify_snapshots(rows, progress, s0, dense):
    scale = max(dense["cross_entropy"], .05)
    xmax = (dense["cross_entropy"] + .05) / scale + .1
    for snap in progress:
        good = [item for item in rows[:snap["attempts"]] if item["quality_accepted"]]
        for j, cap in enumerate((16, 20, 25)):
            candidates = [r for r in good if r["bytes"] * 100 <= cap * s0]
            best = min(candidates, key=lambda a: (a["quality"]["cross_entropy"], a["bytes"],
                                                   a["canonical_attempt_key"]), default=None)
            check(snap["best_attempt"][j] == (best and best["attempt"]), "threshold winner")
        for field, height in (("hypervolume", 1.1), ("hypervolume_25", .25)):
            area, last_x = 0., xmax
            for y, x in sorted((r["bytes"] / s0, r["quality"]["cross_entropy"] / scale) for r in good):
                if x < last_x and y < height:
                    area += (last_x - x) * (height - y)
                    last_x = x
            check(isclose(area, snap[field], abs_tol=1e-12), field)


def observer(folder, expected):
    work = folder / "work"
    for name in ("plan.json", "supervisor.json", "result.json"):
        check(sha((folder if name == "plan.json" else work) / name) == expected[name], name)
    sup = read(work / "supervisor.json")
    check(sup["status"] == "completed" and sup["owned_gone"] and sup["returncode"] == 0, "supervisor")
    resources = events(work / "resources.jsonl")
    gaps = [b["at"] - a["at"] for a, b in zip(resources, resources[1:])]
    return dict(seconds=sup["elapsed"], peak_rss=sup["peak_sampled_rss"], resource_intervals=len(gaps),
                max_resource_spacing=max(gaps, default=None),
                hashes={name: sha(work / name) for name in ("runtime.json", "resources.jsonl", "preflight.json",
                                                            "data.json", "supervisor.json", "result.json")})


def inspect_log(work, study, result):
    label = result["label"]
    seed, mode = label.split("-")
    log = events(work / "search.jsonl")
    check(sha(work / "search.jsonl") == result["journal"], "search journal")
    proposals = [r for r in log if r["event"] == "proposal"]
    stats = result["search"]
    validate_proposals(mode, result["attempts"], proposals, study["orders"][seed])
    check([r["measurement"] for r in log if r["event"] == "measured_b"] == result["attempts"], "measurement order")
    check(stats["proposals"] == len(proposals)
          and stats["cache_hits"] == sum(r["status"] == "cache_hit" for r in proposals), "proposal totals")
    if mode != "D":
        check([r for r in log if r["event"] == "stopped" and all(r[k] == v for k, v in stats.items())],
              "optimizer termination")
    crossed, direct, pending = set(), [], []
    for row in log:
        if row["event"] == "population":
            crossed.clear()
        if row["event"] != "proposal":
            continue
        if row.get("operator") == "grammar_crossover":
            crossed.add(row["canonical_attempt_key"])
        if mode.startswith("E") and row["status"] == "charged" and row["attempt_id"] > 8:
            if row["parents"][0] not in crossed:
                direct.append(row["attempt_id"])
        pending.append({k: v for k, v in row.items() if k not in ("event", "genotype", "created_at", "recorded_at")})
    return dict(status_counts=dict(Counter(r["status"] for r in proposals)), no_matching_crossover=direct,
                proposals=pending, generations=[dict(generation=r["generation"], charged=r["charged"], keys=r["keys"])
                                                for r in log if r["event"] == "population"])

def collect(root):
    study = read(root / "study.json")
    spec = profile()
    summary = read(root / "search-summary.json")
    panel = read(root / "selection.json")
    archive = Path(study["archive"])
    cpu = root / "report"
    reported = read(cpu / "result.json")
    check(sha(archive) == spec["selection"] and study["profile"] == spec and
          sha(root / "study.json") == summary["study"] == panel["study_sha"] and
          sha(root / "selection.json") == summary["seal"] == reported["selection"] and
          sha(root / "clock.jsonl") == summary["clock"], "input hashes")
    s0 = study["pilot"]["S0"]["bytes"]
    dense = study["pilot"]["dense_recovery"]["quality"]
    pilot = {k: package(v) for k, v in study["pilot"].items()}
    d = read(archive)
    results = {spec["archived"]: dict(attempts=d["attempts"], search=dict(
        status="succeeded", charged_evaluations=24, proposals=24, cache_hits=0))}
    arms, cost, controls = {}, Counter(), {}
    jobs = schedule(spec)
    clock = events(root / "clock.jsonl")
    check([(e["label"], e["group"]) for e in clock if "started" in e] == jobs and len(clock) == 2*len(jobs),
          "order")
    for label, group in [(spec["archived"], "A")] + jobs:
        work = archive.parent if group == "A" else root / label / "work"
        if group == "A":
            extra = dict(journal=d["journal_sha256"], provenance=spec["selection"])
        else:
            result = results[label] = read(work / "result.json")
            check(result["label"] == label and result["journal"] == summary["receipts"][label]["journal"], "arm")
            extra = dict(journal=result["journal"], observer=observer(work.parent, summary["receipts"][label]),
                         **inspect_log(work, study, result))
        raw = results[label]
        arm = panel["arms"][label]
        rows = []
        for item in raw["attempts"]:
            i = item["attempt"]
            folder = work / (f"D{i:02d}" if group == "A" else f"attempt-{i:02d}")
            a = assessment(folder, item, dense)
            rows.append(a)
            if group != "A":
                cost.update({k: a["cost"][k] for k in ("attempted", "completed", "exports", "search_rows")})
                cost["evaluations"] += 1
            if i <= 8:
                controls.setdefault(f"{label[:3]}-{i}", []).append(a.get("manifest_sha"))
        verify_snapshots(rows, arm["progress"], s0, dense)
        arms[label] = dict(group=group, attempts=rows, search=raw["search"], **arm, **extra)
    replayed = seal_panel(study, summary["study"], results)
    check(panel == replayed, "sealed selection")
    scores = reported["scores"]
    check(panel["packages"].keys() == scores.keys() and len(scores) <= 39, "unique Vreport identities")
    for i, key in enumerate(panel["packages"], 1):
        folder = cpu / str(i)
        receipt = reported["receipts"][key]
        observer(folder, receipt)
        recorded = read(folder / "work/result.json")
        charge = folder / "work/report-charges.jsonl"
        check(sha(charge) == receipt["charge"] and read(charge) == dict(name=key, manifest_sha=key,
              role="Vreport", rows=4000) and recorded["manifest_sha"] == key and recorded["seal"] == summary["seal"]
              and scores[key] == dict(recorded["quality"], bytes=panel["packages"][key]["bytes"]), "Vreport")
        cost["report_rows"] += 4000
    check(reported["decision"] == decision(panel, scores, s0), "decision")
    elapsed = dict(summary["spent"], report=reported["seconds"])
    check(all(elapsed[k] <= v for k, v in spec["seconds"].items()), "clocks")
    check(cost["evaluations"] <= 264 and cost["attempted"] <= 52800 and cost["exports"] <= 264
          and cost["search_rows"] <= 1056000 and cost["report_rows"] <= 156000, "debits")
    times = {b["label"]: b["done"] - a["started"] for a, b in zip(clock[::2], clock[1::2])}
    check(all(0 < x <= spec["per_arm"] for x in times.values()), "arm time")
    return dict(schema="fedcore-heterogeneous-b-evidence-v1", protocol=spec, model_sha=MODEL_SHA,
                study={k: study[k] for k in ("source_revision", "source_files", "versions", "data", "roles",
                                              "tape", "orders")}, search_sha=sha(root / "search-summary.json"),
                report_sha=sha(cpu / "result.json"), archive_sha=sha(archive), receipts=summary, seconds=elapsed,
                arm_seconds=times, budget=dict(cost), pilot=pilot, caps=panel["caps"], arms=arms,
                unique_start_files={k: len(set(v)) for k, v in controls.items()}, choice=panel["choice"],
                slots=panel["slots"], report=reported)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evidence = collect(args.root)
    # One physical line per assessment, grouping the smaller provenance tables.
    packed = json.dumps(evidence, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    packed = packed.replace('{"attempt":', '\n{"attempt":').replace('{"group":', '\n{"group":')
    check(json.loads(packed) == evidence, "portable JSON")
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        out.write(packed + "\n")
    print(sha(args.output), evidence["budget"])


if __name__ == "__main__":
    main()
