"""Package B. Shared M0 and paid starts, separate search histories, sealed CPU panel."""
import json
from pathlib import Path
import time

from fedcore.algorithm.heterogeneous.contracts import fingerprint
from fedcore.algorithm.heterogeneous.cv import genotype_payload
from fedcore.algorithm.heterogeneous.policy import SearchArm, policy_for
from fedcore.algorithm.low_rank.grammar_execution import NumericalFailure
from fedcore.algorithm.low_rank.grammar_search import GrammarFitness
from .heterogeneous_local import append, bounded_request, report_deployments, require_time, sha
from .heterogeneous_package_a import _evaluate, _snapshot, _winner, package_a_genotypes
from .heterogeneous_package_a_checks import TAPE_SHA
from .heterogeneous_search_comparison import storage_caps

PROFILE = Path(__file__).resolve().parents[2] / "docs/heterogeneous_compression/package_b/protocol.json"
SEEDS = (307, 401)
LIMITS = (16, 20, 25)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def profile():
    raw = PROFILE.read_bytes().replace(b"\r\n", b"\n")
    import hashlib
    if hashlib.sha256(raw).hexdigest() != "2a3a6cdc005470edcd13fa7070a935e0f90c58b1f2eb12fbc0c7a2d02836bf2f":
        raise ValueError("Unrecognized package B profile")
    return json.loads(raw)


def schedule(spec):
    return [(f"{seed}-{arm}", "B2" if arm.startswith("E") else "B1")
            for seed in SEEDS for arm in spec["order"][str(seed)] if f"{seed}-{arm}" != spec["archived"]]


def named_order(space, seed):
    return [fingerprint(genotype_payload(g)) for g in package_a_genotypes(space, seed)]


def validate_proposals(mode, rows, proposals, order):
    """Match actual payments to the proposal stream, including cached moves and intermediates."""
    if len(proposals) > 240 or len(rows) > 24 or len({r["canonical_attempt_key"] for r in rows}) != len(rows):
        raise ValueError("Duplicate or excess payments")
    if sorted(p["proposal_id"] for p in proposals) != list(range(1, len(proposals)+1)):
        raise ValueError("Missing or repeated proposal")
    paid = [p for p in proposals if p["status"] == "charged"]
    if len(paid) != len(rows):
        raise ValueError("Proposal and payment counts differ")
    for pos, (row, event) in enumerate(zip(rows, paid), 1):
        key = row["canonical_attempt_key"]
        if (row["attempt"] != pos or event["attempt_id"] != pos or event["canonical_attempt_key"] != key
                or key != fingerprint(row["genotype"]) or key != fingerprint(event["genotype"])
                or ((pos <= 8 or mode == "D") and order[pos-1] != key)):
            raise ValueError("Recipe or shared prefix differs from paid order")
        if mode == "U":
            genes = [g["recipe"] for g in row["genotype"]["genes"]]
            if len({(g["keep_channels"] is not None, g["rank"] is not None, g["ptq"]) for g in genes}) != 1:
                raise ValueError("U crossed a family boundary inside a solution")
        if pos > 8 and mode in ("U", "G") and (event["kind"] == "global") != (pos in (9, 13, 17, 21)):
            raise ValueError("Global move outside its paid position")
        if pos > 8 and mode.startswith("E"):
            expected = policy_for(SearchArm(mode), charged=pos-1, maximum=24, initial=8)
            if event["mutation_details"]["stage"] != expected.stage:
                raise ValueError("Mutation belongs to another paid stage")


def run_arm(cv, study, label, work, deadline):
    from .heterogeneous_package_b_search import run_search
    if label not in dict(schedule(profile())):
        raise ValueError("Unplanned arm or start")
    return evaluate_arm(cv, study, label, work, deadline, run_search)


def evaluate_arm(cv, study, label, work, deadline, run_search):
    """Replay the paid common prefix and verify every proposal against its recorded payment."""
    raw_seed, mode = label.split("-")
    seed = int(raw_seed)
    variants = package_a_genotypes(cv.space, seed)
    order = study["orders"][raw_seed]
    if named_order(cv.space, seed) != order:
        raise ValueError("Unplanned arm or start")
    pilot = study["pilot"]
    rows, proposals = [], []
    journal = work / "search.jsonl"

    def emit(event):
        if event["event"] == "proposal":
            proposals.append(event)
            if len(proposals) > 240:
                raise ValueError("Exceeded the proposal budget")
        append(journal, recorded_at=time.perf_counter(), **event)

    def evaluate(genotype):
        pos = len(rows) + 1
        data = genotype_payload(genotype)
        key = fingerprint(data)
        if (pos > 24 or any(r["canonical_attempt_key"] == key for r in rows)
                or ((pos <= 8 or mode == "D") and order[pos-1] != key)):
            raise ValueError("Illegal payment or changed common start")
        entry = dict(attempt=pos, genotype=data, canonical_attempt_key=key)
        name = f"attempt-{pos:02d}"
        until = min(deadline, time.perf_counter() + 360.)
        with bounded_request(work, name, until):
            emit(dict(event="charged_b", position=pos, key=key))
            try:
                row = _evaluate(cv, work / name, genotype, entry, pilot, until)
                require_time(until)
            except Exception as exc:
                emit(dict(event="stopped_b", position=pos, error=repr(exc)))
                raise
            rows.append(row)
            emit(dict(event="measured_b", position=pos, key=key, measurement=row, digest=fingerprint(row)))
            print(label, pos, row["bytes"], row["quality"], flush=True)
        if row.get("failure"):
            return NumericalFailure("RejectedWorkflow", row["failure"])
        return GrammarFitness(row["quality"]["cross_entropy"], row["bytes"], row["quality_accepted"])

    if mode == "D":
        for pos, genotype in enumerate(variants, 1):
            emit(dict(event="proposal", proposal_id=pos, status="charged", attempt_id=pos, genotype=genotype_payload(genotype),
                      canonical_attempt_key=order[pos-1], kind="initial" if pos <= 8 else "fixed"))
            evaluate(genotype)
        stats = dict(status="succeeded", charged_evaluations=24, proposals=24, cache_hits=0)
    else:
        stats = run_search(cv.space, mode, seed, variants[:8], evaluate, deadline, emit)
    validate_proposals(mode, rows, proposals, order)
    if stats["charged_evaluations"] != len(rows) or stats["proposals"] != len(proposals):
        raise ValueError("Search and external ledger disagree")
    return dict(status="completed", label=label, search=stats, attempts=rows, journal=sha(journal))


def execute(cv, plan, work, deadline):
    study = read(plan["study"])
    if (study["profile"] != profile() or sha(plan["study"]) != plan["inputs"]["study"]
            or plan["source_files"] != study["source_files"] or plan["checkpoint"] != study["checkpoint"]
            or plan["data_root"] != study["data_root"] or plan["source_revision"] != study["source_revision"]
            or fingerprint(cv.tape) != TAPE_SHA or study["tape"] != TAPE_SHA
            or study["roles"] != cv.data.roles.sha256 or study["data"] != cv.data.fingerprint
            or deadline != plan["hard_deadline"] - 30):
        raise ValueError("Local inputs differ from the sealed experiment")
    if plan["stage"] == "b_search" and plan["uuid"] == study["uuid"] and not plan["cpu311"]:
        return run_arm(cv, study, plan["label"], work, deadline)
    if plan["stage"] != "b_report" or plan["uuid"] is not None or not plan["cpu311"]:
        raise ValueError("Invalid execution device")
    seal = read(plan["seal"])
    key = plan["single_report"]
    if (seal["study_sha"] != plan["inputs"]["study"] or not 1 <= plan["position"] <= len(seal["packages"]) <= 39
            or list(seal["packages"])[plan["position"]-1] != key or len(cv.data.roles.report) != 4000):
        raise ValueError("Not a sealed finalist")
    package = seal["packages"][key]
    if key != package["manifest_sha"]:
        raise ValueError("Finalist identity changed")
    scores = report_deployments(cv.data, {key: package}, work, deadline, max_finalists=1)
    return dict(status="completed", manifest_sha=key, quality=scores[key], seal=sha(plan["seal"]))


def summarize(attempts, pilot):
    s0 = pilot["S0"]["bytes"]
    dense = pilot["dense_recovery"]["quality"]["cross_entropy"]
    caps = storage_caps(s0)
    return [_snapshot(attempts[:n], dense, s0, caps) for n in (8, 12, 16, 20, 24) if n <= len(attempts)]


def select_w(arms, ranking):
    """Minimax over two paired *search* CE differences. No Vreport input."""
    candidates = {}
    for name in ranking:
        gaps, sizes = [], []
        for seed in SEEDS:
            d, candidate = [arms[f"{seed}-{arm}"] for arm in ("D", name)]
            if not d["complete"] or not candidate["complete"]:
                break
            control, choice = (a["progress"][-1] for a in (d, candidate))
            if choice["best_ce"][1] is None or control["best_ce"][1] is None:
                break
            gaps.append(choice["best_ce"][1] - control["best_ce"][1])
            sizes.append(choice["best_bytes"][1])
        if len(gaps) == len(SEEDS):
            candidates[name] = dict(deltas=gaps, worst=max(gaps), mean_bytes=sum(sizes) / len(sizes))
    winner = min(candidates, key=lambda a: (candidates[a]["worst"], candidates[a]["mean_bytes"],
                                           ranking.index(a)), default=None)
    return dict(winner=winner, candidates=candidates)


def seal_panel(study, study_sha, results):
    """Keep control and empty cells. Identical artifacts have one Vreport charge."""
    s0 = study["pilot"]["S0"]["bytes"]
    caps = storage_caps(s0)
    arms, slots, packages = {}, {}, {}

    def pin(slot, row):
        if row is None:
            slots[slot] = None
            return
        key = row["manifest_sha"]
        previous = packages.setdefault(key, row)
        if any(previous[k] != row[k] for k in ("bytes", "workflow", "model_sha", "quality")):
            raise ValueError("An identical package has inconsistent metrics")
        slots[slot] = key

    for name in ("dense_recovery", "uniform_SVD_Q", "uniform_P_SVD_Q"):
        pin(name, study["pilot"][name])
    for seed in SEEDS:
        for mode in study["profile"]["order"][str(seed)]:
            label = f"{seed}-{mode}"
            result = results[label]
            rows = result["attempts"]
            count = len(rows)
            complete = count == 24 and result["search"]["status"] == "succeeded"
            if (result["search"]["charged_evaluations"] != count or len({r["canonical_attempt_key"] for r in rows}) != count
                    or [r["attempt"] for r in rows] != list(range(1, count+1)) or count > 24 or
                    [r["canonical_attempt_key"] for r in rows[:8]] != study["orders"][str(seed)][:min(8, count)]):
                raise ValueError("Unpaired starting genotypes")
            arms[label] = dict(complete=complete, progress=summarize(rows, study["pilot"]))
            for percent, cap in zip(LIMITS, caps):
                pin(f"{label}-{percent}", _winner(rows, cap) if complete else None)
    if len(slots) != 39 or not 1 <= len(packages) <= 39:
        raise ValueError("Invalid finalist count")
    return dict(study_sha=study_sha, caps=list(caps), arms=arms, choice=select_w(arms, study["profile"]["rank"]),
                slots=slots, packages=packages)


def comparison(candidate, control, scores, s0):
    if candidate not in scores or control not in scores:
        return None
    a, b = scores[candidate], scores[control]
    ce = a["cross_entropy"] - b["cross_entropy"]
    top = 100 * (a["accuracy"] - b["accuracy"])
    delta = a["bytes"] - b["bytes"]
    return dict(delta_ce=ce, delta_top1_pp=top, delta_bytes=delta, delta_size_pp=100 * delta / s0,
                tied=candidate == control, passes_limits=delta * 1000 <= s0 and top >= -.2 - 1e-12,
                compact=100 * a["bytes"] <= 95 * b["bytes"] and ce <= .002 and top >= -.2 - 1e-12)


def decision(panel, scores, s0):
    winner = panel["choice"]["winner"]
    pairs = {}
    for seed in SEEDS:
        for left, right in (("G", "U"), ("E1", "E0"), ("E2", "E1"), (winner, "D")):
            if not left:
                continue
            keys = panel["slots"]
            pairs[f"{seed}-{left}-{right}"] = [
                comparison(keys[f"{seed}-{left}-{limit}"], keys[f"{seed}-{right}-{limit}"], scores, s0)
                for limit in LIMITS]
    primary = [pairs[f"{seed}-{winner}-D"][1] for seed in SEEDS] if winner else []
    if len(primary) < 2 or not all(primary):
        return dict(pairs=pairs, mean=None, proceed=None)
    mean = sum(p["delta_ce"] for p in primary) / 2
    return dict(pairs=pairs, mean=mean,
                proceed=mean <= -.003 and all(p["delta_ce"] < 0 and p["passes_limits"] for p in primary))
