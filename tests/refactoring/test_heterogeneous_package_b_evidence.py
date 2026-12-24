"""Audit the fixed B release without tensors, the local archive or any GPU."""
import hashlib
import json
from math import isclose
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[2] / "docs" / "heterogeneous_compression" / "package_b"
CAPS = (16, 20, 25)


@pytest.fixture(scope="module")
def record():
    raw = (HERE / "results.json").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == "94683c61434a3d8c61ed7c8e1571a3b10b02e84117cccd8589585610faf1f753"
    return json.loads(raw)


def test_paired_payments_and_stages(record):
    spec = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    assert record["protocol"] == spec
    assert {group: len([a for a in record["arms"].values() if a["group"] == group])
            for group in ("A", "B1", "B2")} == {"A": 1, "B1": 5, "B2": 6}
    assert set(record["arms"]) == {f"{s}-{a}" for s in ("307", "401") for a in spec["order"][s]}
    assert all(0 < record["seconds"][k] < v for k, v in spec["seconds"].items())
    assert len(record["arm_seconds"]) == 11 and max(record["arm_seconds"].values()) < 3000
    assert record["budget"] == dict(evaluations=264, attempted=52800, completed=52800, exports=264,
                                    search_rows=1056000, report_rows=36000)
    for name, arm in record["arms"].items():
        seed, mode = name.split("-")
        rows = arm["attempts"]
        assert arm["complete"] and arm["search"]["status"] == "succeeded"
        assert len(rows) == len({r["canonical_attempt_key"] for r in rows}) == 24
        control = record["arms"][seed + "-D"]["attempts"]
        assert [x["canonical_attempt_key"] for x in control] == record["study"]["orders"][seed]
        for x, y in zip(rows[:8], control):
            assert all(x[k] == y[k] for k in ("canonical_attempt_key", "quality", "model_sha", "manifest_sha"))
        if name == "307-D":
            assert record["archive_sha"] == spec["selection"]
            continue
        for row in rows:
            cost = row["cost"]
            assert cost["attempted"] == cost["completed"] == 200 and cost["exports"] == 1
            assert cost["search_rows"] == row["quality"]["rows"] == 4000
        assert len(arm["proposals"]) == arm["search"]["proposals"] <= 240
        paid = [p for p in arm["proposals"] if p["status"] == "charged"]
        assert [(p["attempt_id"], p["canonical_attempt_key"]) for p in paid] == [
            (i, row["canonical_attempt_key"]) for i, row in enumerate(rows, 1)]
        if mode in ("U", "G"):
            assert [p["attempt_id"] for p in paid if p["kind"] == "global"] == [9, 13, 17, 21]
            assert all(p["mutation_details"]["changed_families"] == 8 for p in paid if p["kind"] == "global")
        if mode.startswith("E"):
            assert arm["status_counts"] == {"charged": 24, "intermediate": 16}
            assert not arm["no_matching_crossover"]
        if mode == "E2":
            assert [p["mutation_details"]["stage"] for p in paid[8:]] == (
                ["explore"] * 5 + ["joint"] * 7 + ["refine"] * 4)


def test_each_winner_and_all_hypervolumes(record):
    s0 = record["pilot"]["S0"]["bytes"]
    dense = record["pilot"]["dense_recovery"]["quality"]
    scale = max(.05, dense["cross_entropy"])
    ref = (dense["cross_entropy"] + .05) / scale + .1
    assert record["caps"] == [s0 * k // 100 for k in CAPS]
    for name, arm in record["arms"].items():
        assert [x["attempts"] for x in arm["progress"]] == [8, 12, 16, 20, 24]
        for step in arm["progress"]:
            rows = arm["attempts"][:step["attempts"]]
            allowed = [r for r in rows if r["quality"]["cross_entropy"] <= dense["cross_entropy"] + .05
                       and r["quality"]["accuracy"] >= dense["accuracy"] - .02]
            assert [r for r in rows if r["quality_accepted"]] == allowed
            for j, k in enumerate(CAPS):
                best = min((r for r in allowed if r["bytes"] * 100 <= k * s0),
                           key=lambda r: (r["quality"]["cross_entropy"], r["bytes"], r["canonical_attempt_key"]))
                assert best["attempt"] == step["best_attempt"][j]
                if len(rows) == 24:
                    assert best["manifest_sha"] == record["slots"][f"{name}-{k}"]
            pts = [(r["quality"]["cross_entropy"] / scale, r["bytes"] / s0) for r in allowed]
            edges = sorted({x for x, _ in pts if x < ref} | {ref})
            for key, upper in (("hypervolume", 1.10), ("hypervolume_25", .25)):
                area = sum((b - a) * max(0, upper - min(y for x, y in pts if x <= a))
                           for a, b in zip(edges, edges[1:]))
                assert isclose(step[key], area, abs_tol=1e-12, rel_tol=0.)


def test_search_tiebreak_and_report_without_reselection(record):
    slots, report = record["slots"], record["report"]
    assert report["selection"] == record["receipts"]["seal"]
    assert len(slots) == 39 and len(set(slots.values())) == 9
    assert report["scores"].keys() == report["receipts"].keys() == set(slots.values())
    assert sum(r["rows"] for r in report["scores"].values()) == 36000
    picks = {name: a["progress"][-1] for name, a in record["arms"].items()}
    ranks = []
    for order, candidate in enumerate(("G", "E0", "E1", "E2")):
        worst = max(picks[s + candidate]["best_ce"][1] - picks[s + "D"]["best_ce"][1] for s in ("307-", "401-"))
        size = sum(picks[s + candidate]["best_bytes"][1] for s in ("307-", "401-")) / 2
        ranks.append((worst, size, order, candidate))
    assert len({r[0] for r in ranks}) == 1 and min(ranks)[3] == record["choice"]["winner"] == "E0"
    gaps = []
    for seed in (307, 401):
        left, right = (report["scores"][slots[f"{seed}-{arm}-20"]] for arm in ("E0", "D"))
        gaps.append(left["cross_entropy"] - right["cross_entropy"])
        pair = report["decision"]["pairs"][f"{seed}-E0-D"][1]
        assert pair["compact"] == (seed == 401)
        assert pair["delta_bytes"] == left["bytes"] - right["bytes"]
        assert isclose(pair["delta_top1_pp"], 100 * (left["accuracy"] - right["accuracy"]))
        for cap in CAPS:
            for a, b in (("U", "G"), ("E1", "E2")):
                assert slots[f"{seed}-{a}-{cap}"] == slots[f"{seed}-{b}-{cap}"]
    assert gaps[0] > 0 > gaps[1]
    assert -0.003 < sum(gaps) / 2 == report["decision"]["mean"] < 0
    assert report["decision"]["proceed"] is False


def test_offline_snapshot_matches_all_search_rows_and_held_out_scores(record):
    raw = (HERE / "index.html").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "26ff7e6354a00d7928e8fba1e869130e8be9a87ee7c4885f78d8250dd520e240"
    marker = '<script type="application/json" id="data-app-reviewed-snapshot">'
    continuation = '<script type="application/json" data-app-snapshot-chunk>'
    parts = raw.decode("utf-8").split(marker, 1)[1].split(continuation)
    data = json.loads("".join(part.split("</script>", 1)[0] for part in parts))
    assert data["buildStatus"] == "complete"
    queries = data["queries"]
    attempts = queries["trial"]["rows"]
    winners = queries["winner"]["rows"]
    assert len({(t["seed"], t["mode"], t["n"]) for t in attempts}) == len(attempts) == 288
    assert len({(t["seed"], t["mode"], t["cap"]) for t in winners}) == len(winners) == 36
    for row in attempts + winners:
        arm = record["arms"][f"{row['seed']}-{row['mode']}"]
        attempt = arm["attempts"][row["n"] - 1]
        assert row["pkg"] == attempt["manifest_sha"] and row["size"] == attempt["bytes"]
        assert row["ce"] == attempt["quality"]["cross_entropy"]
        if "cap" in row:
            assert row["pkg"] == record["slots"][f"{row['seed']}-{row['mode']}-{row['cap']}"]
            score = record["report"]["scores"][row["pkg"]]
            assert row["report"] == score["cross_entropy"] and row["accuracy"] == score["accuracy"] * 100
    account, = queries["account"]["rows"]
    assert account["sha"] == record["receipts"]["seal"]
    assert account["mean"] == record["report"]["decision"]["mean"]
