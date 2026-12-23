"""Recompute published package A decisions using only the portable evidence."""
import json
from math import isclose
from pathlib import Path


FOLDER = Path(__file__).resolve().parents[2] / "docs" / "heterogeneous_compression" / "package_a"


def _evidence():
    return json.loads((FOLDER / "results.json").read_text(encoding="utf-8"))


def _ce(row):
    return row["quality"]["cross_entropy"]


def _union(rows, dense_ce, baseline_bytes, upper):
    """Integrate vertical strips of the lower envelope, independent of the runtime sweep."""
    scale = max(dense_ce, .05)
    right = (dense_ce + .05) / scale + .1
    points = [(_ce(r) / scale, r["bytes"] / baseline_bytes) for r in rows]
    xs = sorted({x for x, _ in points if x < right} | {right})
    return sum((b - a) * max(0, upper - min(y for x, y in points if x <= a))
               for a, b in zip(xs, xs[1:]))


def test_portable_evidence_matches_offline_html_and_costs():
    data = _evidence()
    html = (FOLDER / "index.html").read_text(encoding="utf-8")
    embedded = html.split('<script type="application/json" id="data">', 1)[1].split("</script>", 1)[0]
    assert data == json.loads(embedded)
    assert data["elapsed"] <= 7200
    assert data["data"]["roles"] == {"fit": 40000, "calibration": 2000, "search": 4000, "report": 4000}
    assert data["cost"] == dict(cycles=45, exports=46, updates=8800, completed_steps=8800, vsearch=188000,
                                charged_vreport=56000, vreport=36000)
    assert data["report_audit"]["returncode"] == 0xC0000409
    report = data["report_audit"]
    assert report["isolated_workers"] == 8 and 0 < report["isolated_seconds"] <= 823
    clean = data["cpu311"]
    assert data["elapsed"] == report["elapsed"] + clean["elapsed"] == 2462 + report["isolated_seconds"] + 203
    assert report["stage"]["completed"] == 6 and len(data["packages"]) == 9
    assert [row["manifest"] for row in report["jobs"]] == [
        data["slots"][k] for k in ("uniform_SVD_Q", "uniform_P_SVD_Q", "D09", "D10", "D20", "D-16", "D-20", "D-25")]
    assert len({row["observer"] for row in report["jobs"]}) == 8
    missing = {data["slots"][n] for n in ("uniform_P_SVD_Q", "D09", "D-25")}
    assert {k for k, item in data["packages"].items() if item["vreport"] is None} == missing
    assert {r["manifest"] for r in report["jobs"] if r["returncode"] == 0xC0000005} == missing
    assert data["stages"]["a_report"]["elapsed"] == 769 and data["stages"]["a_report"]["completed"] == 9
    assert clean["runtime"]["torch"] == "2.2.0+cpu" and clean["runtime"]["gpu"] is None
    assert [r["manifest"] for r in clean["jobs"]] == [data["slots"][k] for k in ("uniform_SVD_Q", "uniform_P_SVD_Q", "D09", "D-25")]
    assert len({r["hashes"]["work/report-charges.jsonl"] for r in clean["jobs"]}) == 4
    assert {k for k, p in data["packages"].items() if p.get("vreport_cpu311")} == missing | {data["slots"]["uniform_SVD_Q"]}
    assert all((p["vreport"] or p["vreport_cpu311"])["rows"] == 4000 for p in data["packages"].values())
    assert report["startup_returncode"] == 0xC0000409
    d01, d12 = (data["packages"][data["slots"][k]] for k in ("uniform_SVD_Q", "D-20"))
    assert d01["vreport"] == d01["vreport_cpu311"]
    d09, d13 = (data["packages"][data["slots"][k]] for k in ("D09", "D-25"))
    assert d09["bytes"] - d01["bytes"] <= .001 * data["controls"]["S0"]["bytes"] < d13["bytes"] - d01["bytes"]
    assert d09["vreport_cpu311"]["cross_entropy"] - d01["vreport_cpu311"]["cross_entropy"] <= -.003
    assert d09["vreport_cpu311"]["accuracy"] >= d01["vreport_cpu311"]["accuracy"] - .002
    assert -.003 < d12["vreport"]["cross_entropy"] - d01["vreport"]["cross_entropy"] < 0
    assert d12["bytes"] - d01["bytes"] > .001 * data["controls"]["S0"]["bytes"]
    assert round(d01["vreport"]["accuracy"] * 4000) - round(d12["vreport"]["accuracy"] * 4000) == 1
    d19, d20 = (data["packages"][data["slots"][k]] for k in ("D-16", "D20"))
    assert d20["vreport"]["cross_entropy"] - d19["vreport"]["cross_entropy"] <= -.003
    assert d20["bytes"] - d19["bytes"] <= .001 * data["controls"]["S0"]["bytes"]
    assert d20["vreport"]["accuracy"] - d19["vreport"]["accuracy"] >= -.002
    assert data["continuation"]["seconds_charged"] == 744 and data["continuation"]["lost_vsearch_rows"] == 4000
    assert sum(r["seconds_scope"] == "continuation_only" for r in data["exact"]) == 1
    assert len(data["controls"]) == 13 and data["gate"]["ready_for_search"]
    assert len(data["exact"]) == 9
    for r in data["exact"]:
        assert r["front"] == (r["quality_accepted"] and not any(
            x["quality_accepted"] and x["bytes"] <= r["bytes"] and _ce(x) <= _ce(r)
            and (x["bytes"] < r["bytes"] or _ce(x) < _ce(r)) for x in data["exact"]))


def test_paid_local_changes_and_deployed_size():
    rows = _evidence()["attempts"]
    assert [r["attempt"] for r in rows] == list(range(1, 25))
    assert len({r["workflow"] for r in rows}) == 24
    for row in rows:
        assert row["quality"]["rows"] == 4000
        assert 0 < row["parameter_count"] <= row["weight_bytes"] <= row["onnx_bytes"] < row["bytes"]
    data = _evidence()
    assert len(data["comparisons"]) == 16
    for change in data["comparisons"]:
        row, ref = rows[change["attempt"] - 1], rows[change["parent"] - 1]
        assert change["delta_bytes"] == row["bytes"] - ref["bytes"]
        assert change["delta_ce"] == _ce(row) - _ce(ref)
        assert change["delta_top1_pp"] == 100 * (row["quality"]["accuracy"] - ref["quality"]["accuracy"])
        assert change["fits_size"] == [row["bytes"] <= x for x in data["caps"]]
    for parent, donor, start in ((0, 2, 8), (1, 0, 16)):
        for i in range(8):
            genes = rows[parent]["genotype"]["genes"].copy()
            assert genes[i] != rows[donor]["genotype"]["genes"][i]
            genes[i] = rows[donor]["genotype"]["genes"][i]
            assert genes == rows[start + i]["genotype"]["genes"]


def test_prefix_winners_and_volume_without_using_report_scores():
    data = _evidence()
    rows = data["attempts"]
    dense = data["controls"]["dense_recovery"]
    raw = data["controls"]["S0"]["bytes"]
    assert data["caps"] == [raw * k // 100 for k in (16, 20, 25)]
    for r in rows:
        assert r["quality_accepted"] == (_ce(r) <= _ce(dense) + .05 and
                                         r["quality"]["accuracy"] >= dense["quality"]["accuracy"] - .02)
    assert [p["attempts"] for p in data["progress"]] == [8, 12, 16, 20, 24]
    expected = {"dense_recovery": dense, "uniform_SVD_Q": rows[0], "uniform_P_SVD_Q": rows[1],
                "D09": rows[8], "D10": rows[9], "D20": rows[19]}
    for p in data["progress"]:
        accepted = [r for r in rows[:p["attempts"]] if r["quality_accepted"]]
        assert p["eligible"] == len(accepted)
        for key, bound in (("hypervolume", 1.10), ("hypervolume_25", .25)):
            assert isclose(p[key], _union(accepted, _ce(dense), raw, bound), abs_tol=1e-12)
        for i, size in enumerate(data["caps"]):
            fits = [r for r in accepted if r["bytes"] <= size]
            pick = min(fits, key=lambda r: (_ce(r), r["bytes"], r["canonical_attempt_key"]), default=None)
            assert p["best_attempt"][i] == (pick["attempt"] if pick else None)
            assert p["first_feasible_attempt"][i] == (fits[0]["attempt"] if fits else None)
            if p["attempts"] == 24:
                expected[("D-16", "D-20", "D-25")[i]] = pick
    slots = {k: v["manifest_sha"] if v and v.get("quality_accepted", True) else None for k, v in expected.items()}
    assert slots == data["slots"]
    assert set(data["packages"]) == set(slots.values()) - {None}
    for slot, identity in slots.items():
        if identity:
            measured = data["packages"][identity]
            assert measured["vsearch"] == expected[slot]["quality"]
            assert measured["model_sha"] == expected[slot]["model_sha"]
            assert measured["bytes"] == expected[slot]["bytes"]
            assert measured["vreport"] is None or measured["vreport"]["rows"] == 4000
