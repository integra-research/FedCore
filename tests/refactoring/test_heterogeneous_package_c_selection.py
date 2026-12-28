"""Offline checks for PLAN_C §§2–4. No model, accelerator or evaluation data required."""
import json
from math import inf, nextafter
from pathlib import Path

import pytest

from fedcore.experiments.heterogeneous_package_c_selection import allowed, conclusions, progress, select, winner


def row(key, size=1000, ce=.2, errors=200, **extra):
    return dict(canonical_attempt_key=key, manifest_sha=key, model_sha=key, bytes=size,
                quality=dict(cross_entropy=ce, accuracy=(4000 - errors) / 4000, rows=4000), **extra)


@pytest.mark.parametrize("level,d,k", [("strict", .01, 10), ("primary", .02, 20), ("broad", .05, 80)])
def test_inclusive_limits_use_each_control_and_never_round_ce(level, d, k):
    controls = row("S0", ce=.2, errors=215), row("DR", ce=.21, errors=200)
    for a, b in (controls, controls[::-1]):
        assert allowed(row("ok", ce=.2 + d, errors=200 + k, quality_accepted=False), a, b, level)
        assert not allowed(row("ce", ce=nextafter(.2 + d, inf)), a, b, level)
        assert not allowed(row("errors", errors=201 + k), a, b, level)


@pytest.mark.parametrize("invalid", [dict(rows=3999), dict(accuracy=.9001), dict(cross_entropy=inf)])
def test_invalid_measurement_is_not_a_quality_rejection(invalid):
    candidate = row("a")
    candidate["quality"].update(invalid)
    with pytest.raises(ValueError):
        allowed(candidate, row("S0"), row("DR"))


def test_history_includes_paid_failures_and_early_winner_without_promoting_partial_runs():
    controls = row("S0"), row("DR")
    rows = [row(str(i), ce=.3, attempt=i) for i in range(1, 25)]
    rows[0] = dict(attempt=1, quality=None, bytes=None, failure="rejected")
    rows[2] = row("x", 1100, ce=.19, attempt=3)
    rows[8] = row("a", ce=.21, attempt=9)
    rows[10] = row("c", attempt=11)
    rows[15] = row("b", attempt=16)
    assert winner(reversed(rows), *controls) is rows[15]
    assert winner(rows[:2], *controls) is None
    steps = progress(rows, *controls)
    assert [s["attempts"] for s in steps] == [8, 12, 16, 20, 24]
    assert [s["levels"]["primary"]["best_attempt"] for s in steps] == [3, 11, 16, 16, 16]
    assert all(s["levels"]["primary"]["first_attempt"] == 3 and s["failed"] == 1 for s in steps)
    fixed = dict(S0=controls[0], DR=controls[1])
    assert select(fixed, {"503-D": rows[:23]})["arms"]["503-D"]["primary"] is None
    with pytest.raises(ValueError):
        select(fixed, {"503-D": rows[:-1] + [rows[0]]})


def test_package_b_vsearch_reproduces_archive_b_at_all_three_levels():
    path = Path(__file__).resolve().parents[2] / "docs/heterogeneous_compression/package_b/results.json"
    b = json.loads(path.read_text(encoding="utf-8"))
    controls = b["pilot"]["S0"], b["pilot"]["dense_recovery"]
    for label, primary, broad in (
        ("307-D", (10, 1, 8687979), (20, 7, 5585996)),
        ("307-E0", (6, 16, 7649121), (16, 13, 5008791)),
        ("401-D", (10, 1, 8687979), (20, 2, 6709712)),
        ("401-E0", (4, 16, 6690232), (15, 10, 5372370)),
    ):
        steps = progress(b["arms"][label]["attempts"], *controls)
        for level, expected in (("strict", (0, None, None)), ("primary", primary), ("broad", broad)):
            last = steps[-1]["levels"][level]
            assert (last["accepted"], last["best_attempt"], last["best_bytes"]) == expected


@pytest.fixture
def study():
    models, scores = {}, {}
    for model in ("31001", "31002", "31003"):
        fixed = {name: row(model + name, size) for name, size in
                 dict(S0=5000, DR=5001, D01=1200, D02=1300, D12=1000, E24=950, E16=900).items()}
        arms = {}
        for seed in ("503", "601"):
            for mode, size in (("D", 1000), ("E0", 855)):
                label = seed + "-" + mode
                rows = [row(f"{model}-{seed}-{i}", 4000, attempt=i) for i in range(1, 24)]
                rows.append(row(model + label, size, attempt=24))
                arms[label] = rows
                scores[model + label] = rows[-1]["quality"].copy()
        models[model] = dict(fixed=fixed, arms=arms, selection=select(fixed, arms))
        scores.update({r["manifest_sha"]: r["quality"].copy() for r in fixed.values()})
        scores[model + "E24"] = row("report", ce=.2 + .002, errors=208)["quality"]
    return models, scores


def test_four_questions_including_inclusive_pair_boundaries_and_shared_references(study):
    result = conclusions(*study)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["decisions"] == {"Q-C-TRANSFER": True, "Q-C-PAIR": True, "Q-C-MIN": True, "Q-C-REUSE": True}
    assert result["recommendation"] == "search"
    assert result["transfers"]["31001"]["fraction_s0"] == .19
    assert result["coverage"]["E24"]["total"] == len(result["comparisons"]["D12"]["pairs"]) == 3
    assert result["comparisons"]["D12"]["pairs"][0]["delta_top1_pp"] == -.2
    assert result["comparisons"]["fixed_best"]["range_pct"] == [5, 5]
    assert len(result["comparisons"]["E24"]["pairs"]) == result["coverage"]["E0"]["confirmed"] == 6


@pytest.mark.parametrize("change", ["errors", "ce", "size"])
def test_pair_can_fail_independently_of_transfer(study, change):
    models, scores = study
    if change == "size":
        models["31001"]["fixed"]["E24"]["bytes"] += 1
    else:
        scores["31001E24"] = row("r", errors=209 if change == "errors" else 200,
                                 ce=nextafter(.2 + .002, inf) if change == "ce" else .2)["quality"]
    decisions = conclusions(models, scores)["decisions"]
    assert decisions["Q-C-TRANSFER"] and not decisions["Q-C-PAIR"]


def test_only_frozen_recipe_can_confirm_even_when_another_would_pass(study):
    models, scores = study
    scores["31001E16"]["cross_entropy"] = .225
    models["31002"]["fixed"]["E24"]["quality"]["accuracy"] = .91
    result = conclusions(models, scores)
    assert result["panels"]["31001"]["primary"]["fixed_best"]["status"] == "report_rejected"
    assert result["panels"]["31001"]["broad"]["fixed_best"]["status"] == "confirmed"
    assert result["transfers"]["31002"]["status"] == "search_rejected"
    assert result["comparisons"]["fixed_best"]["candidate_only"] == 2
    assert result["comparisons"]["fixed_best"]["pairs"][0]["saving_pct"] is None
    assert result["decisions"]["Q-C-MIN"] and not result["decisions"]["Q-C-REUSE"]
    assert not result["decisions"]["Q-C-TRANSFER"] and not result["decisions"]["Q-C-PAIR"]
    models["31001"]["selection"]["fixed_best"]["primary"] = "E24"
    with pytest.raises(ValueError, match="Frozen"):
        conclusions(models, scores)


def test_missing_score_and_short_arm_leave_gaps_distinct_from_observed_rejection(study):
    models, scores = study
    scores.pop("31001503-E0")
    scores["31001601-E0"]["accuracy"] = .91
    model = models["31002"]
    model["arms"]["503-E0"].pop()
    model["selection"] = select(model["fixed"], model["arms"])
    result = conclusions(models, scores)
    comp = result["comparisons"]["D"]
    assert [p["candidate_status"] for p in comp["pairs"][:3]] == ["missing", "report_rejected", "incomplete"]
    assert all(p["saving_pct"] is None for p in comp["pairs"][:3])
    assert comp["reference_only"] == 1 and comp["median_pct"] is None
    assert not result["decisions"]["Q-C-MIN"] and not result["decisions"]["Q-C-REUSE"]
    assert result["coverage"]["E0"] == dict(total=6, search_pass=5, search_rate=5/6, confirmed=3,
                                            confirmed_rate=.5, confirmation_rate=.6, missing=2)


def test_empty_fixed_slot_counts_both_search_successes_but_not_missing_controls(study):
    models, scores = study
    data = models["31001"]
    for name in ("D01", "D02", "D12", "E24", "E16"):
        data["fixed"][name]["quality"]["cross_entropy"] = .225
    data["selection"] = select(data["fixed"], data["arms"])
    scores.pop("31002DR")
    result = conclusions(models, scores)
    assert result["panels"]["31001"]["primary"]["fixed_best"]["status"] == "empty"
    assert result["panels"]["31001"]["broad"]["fixed_best"]["name"] == "E16"
    assert result["comparisons"]["fixed_best"]["candidate_only"] == 2
    assert result["transfers"]["31002"]["status"] == "missing"
    assert not any(result["decisions"].values())


def test_mean_of_percentages_by_model_and_no_single_loss_even_with_good_mean(study):
    models, scores = study
    arms = models["31001"]["arms"]
    arms["503-E0"][-1]["bytes"] = 900
    arms["601-D"][-1]["bytes"] = 2000
    arms["601-E0"][-1] = arms["601-D"][-1].copy()
    result = conclusions(models, scores)
    assert result["comparisons"]["D"]["mean_pct"]["31001"] == 5
    tie = result["comparisons"]["D"]["pairs"][1]
    assert tie["tied"] and tie["saved_bytes"] == 0
    assert result["decisions"]["Q-C-MIN"] and result["recommendation"] == "fixed"
    arms["503-E0"][-1]["bytes"] = 899
    arms["601-E0"][-1].update(bytes=2001, manifest_sha="31001601-E0")
    comparison = conclusions(models, scores)["comparisons"]["D"]
    assert comparison["mean_pct"]["31001"] > 5 and not comparison["passed"]
