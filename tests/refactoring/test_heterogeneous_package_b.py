"""Protocol B. Selection uses search receipts only. Validation never changes the chosen method."""
from copy import deepcopy

import pytest

from fedcore.experiments.heterogeneous_package_b import (
    SEEDS, comparison, decision, profile, schedule, seal_panel, select_w,
)


def test_archive_is_not_paid_again_and_alarms_are_cumulative():
    spec = profile()
    jobs = schedule(spec)
    assert [name for name, _ in jobs] == [
        "307-U", "307-G", "307-E0", "307-E1", "307-E2", "401-E1", "401-E2", "401-E0", "401-G", "401-U", "401-D"]
    assert sum(group == "B1" for _, group in jobs) == 5
    assert len(jobs) * spec["paid"] == 264
    assert sum(spec["seconds"].values()) == 22500


def test_minimax_requires_two_full_pairs_then_compares_bytes_and_declared_order():
    arms = {}
    for mode, ce, size in (("D", (.2, .2), 80), ("G", (.15, .201), 80),
                           ("E0", (.196, .196), 79), ("E1", (.196, .196), 78), ("E2", (.195, .196), 78)):
        for seed, quality in zip(SEEDS, ce):
            arms[f"{seed}-{mode}"] = dict(complete=True, progress=[
                dict(best_ce=[None, quality, quality], best_bytes=[None, size, size])])
    ranking = profile()["rank"]
    assert select_w(arms, ranking)["winner"] == "E1"
    arms["307-E1"]["complete"] = False
    assert select_w(arms, ranking)["winner"] == "E2"
    arms["401-D"]["progress"][0]["best_ce"][1] = None
    assert select_w(arms, ranking)["winner"] is None


def test_vreport_does_not_replace_a_missing_or_tied_pair():
    panel = dict(choice=dict(winner="E2"), slots={f"{s}-{arm}-{cap}": f"{s}-{arm}"
                 for s in SEEDS for arm in profile()["order"][str(s)] for cap in (16, 20, 25)})
    scores = {f"{s}-D": dict(cross_entropy=.21, accuracy=.91, bytes=200) for s in SEEDS}
    scores["307-E2"] = dict(cross_entropy=.20, accuracy=.908, bytes=201)
    assert decision(panel, scores, 1000)["proceed"] is None
    scores["401-E2"] = dict(cross_entropy=.209, accuracy=.91, bytes=201)
    assert decision(panel, scores, 1000)["proceed"] is True
    scores["401-E2"]["bytes"] = 202
    assert decision(panel, scores, 1000)["proceed"] is False
    panel["slots"]["401-E2-20"] = "401-D"
    assert decision(panel, scores, 1000)["proceed"] is False
    scores["401-E2"].update(bytes=190, cross_entropy=.211)
    assert comparison("401-E2", "401-D", scores, 1000)["compact"]


def test_sealing_keeps_empty_slots_and_rejects_mismatched_equal_hashes():
    package = dict(bytes=44714892, manifest_sha="a"*64, model_sha="c"*64,
                   workflow="dense", quality=dict(cross_entropy=.215))
    pilot = {name: deepcopy(package) for name in ("S0", "dense_recovery", "uniform_SVD_Q", "uniform_P_SVD_Q")}
    study = dict(orders={str(s): [] for s in SEEDS}, profile=profile(), pilot=pilot)
    results = {f"{s}-{arm}": dict(attempts=[], search=dict(status="incomplete", charged_evaluations=0))
               for s in SEEDS for arm in profile()["order"][str(s)]}
    seal = seal_panel(study, "study", results)
    assert len(seal["packages"]) == 1 and list(seal["slots"].values()).count(None) == 36
    assert seal["choice"]["winner"] is None
    pilot["uniform_P_SVD_Q"]["bytes"] -= 1
    with pytest.raises(ValueError, match="identical package"):
        seal_panel(study, "study", results)
