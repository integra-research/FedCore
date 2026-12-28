"""Package B contracts using real GOLEM operators and a tiny metadata-only objective."""
from dataclasses import replace
import json
import random
import time
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from fedcore.algorithm.heterogeneous import cv
from fedcore.algorithm.heterogeneous.contracts import fingerprint
from fedcore.algorithm.heterogeneous.policy import SearchArm, paid_phase_boundaries, policy_for
from fedcore.algorithm.heterogeneous.search import recipe_family
from fedcore.algorithm.low_rank.compression_graph import CalibrationRef, ModelVersion
from fedcore.algorithm.low_rank.cv_grammar import CVBlockDomain, CVGrammarSpace
from fedcore.algorithm.low_rank.grammar_execution import NumericalFailure, StructuralInvalid
from fedcore.algorithm.low_rank.grammar_search import GrammarFitness
from fedcore.experiments import heterogeneous_package_b_search as search
from fedcore.experiments.heterogeneous_package_a import package_a_genotypes


@pytest.fixture
def space(monkeypatch):
    from fedcore.interfaces import fedcore_dispatcher

    # No tensors. Skip only the dispatcher's per-graph full process GC.
    monkeypatch.setattr(fedcore_dispatcher, "gc", SimpleNamespace(collect=lambda: None))
    catalog = cv.default_alternatives()
    structural = CVGrammarSpace(ModelVersion("package-b-test", "a" * 64),
                                CalibrationRef("b" * 64, (2, 3, 32, 32), "float32"),
                                tuple(CVBlockDomain(p, tuple(dict.fromkeys(r.structural for r in choices)))
                                      for p, choices in catalog.items()), "c" * 64, 44734408)
    return cv.HeterogeneousSpace(structural, tuple(cv.HeterogeneousDomain(p, tuple(sorted(choices, key=fingerprint)))
                                                   for p, choices in catalog.items()))


@pytest.mark.parametrize("seed", [503, 601])
def test_c_search_reuses_paid_prefix_without_opening_b_to_new_seeds(space, seed):
    from fedcore.experiments.heterogeneous_package_c import frozen_recipes, profile
    variants = package_a_genotypes(space, seed)
    frozen = frozen_recipes(profile())
    for label, data in frozen.items():
        assert cv.genotype_payload(cv.genotype_from_payload(data, space)) == data
        if label.startswith("D"):
            assert cv.genotype_payload(variants[int(label[1:]) - 1]) == data
    paid = []

    def evaluate(g):
        paid.append(g)
        return GrammarFitness(1 / len(paid), 100 + len(paid), True)

    args = space, "E0", seed, variants[:8], evaluate, time.perf_counter() + 60, lambda _: None
    with pytest.raises(ValueError):
        search.run_search(*args)
    stats = search.run_ordered_search(*args)
    assert tuple(paid[:8]) == variants[:8]
    assert len(set(paid)) == len(paid) == stats["charged_evaluations"] == 24
    assert stats["proposals"] <= 240


def _run(space, mode, seed=307, callback=None, deadline=None):
    rows, paid = [], []
    initial = package_a_genotypes(space, seed)[:8]

    def evaluate(g):
        paid.append(g)
        row = rows[-1]
        assert row["event"] == "proposal" and row["status"] == "charged"
        assert row["attempt_id"] == len(paid)
        assert row["canonical_attempt_key"] == fingerprint(cv.genotype_payload(g))
        if callback:
            outcome = callback(len(paid))
            if outcome is not None:
                return outcome
        return GrammarFitness(1 / len(paid), 100 + len(paid), quality_accepted=len(paid) % 3 != 0)

    result = search.run_search(space, mode, seed, initial, evaluate,
                               deadline if deadline is not None else time.perf_counter() + 60, rows.append)
    assert rows[-1] == dict(event="stopped", **result)
    json.dumps(rows, allow_nan=False)
    assert len(set(paid)) == len(paid) == result["charged_evaluations"]
    assert tuple(paid[:8]) == initial[:len(paid)]
    return result, rows, paid


@pytest.mark.parametrize("seed", [307, 401])
@pytest.mark.parametrize("mode", ["U", "G", "E0", "E1", "E2"])
def test_actual_golem_payments_and_moves(space, mode, seed):
    result, rows, paid = _run(space, mode, seed)
    assert result["status"] == "succeeded", result
    assert len(paid) == 24
    proposals = [r for r in rows if r["event"] == "proposal"]
    assert 24 <= result["proposals"] <= 240
    assert sorted(r["proposal_id"] for r in proposals) == list(range(1, result["proposals"] + 1))
    assert sum(r["status"] == "cache_hit" for r in proposals) == result["cache_hits"]
    assert sum(r["status"] == "unavailable" for r in proposals) == result["unavailable"]
    crossed = [r for r in proposals if r["operator"] == "grammar_crossover"]
    assert bool(crossed) == mode.startswith("E")
    assert all(r["attempt_id"] is None and r["status"] == "intermediate" for r in crossed)
    charged = [row for row in proposals if row["attempt_id"] is not None]
    assert [row["attempt_id"] for row in charged] == list(range(1, 25))
    known = {r["canonical_attempt_key"]: cv.genotype_from_payload(r["genotype"], space) for r in proposals}
    if mode == "U":
        assert all(len({recipe_family(g.recipe) for g in item.genes}) == 1 for item in paid)
    if mode == "G":
        assert any(len({recipe_family(g.recipe) for g in item.genes}) > 1 for item in paid)
    for row in charged[8:]:
        assert row["operator"] == "grammar_mutation"
        parent, = [known[key] for key in row["parents"]]
        child = paid[row["attempt_id"] - 1]
        details = row["mutation_details"]
        changed = [(a, b) for a, b in zip(parent.genes, child.genes) if a != b]
        assert len(changed) == details["changed_scopes"]
        if mode in ("U", "G"):
            if row["attempt_id"] in (9, 13, 17, 21):
                assert row["kind"] == "global" and len(changed) == 8
                assert len({recipe_family(b.recipe) for _, b in changed}) == 1
                assert all(recipe_family(a.recipe) != recipe_family(b.recipe) for a, b in changed)
            else:
                assert row["kind"] == "local" and len(changed) == 1
        elif mode == "E0":
            assert row["kind"] == "local" and len(changed) == 1
        else:
            assert len(changed) in {"local": (1,), "recipe": (1,), "budget_transfer": (2,),
                                    "group": (2, 3)}[row["kind"]]
    if mode == "E2":
        assert [r["mutation_details"]["stage"] for r in charged[8:]] == (
            ["explore"] * 5 + ["joint"] * 7 + ["refine"] * 4)


@pytest.mark.parametrize("budget,boundaries", [(20, (12, 17)), (24, (13, 20))])
def test_e1_matches_exact_discrete_e2_schedule(budget, boundaries):
    assert paid_phase_boundaries(budget, 8) == boundaries

    def policy(arm, n):
        return policy_for(arm, charged=n, maximum=budget, initial=8)

    means = [dict(policy(SearchArm.EXTENDED, n).weights) for n in range(8, budget)]
    staged = [dict(policy(SearchArm.STAGED, n).weights) for n in range(8, budget)]
    assert all(weights == means[0] for weights in means)
    for action, weight in means[0].items():
        assert weight == pytest.approx(sum(w[action] for w in staged) / len(staged))


@settings(max_examples=30, derandomize=True, database=None)
@given(st.lists(st.integers(0, 17), min_size=8, max_size=8))
def test_global_move_covers_exactly_the_families_absent_from_the_parent(indices):
    domains = tuple(cv.HeterogeneousDomain(path, choices) for path, choices in cv.default_alternatives().items())
    catalog = SimpleNamespace(domains=domains)
    products = search._homogeneous_product(catalog)
    parent = cv.HeterogeneousGenotype(tuple(cv.HeterogeneousGene(d.path, d.alternatives[i])
                                           for i, d in zip(indices, domains)))
    families = {recipe_family(g.recipe) for g in parent.genes}
    available = search._moves(parent, catalog, products, "G", True)
    assert set(available) == {recipe_family(c) for c in domains[0].alternatives} - families
    for family in available:
        child = search._move(parent, [family], products, True, random.Random(17))
        assert all(g.recipe in d.alternatives for g, d in zip(child.genes, domains))
        assert {recipe_family(g.recipe) for g in child.genes} == {family}
        assert all(a != b for a, b in zip(parent.genes, child.genes))


def test_repeated_search_replays_genotypes_and_restores_rng(space):
    before_py, before_np = random.getstate(), np.random.get_state()
    first = _run(space, "E2")
    second = _run(space, "E2")
    assert first[0] == second[0] and first[2] == second[2]
    assert random.getstate() == before_py
    after = np.random.get_state()
    assert before_np[0] == after[0] and before_np[2:] == after[2:]
    np.testing.assert_array_equal(before_np[1], after[1])


@pytest.mark.parametrize("mode,seed", [("D", 307), ("U", 101), ("Random", 401), ("E3", 401)])
def test_unknown_profiles_never_call_the_objective(space, mode, seed):
    with pytest.raises(ValueError, match="mode or seed"):
        search.run_search(space, mode, seed, (), pytest.fail, time.perf_counter() + 60, pytest.fail)


def test_reordered_or_duplicate_prefix_is_rejected_before_payments(space):
    initial = package_a_genotypes(space)[:8]
    for bad in (initial[::-1], initial[:-1], initial[:7] + initial[:1], package_a_genotypes(space, 401)[:8]):
        with pytest.raises(ValueError, match="prefix"):
            search.run_search(space, "G", 307, bad, pytest.fail, time.perf_counter() + 60, pytest.fail)


def test_unavailable_homogeneous_local_moves_cannot_change_to_global(space, monkeypatch):
    original = search._moves

    def global_only(parent, domain, products, mode, global_move):
        return original(parent, domain, products, mode, global_move) if global_move else ()

    monkeypatch.setattr(search, "_moves", global_only)
    result, rows, paid = _run(space, "U")
    assert result["status"] == "incomplete" and result["reason"] == "no_admissible_parent"
    assert len(paid) == 9 and result["unavailable"] == 8
    assert all(r["kind"] == "local" for r in rows if r.get("status") == "unavailable")


def test_duplicates_consume_proposals_but_do_not_advance_the_global_slot(space, monkeypatch):
    # Force previously paid anchors on the global move, always different from the parent.
    svd, pruned, ptq = package_a_genotypes(space)[:3]

    def duplicate(parent, options, products, global_move, rng):
        assert global_move
        return next(g for g in (ptq, svd, pruned) if recipe_family(g.genes[0].recipe) in options)

    monkeypatch.setattr(search, "_move", duplicate)
    result, rows, paid = _run(space, "U")
    assert result["status"] == "incomplete" and result["reason"] == "proposal_budget"
    assert result["proposals"] == 240 and len(paid) == 8
    assert result["cache_hits"] == 232
    assert all(r["attempt_id"] is None and r["kind"] == "global"
               for r in rows if r.get("status") == "cache_hit")


def test_pending_mutations_are_recorded_on_partial_batch(space, monkeypatch):
    monkeypatch.setattr(search, "MAX_PROPOSALS", 18)
    result, rows, paid = _run(space, "E1")
    assert result["reason"] == "proposal_budget" and len(paid) == 8
    assert len([r for r in rows if r.get("status") == "unassessed"]) == 2
    assert len([r for r in rows if r["event"] == "proposal"]) == 18


def test_cached_last_proposal_of_first_e2_chunk_keeps_payment_13_in_explore(space, monkeypatch):
    original = search.mutate_with_policy
    initial = package_a_genotypes(space)[:8]
    duplicate = True

    def repeat_once(parent, *args, **kwargs):
        nonlocal duplicate
        decision = original(parent, *args, **kwargs)
        if duplicate:
            # The dispatcher reads the first mutation of this chunk last.
            duplicate = False
            return replace(decision, genotype=next(g for g in initial if g != parent))
        return decision

    monkeypatch.setattr(search, "mutate_with_policy", repeat_once)
    result, events, _ = _run(space, "E2")
    assert result["status"] == "succeeded" and result["cache_hits"] >= 1
    proposals = [r for r in events if r["event"] == "proposal" and r["operator"] == "grammar_mutation"]
    assert proposals[4]["status"] == "cache_hit"
    paid = [r for r in proposals if r["status"] == "charged"]
    assert paid[4]["attempt_id"] == 13 and paid[4]["mutation_details"]["stage"] == "explore"
    assert paid[5]["attempt_id"] == 14 and paid[5]["mutation_details"]["stage"] == "joint"


@pytest.mark.parametrize("mode", ["U", "E2"])
def test_domain_failures_are_charged_once_and_excluded_from_survivors(space, mode):
    failures = {9: StructuralInvalid(()), 13: NumericalFailure("bad", "nonfinite")}
    result, events, paid = _run(space, mode, callback=failures.get)
    assert result["status"] == "succeeded" and result["failures"] == 2
    rejected = {fingerprint(cv.genotype_payload(paid[i - 1])) for i in failures}
    assert all(rejected.isdisjoint(row["keys"]) for row in events if row["event"] == "population")


def test_no_valid_prefix_stops_before_offspring(space):
    result, _, paid = _run(space, "E0", callback=lambda i: StructuralInvalid(()))
    assert result["reason"] == "no_valid_parents" and len(paid) == result["failures"] == 8


def test_expired_deadline_and_late_result(space, monkeypatch):
    now = [1.]
    monkeypatch.setattr(search, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    result, _, paid = _run(space, "G", deadline=1.)
    assert result["reason"] == "time_budget" and not paid

    def late(attempt):
        if attempt == 9:
            now[0] = 62.

    result, rows, paid = _run(space, "E1", callback=late, deadline=61.)
    assert result["status"] == "incomplete" and result["reason"] == "time_budget"
    assert len(paid) == 9
    assert all(r["charged"] == 8 for r in rows if r["event"] == "population")


@pytest.mark.parametrize("fault", ["runtime", "nonfinite", "journal"])
def test_fatal_errors_reach_caller_without_automatic_retry(space, fault):
    calls = []

    def evaluate(g):
        calls.append(g)
        if fault == "nonfinite":
            return GrammarFitness(float("nan"), 1)
        raise RuntimeError("interrupted")

    def emit(row):
        if fault == "journal" and row.get("status") == "charged":
            raise OSError("could not write")

    with pytest.raises({"runtime": RuntimeError, "nonfinite": ValueError, "journal": OSError}[fault]):
        search.run_search(space, "U", 307, package_a_genotypes(space)[:8], evaluate,
                          time.perf_counter() + 60, emit)
    assert len(calls) == (0 if fault == "journal" else 1)


@pytest.mark.parametrize("mode", ["D", "U", "G", "E0", "E1", "E2"])
def test_worker_ledger_roundtrip(space, mode, monkeypatch, tmp_path):
    from fedcore.experiments import heterogeneous_package_b as b

    seed = 401
    order = b.named_order(space, seed)
    study = dict(orders={"401": order}, pilot={})

    def evaluate(_cv, directory, genotype, entry, pilot, deadline):
        assert time.perf_counter() < deadline and entry["genotype"] == cv.genotype_payload(genotype)
        return dict(entry, quality_accepted=True, quality=dict(cross_entropy=1 / entry["attempt"]),
                    bytes=100 + entry["attempt"])

    monkeypatch.setattr(b, "_evaluate", evaluate)
    result = b.run_arm(SimpleNamespace(space=space), study, "401-" + mode, tmp_path, time.perf_counter() + 60)
    rows = result["attempts"]
    assert len(rows) == 24 and result["search"]["status"] == "succeeded"
    events = [json.loads(line) for line in (tmp_path / "search.jsonl").read_text().splitlines()]
    proposals = [e for e in events if e["event"] == "proposal"]
    assert [e["measurement"] for e in events if e["event"] == "measured_b"] == rows
    b.validate_proposals(mode, rows, proposals, order)
    first = next(p for p in proposals if p["status"] == "charged")
    first["genotype"] = rows[1]["genotype"]
    with pytest.raises(ValueError, match="Recipe"):
        b.validate_proposals(mode, rows, proposals, order)
    first["proposal_id"] = 0
    with pytest.raises(ValueError, match="proposal"):
        b.validate_proposals(mode, rows, proposals, order)
