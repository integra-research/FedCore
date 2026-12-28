"""Sequential Package B search with the native GOLEM population update.

The first eight *payments* follow D. Crossed graphs are intermediate proposals.
Each other proposal is charged before invoking the caller, or explicitly rejected.
"""
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
import math
import random
import time

from fedcore.algorithm.heterogeneous import cv
from fedcore.algorithm.heterogeneous.contracts import fingerprint
from fedcore.algorithm.heterogeneous.policy import SearchArm, mutate_with_policy, paid_phase_boundaries, policy_for
from fedcore.algorithm.heterogeneous.search import _homogeneous_product, recipe_family
from fedcore.algorithm.low_rank.grammar_execution import NumericalFailure, StructuralInvalid
from fedcore.algorithm.low_rank.grammar_search import GrammarFitness, grammar_graph
from .heterogeneous_package_a import package_a_genotypes


MAX_PROPOSALS = 240
MAX_EVALUATIONS = 24
PREFIX = 8
GLOBAL_ATTEMPTS = (9, 13, 17, 21)


class _Stop(BaseException):
    """Stop through GOLEM's null-fitness handling without retrying an assessment."""


def _key(genotype):
    return fingerprint(cv.genotype_payload(genotype))


def _genotype(graph):
    return graph.nodes[0].parameters["genotype"]


def _moves(parent, space, products, mode, global_move):
    """Enumerate families or single edits, never the Cartesian product of eight domains."""
    families = tuple(recipe_family(g.recipe) for g in parent.genes)
    if global_move:
        # Even for mixed parents, every block changes family. One common destination.
        return tuple(f for f in products if f not in families)
    return tuple((i, alt) for i, (gene, domain) in enumerate(zip(parent.genes, space.domains))
                 for alt in domain.alternatives if alt != gene.recipe
                 and (mode == "G" or recipe_family(alt) == families[i]))


def _move(parent, options, products, global_move, rng):
    choice = rng.choice(options)
    genes = list(parent.genes)
    if global_move:
        genes = [replace(gene, recipe=rng.choice(alts)) for gene, alts in zip(genes, products[choice])]
    else:
        index, recipe = choice
        genes[index] = replace(genes[index], recipe=recipe)
    return replace(parent, genes=tuple(genes))


class _Search:
    def __init__(self, space, mode, seed, evaluate, deadline, emit):
        self.space, self.mode = space, mode
        self.rng = random.Random(seed)
        self.evaluate, self.deadline, self.emit = evaluate, deadline, emit
        self.arm = None if mode in ("U", "G") else SearchArm(mode)
        self.products = _homogeneous_product(space)
        self.boundaries = (*paid_phase_boundaries(MAX_EVALUATIONS, PREFIX), MAX_EVALUATIONS)
        self.proposals = self.charged = self.hits = self.unavailable = 0
        self.cache = {}
        self.pending = {}

    def check_time(self):
        if time.perf_counter() >= self.deadline:
            raise _Stop("time_budget")

    def reserve(self, count=1):
        self.check_time()
        if self.charged >= MAX_EVALUATIONS:
            raise _Stop("evaluation_budget")
        if self.proposals + count > MAX_PROPOSALS:
            raise _Stop("proposal_budget")

    def propose(self, child, operator, kind, parents=(), details=None, status=None):
        self.reserve()
        self.proposals += 1
        data = dict(proposal_id=self.proposals, operator=operator, kind=kind, mutation_details=details or {},
                    parents=[_key(g) for g in parents], genotype=cv.genotype_payload(child),
                    canonical_attempt_key=_key(child), created_at=time.perf_counter())
        if status:
            self.emit(dict(event="proposal", **data, status=status, attempt_id=None))
            return
        graph = grammar_graph(child)
        graph._compression_proposal_id = self.proposals
        self.pending[self.proposals] = data
        self.emit(dict(event="created", **data))
        return graph

    def observe(self, graph):
        # The GOLEM objective reads CE and bytes separately. Only the first read
        # of a newly proposed graph may affect the ledger.
        try:
            child = _genotype(graph)
            self.check_time()
            row = self.pending.pop(graph._compression_proposal_id, None)
            if row is None:
                return self.cache[child]
            if child in self.cache:
                self.hits += 1
                self.emit(dict(event="proposal", **row, status="cache_hit", attempt_id=None))
                return self.cache[child]
            attempt = self.charged + 1
            if row["canonical_attempt_key"] != _key(child) or attempt > MAX_EVALUATIONS:
                raise RuntimeError("Unexpected GOLEM proposal or payment")
            if attempt <= PREFIX:
                if row["operator"] != "initial" or row["proposal_id"] != attempt:
                    raise RuntimeError("Dispatcher changed the common prefix order")
            else:
                if self.arm:
                    expected = policy_for(self.arm, charged=attempt - 1, maximum=MAX_EVALUATIONS, initial=PREFIX)
                    if row["mutation_details"]["stage"] != expected.stage:
                        raise RuntimeError("Mutation crossed its paid stage boundary")
                elif (attempt in GLOBAL_ATTEMPTS) != (row["kind"] == "global"):
                    raise RuntimeError("Mutation did not match its paid position")
            self.charged = attempt
            self.emit(dict(event="proposal", **row, status="charged", attempt_id=attempt))
            score = self.evaluate(child)
            self.check_time()
            if type(score) in (StructuralInvalid, NumericalFailure):
                self.cache[child] = score
                if attempt == PREFIX and not any(type(v) is GrammarFitness for v in self.cache.values()):
                    raise _Stop("no_valid_parents")
                return score
            if (type(score) is not GrammarFitness or score.extra != () or type(score.quality_accepted) is not bool
                    or any(type(x) not in (int, float) or not math.isfinite(x) for x in score.values)
                    or score.quality < 0 or score.cost <= 0):
                raise ValueError("Expected finite Vsearch CE and positive deployment bytes")
            self.cache[child] = score
            return score
        except Exception as error:
            raise _Stop("evaluation_failed") from error

    def metric(self, graph, index):
        score = self.observe(graph)
        if type(score) is not GrammarFitness:
            # GOLEM converts a metric rejection to null fitness. A repeated
            # dispatcher read still only sees the cached rejection.
            raise ValueError(f"No selection fitness for {type(score).__name__}")
        return score.values[index]

    def cross(self, first, second, **kwargs):
        self.reserve(2)
        parents = (_genotype(first), _genotype(second))
        seed = self.rng.randrange(2**32)
        children = cv.crossover_genotypes(*parents, self.space, seed=seed)
        for parent, child in zip(parents, children):
            changed = sum(a != b for a, b in zip(parent.genes, child.genes))
            self.propose(child, "grammar_crossover", "exchange", parents,
                         dict(seed=seed, changed_scopes=changed), "intermediate")
        return tuple(map(grammar_graph, children))

    def mutate(self, graph, **kwargs):
        self.reserve()
        parent = _genotype(graph)
        seed = self.rng.randrange(2**32)
        if self.arm:
            decision = mutate_with_policy(parent, self.space, arm=self.arm, seed=seed, charged=self.charged,
                                          maximum=MAX_EVALUATIONS, initial=PREFIX)
            child, kind, details = decision.genotype, decision.kind, dict(decision.details)
        else:
            global_move = self.charged + 1 in GLOBAL_ATTEMPTS
            options = _moves(parent, self.space, self.products, self.mode, global_move)
            if not options:
                self.reject(parent, global_move)
                return graph
            child = _move(parent, options, self.products, global_move, random.Random(seed))
            kind = "global" if global_move else "local"
            details = dict(stage=kind, charged=self.charged)
        details.update(seed=seed, changed_scopes=sum(a != b for a, b in zip(parent.genes, child.genes)),
                       changed_families=sum(recipe_family(a.recipe) != recipe_family(b.recipe)
                                            for a, b in zip(parent.genes, child.genes)))
        return self.propose(child, "grammar_mutation", kind, (parent,), details)

    def reject(self, parent, global_move):
        self.unavailable += 1
        self.propose(parent, "grammar_mutation", "global" if global_move else "local", (parent,),
                     dict(changed_scopes=0, changed_families=0, charged=self.charged), "unavailable")

    def batch_limit(self):
        self.reserve()
        return next(n for n in self.boundaries if n > self.charged) - self.charged

    def reproduce_h1(self, reproducer, population, evaluator, pop_size):
        # H1 changes move class at individual payments. Filter before SPEA2,
        # reusing parents only when the eligible pool has been exhausted.
        self.reserve()
        offspring, used = [], set()
        while len(offspring) < pop_size and self.charged < MAX_EVALUATIONS:
            self.reserve()
            global_move = self.charged + 1 in GLOBAL_ATTEMPTS
            eligible = []
            for item in population:
                parent = _genotype(item.graph)
                if _moves(parent, self.space, self.products, self.mode, global_move):
                    eligible.append(item)
                else:
                    self.reject(parent, global_move)
            if not eligible:
                raise _Stop("no_admissible_parent")
            available = [item for item in eligible if item.uid not in used]
            if not available:
                used.clear()
                available = eligible
            parent, = reproducer.selection(available, 1)
            used.add(parent.uid)
            child = reproducer.mutation(parent)
            if child:
                # Retry a cached proposal in the same slot. Passing duplicates
                # into GOLEM's diversity refill would bypass the parent filter.
                duplicate = _genotype(child.graph) in self.cache
                evaluated = evaluator([child])
                if not duplicate:
                    offspring.extend(evaluated)
        return offspring


def _optimize(session, initial):
    from golem.core.adapter import IdentityAdapter
    from golem.core.optimisers.genetic.gp_params import GPAlgorithmParameters
    from golem.core.optimisers.genetic.operators.crossover import CrossoverTypesEnum
    from golem.core.optimisers.genetic.operators.selection import SelectionTypesEnum
    from golem.core.optimisers.objective import Objective
    from golem.core.optimisers.optimization_parameters import GraphRequirements
    from golem.core.optimisers.optimizer import GraphGenerationParams
    from fedcore.interfaces.fedcore_optimizer import FedcoreEvoOptimizer

    class PackageBOptimizer(FedcoreEvoOptimizer):
        @property
        def _progressbar(self):
            # GOLEM's EmptyProgressBar.__exit__ returns True even on a fatal
            # exception. Keep its no-op update/close, propagate every stop.
            return nullcontext(super()._progressbar)

    objective = Objective({"Vsearch_CE": lambda g: session.metric(g, 0)},
                          {"package_bytes": lambda g: session.metric(g, 1)}, is_multi_objective=True)
    params = GPAlgorithmParameters(
        multi_objective=True, pop_size=PREFIX, max_pop_size=PREFIX, selection_types=[SelectionTypesEnum.spea2],
        mutation_types=[session.mutate], mutation_prob=1., variable_mutation_num=False,
        crossover_types=[session.cross] if session.arm else [CrossoverTypesEnum.none],
        crossover_prob=1. if session.arm else 0., max_num_of_operator_attempts=4)
    graphs = [session.propose(g, "initial", "initial") for g in initial]
    session.check_time()
    requirements = GraphRequirements(
        num_of_generations=64, early_stopping_iterations=64, early_stopping_timeout=60,
        timeout=timedelta(seconds=session.deadline - time.perf_counter()), n_jobs=1, show_progress=False,
        keep_history=True, history_dir=None, agent_dir=None, max_depth=1, min_arity=0, max_arity=0)

    def valid(graph):
        child = _genotype(graph)
        return cv.normalize_genotype(child, session.space) == child and (
            session.mode != "U" or len({recipe_family(g.recipe) for g in child.genes}) == 1)

    generation = GraphGenerationParams(adapter=IdentityAdapter(), rules_for_constraint=(valid,),
                                       available_node_types=["compression_genotype"])
    # FedcoreDispatcher evaluates each chunk from the tail. Reverse only the
    # submitted prefix so the actual payment order matches D.
    optimizer = PackageBOptimizer(objective, graphs[::-1], requirements, generation, params,
                                  compression_grammar_profile=True)
    optimizer.limit_reproduction_batches(session.batch_limit)
    if not session.arm:
        repro = optimizer.reproducer
        repro.reproduce_uncontrolled = lambda population, evaluator, pop_size: session.reproduce_h1(
            repro, population, evaluator, pop_size)
    original_stop = optimizer.stop_optimization
    optimizer.stop_optimization = lambda: session.charged >= MAX_EVALUATIONS or original_stop()
    optimizer.set_iteration_callback(lambda population, *args: session.emit(dict(
        event="population", generation=optimizer.current_generation_num, charged=session.charged,
        keys=[_key(_genotype(i.graph)) for i in population])))
    optimizer.optimise(objective)


def run_search(space, mode, seed, initial, evaluate, deadline, emit):
    """Use a perf_counter deadline excluding the caller's finalization reserve.

    evaluate(genotype) returns GrammarFitness(CE, bytes, quality_accepted),
    StructuralInvalid or NumericalFailure. Fatal evaluator and journal
    exceptions propagate to the caller without retries.
    """
    if (type(mode) is not str or mode not in ("U", "G", "E0", "E1", "E2")
            or type(seed) is not int or seed not in (307, 401)):
        raise ValueError("Unknown Package B search mode or seed")
    return run_ordered_search(space, mode, seed, initial, evaluate, deadline, emit)


def run_ordered_search(space, mode, seed, initial, evaluate, deadline, emit):
    """Run a prevalidated profile, preserving the B proposal, cache and charging rules."""
    import numpy as np

    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError("A finite absolute deadline is required")
    session = _Search(space, mode, seed, evaluate, min(deadline, time.perf_counter() + 2970), emit)
    initial = tuple(initial)
    if initial != package_a_genotypes(space, seed)[:PREFIX]:
        raise ValueError("The exact common paid prefix in D order is required")
    before_py, before_np = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        _optimize(session, initial)
        reason = "evaluation_budget" if session.charged == MAX_EVALUATIONS else "optimizer_stopped"
    except _Stop as stop:
        if stop.__cause__ is not None:
            raise stop.__cause__ from None
        reason = str(stop)
    finally:
        random.setstate(before_py)
        np.random.set_state(before_np)
    for row in session.pending.values():
        emit(dict(event="proposal", **row, status="unassessed", attempt_id=None))
    complete = reason == "evaluation_budget" and len(session.cache) == MAX_EVALUATIONS
    result = dict(status="succeeded" if complete else "incomplete", reason=reason,
                  proposals=session.proposals, charged_evaluations=session.charged,
                  cache_hits=session.hits, unavailable=session.unavailable,
                  failures=sum(type(x) is not GrammarFitness for x in session.cache.values()))
    emit(dict(event="stopped", **result))
    return result
