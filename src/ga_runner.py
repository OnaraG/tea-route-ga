"""
ga_runner.py - run NSGA-II quickly (used by the dashboard, app/dashboard.py).

Same GA as notebook 06 (permutation sampling, order crossover, swap mutation,
NSGA-II, tuned settings pop 120 / swap 0.1), but it scores the whole population
at once with evaluate_batch(), so one run takes a few seconds instead of minutes.
"""

import numpy as np
import pandas as pd
from pymoo.core.problem import Problem
from pymoo.core.mutation import Mutation
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.ox import OrderCrossover
from pymoo.operators.sampling.rnd import PermutationRandomSampling
from pymoo.optimize import minimize

from tea_route import evaluate_batch, late_risk_batch, leaf_row


class FastTeaRouteProblem(Problem):
    """4 objectives (freshness, km, fuel, late risk) + 2 constraints for a whole population at once."""

    def __init__(self, leaf, days, prob):
        super().__init__(n_var=10, n_obj=4, n_ieq_constr=2, xl=0, xu=9)
        self.leaf_row, self.days, self.prob = leaf_row(leaf), days, prob

    def _evaluate(self, X, out, *args, **kwargs):
        routes = X.astype(int) + 1                                   # genes 0..9 -> point ids 1..10
        b = evaluate_batch(routes, np.tile(self.leaf_row, (len(routes), 1)), self.prob)
        out["F"] = np.c_[b["freshness"], b["distance_km"], b["fuel_cost_rs"],
                         late_risk_batch(routes, self.days, self.prob)]
        out["G"] = np.c_[b["late_min"], b["overtime_excess_h"]]      # must be <= 0


class SwapMutation(Mutation):
    """Swap two random stops; uses pymoo's seeded random generator (repeatable runs)."""

    def __init__(self, prob_swap=0.1):
        super().__init__()
        self.prob_swap = prob_swap

    def _do(self, problem, X, random_state=None, **kwargs):
        Y = X.copy()
        for i in range(len(Y)):
            if random_state.random() < self.prob_swap:
                a, b = random_state.choice(len(Y[i]), 2, replace=False)
                Y[i][[a, b]] = Y[i][[b, a]]
        return Y


def run_nsga2(leaf, days, prob, pop_size=120, n_gen=100, prob_swap=0.1, seed=42, callback=None):
    """Run NSGA-II and return (pareto_routes, pareto_F) - routes as lists of point ids."""
    algorithm = NSGA2(pop_size=pop_size, sampling=PermutationRandomSampling(),
                      crossover=OrderCrossover(), mutation=SwapMutation(prob_swap),
                      eliminate_duplicates=True)
    extra = {"callback": callback} if callback is not None else {}
    res = minimize(FastTeaRouteProblem(leaf, days, prob), algorithm, ("n_gen", n_gen),
                   seed=seed, **extra)
    routes = [[int(g) + 1 for g in x] for x in res.X]
    return routes, res.F


def nearest_neighbour(prob):
    """Baseline without a GA: always drive to the closest unvisited point (by km)."""
    route, here, left = [], 0, set(range(1, 11))
    while left:
        nxt = min(left, key=lambda p: prob["dist_km"][here][p])
        route.append(nxt)
        left.remove(nxt)
        here = nxt
    return route
