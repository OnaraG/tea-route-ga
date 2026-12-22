"""
tea_route.py - the "route model" for the tea leaf collection problem.

Everything the GA needs to score one route lives here, so every notebook
(05_objectives, 06_ga, 07_evaluation) uses exactly the same rules.

A route (= one chromosome) is the visiting order of the 10 collection points,
e.g. [10, 1, 3, 5, 6, 4, 2, 7, 8, 9]. The lorry always starts and ends at the
factory (id 0). If the next stop's leaf will not fit, the lorry first goes back
to the factory to unload, then continues (weight constraint).

HOW TO EXPLAIN THIS FILE (viva)
  1. load_problem()   -> reads all inputs (distances, times, heights, prices, rules) once.
  2. simulate_route() -> "drives" one route on the computer, stop by stop, and returns
                         the objective values + constraint checks. This IS the fitness function.
  3. late_risk()      -> drives the same route on 30 random days (ML uncertainty) and counts
                         how often it is late -> objective 4.
  4. objectives()     -> the 4 numbers the GA minimises.
  5. evaluate_batch() -> the same rules as simulate_route(), but for thousands of routes at once
                         (numpy). Only used to make brute force and repeated runs fast.

Why the weight constraint is handled INSIDE the route model (not as a GA penalty):
  the lorry simply returns to the factory when the next load will not fit, so every
  chromosome is decoded into a route that never overloads the lorry. The GA can never
  produce an overweight lorry, so no penalty is needed. (This is called a "decoder".)
"""

import math
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Load all the data the route model needs
# ---------------------------------------------------------------------------
def load_problem(data_dir="../dataset"):
    """Read every input file once and return them in one dictionary.
    Reading once and passing the dictionary around keeps the GA fast
    (the files are not re-read for every one of the thousands of routes)."""
    points = pd.read_csv(f"{data_dir}/collection_points.csv").sort_values("id")
    elev = pd.read_csv(f"{data_dir}/point_elevations.csv").sort_values("id")
    params = pd.read_csv(f"{data_dir}/model_parameters.csv")
    P = dict(zip(params["parameter"], params["value"]))   # name -> value (text)

    # Road distance (m) and driving time (s) between every pair of places.
    # Row = from, column = to. Index 0 = factory, 1..10 = collection points.
    dist_m = pd.read_csv(f"{data_dir}/distance_matrix_m.csv", index_col=0).values
    time_s = pd.read_csv(f"{data_dir}/duration_matrix_s.csv", index_col=0).values

    def hhmm_to_min(text):
        """'14:00' -> 840 minutes after midnight."""
        h, m = text.split(":")
        return int(h) * 60 + int(m)

    return {
        "names": dict(zip(points["id"], points["name"])),
        "importance": dict(zip(points["id"], points["importance_value_1to10"].fillna(0))),
        "elevation": dict(zip(elev["id"], elev["elevation_api_m"])),
        "dist_km": dist_m / 1000.0,
        "time_min": time_s / 60.0,
        # lorry and crates
        "lorry_empty": float(P["lorry_empty_weight"]),
        "lorry_max": float(P["lorry_max_gross_weight"]),
        "crate_leaf": float(P["crate_max_leaf"]),
        "crate_weight": float(P["crate_empty_weight"]),
        # time rules
        "start_min": hhmm_to_min(P["lorry_start_time"]),
        "deadline_min": hhmm_to_min(P["delivery_deadline"]),
        "block_min": float(P["time_block"]),                       # 30-minute blocks
        "ready_min": hhmm_to_min(P["leaf_ready_time"]),            # leaf ready at the points
        "point_wait_weight": float(P["point_wait_weight"]),        # roadside waiting counts 0.5
        "load_min": float(P["loading_time_per_stop"]),
        "unload_min": float(P["unloading_time_at_factory"]),
        # fuel
        "diesel_price": float(P["diesel_price"]),
        "fuel_empty": float(P["fuel_use_empty"]),                  # L per km
        "fuel_per_tonne": float(P["fuel_extra_per_tonne"]),        # L per km per 1000 kg
        "fuel_per_100m": float(P["fuel_extra_per_100m_climb"]),    # L per 100 m uphill
        # driver
        "wage_hour": float(P["driver_hourly_rate"]),
        "normal_hours": float(P["normal_hours_per_day"]),
        "ot_multiplier": float(P["overtime_multiplier"]),
        "max_ot_hours_day": float(P["max_overtime_per_week"]) / 6,  # 12 h/week over 6 days = 2 h/day
        # money value of leaf (only used to report the loss in rupees)
        "quality_loss_per_block": float(P["quality_loss_per_block"]) / 100,
        "leaf_value_per_kg": float(P["made_tea_price"]) / float(P["green_leaf_per_kg_made_tea"]),
    }


# ---------------------------------------------------------------------------
# 2. Small helper rules
# ---------------------------------------------------------------------------
def crates_weight(leaf_kg, prob):
    """Weight of the crates needed for this much leaf (every 20 kg -> 1 crate)."""
    return math.ceil(leaf_kg / prob["crate_leaf"]) * prob["crate_weight"]


def max_leaf_per_trip(prob):
    """Largest leaf load that keeps lorry + crates + leaf under the maximum gross weight."""
    leaf = 0
    while prob["lorry_empty"] + (leaf + 1) + crates_weight(leaf + 1, prob) <= prob["lorry_max"]:
        leaf += 1
    return leaf


def leg_fuel_litres(a, b, carried_kg, prob):
    """Fuel for driving from place a to place b while carrying `carried_kg` (leaf + crates).
    = distance x (empty use + extra per tonne carried) + extra for climbing uphill."""
    km = prob["dist_km"][a][b]
    climb_m = max(prob["elevation"][b] - prob["elevation"][a], 0)   # only uphill costs extra
    per_km = prob["fuel_empty"] + prob["fuel_per_tonne"] * (carried_kg / 1000)
    return km * per_km + (climb_m / 100) * prob["fuel_per_100m"]


def driver_salary(hours, prob):
    """Hourly pay; hours above the normal day are paid at the overtime rate (1.5x)."""
    normal = min(hours, prob["normal_hours"])
    overtime = max(hours - prob["normal_hours"], 0)
    return prob["wage_hour"] * (normal + prob["ot_multiplier"] * overtime)


# ---------------------------------------------------------------------------
# 3. Walk one route and calculate everything
# ---------------------------------------------------------------------------
def simulate_route(route, leaf, prob, keep_log=False):
    """
    Drive the lorry along `route` for one day.

    route : list of point ids (a permutation of 1..10)  -> the chromosome
    leaf  : dict {point_id: kg of leaf waiting there today}
    prob  : the dictionary from load_problem()

    Returns a dictionary with the 4 objectives, the constraint checks and
    (optionally) a step-by-step log of the day.
    """
    cap = max_leaf_per_trip(prob)
    here = 0                       # start at the factory
    clock = prob["start_min"]      # minutes after midnight
    on_board = []                  # leaf currently in the lorry: (point_id, kg, pickup_time)
    load = 0.0                     # kg of leaf in the lorry
    km = litres = 0.0              # running totals for objectives 2 and 3
    freshness = 0.0                # objective 1: weighted kg x 30-min blocks
    freshness_plain = 0.0          # kg x blocks without importance (for the rupee estimate)
    trips = 1
    log = []

    def drive(to):
        """Drive from `here` to `to`, adding distance, time and fuel.
        (`nonlocal` lets this small inner function update the running totals
        of simulate_route - like sharing the lorry's trip meter.)"""
        nonlocal here, clock, km, litres
        carried = load + crates_weight(load, prob)
        litres += leg_fuel_litres(here, to, carried, prob)
        km += prob["dist_km"][here][to]
        clock += prob["time_min"][here][to]
        here = to

    def unload_at_factory():
        """At the factory: count how long every load on board has been waiting, in 30-min blocks.
        Two kinds of waiting:
          - at the collection point: from 'leaf ready' (14:00) until the lorry loads it -> counts 0.5
          - in the lorry: from loading until it reaches the factory                    -> counts 1.0
        Freshness loss += kg x (lorry blocks + 0.5 x point blocks) x importance value."""
        nonlocal clock, load, on_board, freshness, freshness_plain
        for pid, kg, picked in on_board:
            lorry_wait = clock - picked                                   # minutes in the lorry
            point_wait = max(picked - prob["load_min"] - prob["ready_min"], 0)   # minutes at the roadside
            lorry_blocks = math.ceil(lorry_wait / prob["block_min"])      # started 30-min blocks (31 min -> 2 blocks)
            point_blocks = math.ceil(point_wait / prob["block_min"])
            blocks = lorry_blocks + prob["point_wait_weight"] * point_blocks
            freshness += kg * blocks * prob["importance"][pid]
            freshness_plain += kg * blocks
            if keep_log:
                log.append({"event": "delivered", "place": prob["names"][pid], "kg": kg,
                            "point_wait_min": round(point_wait), "lorry_wait_min": round(lorry_wait),
                            "blocks": blocks})
        clock += prob["unload_min"]
        on_board, load = [], 0.0

    # Visit the stops in the order the chromosome says
    for stop in route:
        kg = float(leaf[stop])
        # Weight constraint: if this stop's leaf will not fit, go back and unload first
        if load + kg > cap:
            drive(0)
            if keep_log:
                log.append({"event": "return to factory (lorry full)", "place": prob["names"][0],
                            "time": clock, "load_kg": load})
            unload_at_factory()
            trips += 1
        drive(stop)
        clock += prob["load_min"]                  # time to load the crates
        on_board.append((stop, kg, clock))         # leaf starts waiting once it is on the lorry
        load += kg
        if keep_log:
            log.append({"event": "pick up", "place": prob["names"][stop], "kg": kg,
                        "time": clock, "load_kg": load})

    drive(0)                                       # final return to the factory
    arrival = clock
    if keep_log:
        log.append({"event": "final arrival", "place": prob["names"][0], "time": clock, "load_kg": load})
    unload_at_factory()

    hours = (clock - prob["start_min"]) / 60       # whole working day incl. last unloading
    result = {
        # --- objective values for this one day (objective 4, late risk, needs 30 days -> late_risk()) ---
        "freshness_loss": freshness,                       # objective 1
        "distance_km": km,                                 # objective 2
        "fuel_cost_rs": litres * prob["diesel_price"],     # objective 3
        "salary_rs": driver_salary(hours, prob),           # reported only (moves with distance, r = 0.997)
        # --- constraint checks (0 = OK, >0 = how badly broken) ---
        "late_min": max(arrival - prob["deadline_min"], 0),
        "overtime_excess_h": max(hours - prob["normal_hours"] - prob["max_ot_hours_day"], 0),
        # --- extra information for the report ---
        "trips": trips,
        "fuel_litres": litres,
        "hours": hours,
        "arrival_min": arrival,
        "freshness_loss_rs": freshness_plain * prob["quality_loss_per_block"] * prob["leaf_value_per_kg"],
    }
    if keep_log:
        result["log"] = log
    return result


# ---------------------------------------------------------------------------
# 4. Objective 4: late risk (uses the random days from notebook 03)
# ---------------------------------------------------------------------------
def load_days(scenario, data_dir="../dataset"):
    """The simulated random days of one scenario, as a list of {point_id: kg} dictionaries."""
    days = pd.read_csv(f"{data_dir}/leaf_days.csv")
    days = days[days["scenario"] == scenario]
    return [dict(zip(d["point_id"], d["leaf_kg"])) for _, d in days.groupby("day")]


def late_risk(route, days, prob):
    """% of the random days on which this route gets back to the factory after the deadline.
    A short route can still be risky: on heavy-leaf days it needs a return trip and runs late."""
    late_days = sum(1 for leaf in days if simulate_route(route, leaf, prob)["late_min"] > 0)
    return 100.0 * late_days / len(days)


# ---------------------------------------------------------------------------
# 5. What the GA minimises
# ---------------------------------------------------------------------------
def objectives(route, leaf, days, prob):
    """The 4 objective values (all minimised) for one route = the GA's fitness.
    1 freshness loss, 2 distance (km), 3 fuel cost (Rs), 4 late risk (% of random days late).
    Driver salary is NOT an objective any more (it moved together with distance, r = 0.997),
    but it is still calculated by simulate_route() and reported in the results."""
    r = simulate_route(route, leaf, prob)
    return [r["freshness_loss"], r["distance_km"], r["fuel_cost_rs"], late_risk(route, days, prob)]


def clock_text(minutes):
    """840 -> '14:00'"""
    minutes = int(round(minutes))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


# ---------------------------------------------------------------------------
# 6. FAST "batch" version of the same rules (used in 07_evaluation)
# ---------------------------------------------------------------------------
# simulate_route() drives ONE route at a time - easy to read, but too slow to check
# all 3.6 million routes (brute force) or to repeat the GA many times.
# evaluate_batch() follows exactly the same rules, but drives MANY routes at once
# using numpy arrays (one row = one route). The result is checked against
# simulate_route() in 07_evaluation, so both versions give the same numbers.

def evaluate_batch(routes, leaf_rows, prob):
    """
    routes    : array (N, 10) of point ids, one route per row
    leaf_rows : array (N, 11) - kg of leaf at each place (column = point id, column 0 = factory) for each row
    Returns a dictionary of arrays (length N): freshness, distance_km, fuel_cost_rs, late_min,
    overtime_excess_h, salary_rs, trips, arrival_min.
    """
    routes = np.asarray(routes, dtype=int)
    leaf_rows = np.asarray(leaf_rows, dtype=float)
    N, n_stops = routes.shape
    rows = np.arange(N)
    D, T = prob["dist_km"], prob["time_min"]
    elev = np.array([prob["elevation"][i] for i in range(D.shape[0])])
    imp = np.array([prob["importance"][i] for i in range(D.shape[0])])
    cap = max_leaf_per_trip(prob)

    here = np.zeros(N, dtype=int)                 # every lorry starts at the factory (0)
    clock = np.full(N, float(prob["start_min"]))
    load = np.zeros(N)
    km = np.zeros(N)
    litres = np.zeros(N)
    trips = np.ones(N, dtype=int)
    pickup = np.zeros((N, n_stops))               # time each stop's leaf was loaded
    deliver = np.zeros((N, n_stops))              # time that leaf reached the factory
    on_board = np.zeros((N, n_stops), dtype=bool)

    def drive(mask, to):
        """Drive the lorries in `mask` from `here` to `to` (array of place ids)."""
        a, b = here[mask], to
        carried = load[mask] + np.ceil(load[mask] / prob["crate_leaf"]) * prob["crate_weight"]
        climb = np.maximum(elev[b] - elev[a], 0)
        per_km = prob["fuel_empty"] + prob["fuel_per_tonne"] * carried / 1000
        litres[mask] += D[a, b] * per_km + climb / 100 * prob["fuel_per_100m"]
        km[mask] += D[a, b]
        clock[mask] += T[a, b]
        here[mask] = b

    def unload(mask):
        """Lorries in `mask` are at the factory: mark their leaf as delivered and unload."""
        idx = np.where(mask)[0]
        for k in range(n_stops):
            hit = idx[on_board[idx, k]]
            deliver[hit, k] = clock[hit]
            on_board[hit, k] = False
        clock[mask] += prob["unload_min"]
        load[mask] = 0

    for k in range(n_stops):
        stop = routes[:, k]
        kg = leaf_rows[rows, stop]
        full = load + kg > cap                     # weight constraint -> return first
        if full.any():
            drive(full, np.zeros(full.sum(), dtype=int))
            unload(full)
            trips[full] += 1
        allm = np.ones(N, dtype=bool)
        drive(allm, stop)
        clock += prob["load_min"]
        pickup[:, k] = clock
        on_board[:, k] = True
        load += kg

    allm = np.ones(N, dtype=bool)
    drive(allm, np.zeros(N, dtype=int))            # final return
    arrival = clock.copy()
    unload(allm)

    # Freshness: lorry blocks + 0.5 x roadside blocks, weighted by importance
    kg_all = leaf_rows[rows[:, None], routes]
    lorry_blocks = np.ceil((deliver - pickup) / prob["block_min"])
    point_wait = np.maximum(pickup - prob["load_min"] - prob["ready_min"], 0)
    point_blocks = np.ceil(point_wait / prob["block_min"])
    blocks = lorry_blocks + prob["point_wait_weight"] * point_blocks
    freshness = (kg_all * blocks * imp[routes]).sum(axis=1)

    hours = (clock - prob["start_min"]) / 60
    normal = np.minimum(hours, prob["normal_hours"])
    overtime = np.maximum(hours - prob["normal_hours"], 0)
    return {
        "freshness": freshness,
        "distance_km": km,
        "fuel_cost_rs": litres * prob["diesel_price"],
        "late_min": np.maximum(arrival - prob["deadline_min"], 0),
        "overtime_excess_h": np.maximum(hours - prob["normal_hours"] - prob["max_ot_hours_day"], 0),
        "salary_rs": prob["wage_hour"] * (normal + prob["ot_multiplier"] * overtime),
        "trips": trips,
        "arrival_min": arrival,
    }


def leaf_row(leaf_dict, n_places=11):
    """{point_id: kg} -> array of length 11 (index = point id, factory = 0 kg)."""
    row = np.zeros(n_places)
    for pid, kg in leaf_dict.items():
        row[int(pid)] = kg
    return row


def late_risk_batch(routes, days, prob):
    """Late risk (% of random days late) for many routes at once."""
    routes = np.asarray(routes, dtype=int)
    N, n_days = len(routes), len(days)
    day_rows = np.array([leaf_row(d) for d in days])               # (n_days, 11)
    rep_routes = np.repeat(routes, n_days, axis=0)                 # each route once per day
    rep_leaf = np.tile(day_rows, (N, 1))
    late = evaluate_batch(rep_routes, rep_leaf, prob)["late_min"].reshape(N, n_days)
    return (late > 0).mean(axis=1) * 100
