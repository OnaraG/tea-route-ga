TEA LEAF COLLECTION PROJECT - DATASET (CM4607 Part A)
=====================================================
Files marked [SOURCE] were collected from outside. Files marked [MADE BY NOTEBOOK] are created by the
notebooks and can be re-created by running them in order.

--------------------------------------------------------------------------------------------------
1) tea_production_monthly_2015_2023.csv   [SOURCE]  -> used to train the ML model (target = high_kg)
   108 rows = 9 years x 12 months (Jan 2015 - Dec 2023).
     year, month   : the month
     high_kg       : Sri Lanka HIGH-grown tea produced that month (kg of made tea). Haputale is high-grown.
     medium_kg     : medium-grown tea (kg)
     low_kg        : low-grown tea (kg)
     total_kg      : all of Sri Lanka (kg) - includes a small green-tea amount
   Source: Forbes & Walker Tea Brokers, "Sri Lanka Tea Production" yearly summary PDFs (monthly table)
     https://www.forbestea.com/pdf/SRI%20LANKA%20TEA%20PRODUCTION%20SUMMAY%202015.pdf  (change the year)
   Notes: a few PDF cells had typing errors (e.g. "4.978,254" read as 4,978,254). Feb 2015 total looks
     mistyped in the PDF (parts do not add up) - total_kg is not used by the model.

2) weather_haputale_daily_2015_2023.csv   [SOURCE]  -> ML inputs
   Open-Meteo Historical Weather API (ERA5), Haputale (lat 6.7678, lon 80.9586), daily 2015-2023.
   The first 3 lines are location info (skipped when loading).
     time, precipitation_sum (mm), temperature_2m_mean / max / min (deg C)
   weather_nuwaraeliya_daily_2015_2023.csv, weather_talawakelle_daily_2015_2023.csv   [SOURCE]
     Same format, for Nuwara Eliya (6.9497, 80.7891) and Talawakelle/Dimbula (6.9370, 80.6580).
     Haputale + Nuwara Eliya + Talawakelle are averaged to match national high-grown tea.

3) collection_points.csv   [SOURCE + ASSUMED]  -> where the lorry goes
     id, name, type             : 0 = factory, 1-10 = collection points
     latitude, longitude        : Wikipedia / Mapcarta (factory, Adisham, Lipton's Seat approximate)
     elevation_m                : first estimate (replaced by point_elevations.csv in the model)
     normal_leaf_kg_per_day     : ASSUMED normal leaf amount (total 3,000 kg/day)
     supplier_type              : ASSUMED estate (has a leaf shed) or smallholder (no shed)
     quality_score_1to5         : higher elevation = better tea
     urgency_score_1to5         : smallholder / warmer place = leaf spoils faster
     importance_value_1to10     : quality + urgency, used as a weight in the freshness objective

4) model_parameters.csv   [SOURCE + ASSUMED]  -> lorry, fuel, wages, time rules, scoring rules
     Each value is marked REAL (with its source) or ASSUMED (with the reason).

5) distance_matrix_m.csv, duration_matrix_s.csv   [MADE BY 04_distances]
     11 x 11 road distance (metres) and driving time (seconds), row = from, column = to (0 = factory).
     Source: OpenRouteService Matrix API v2 (api.heigit.org), lorry profile "driving-hgv".
   point_elevations.csv   [MADE BY 04_distances]
     Elevation (m) of every place. Source: Open-Meteo Elevation API.
   distance_source.json   : which API and vehicle profile were used.

--------------------------------------------------------------------------------------------------
6) ml_dataset_monthly.csv   [MADE BY 01_data]
     Tea production joined with Haputale monthly weather (rain_total, rainy_days, temp_mean/max/min)
     and last month's rain and temperature. 107 rows (Feb 2015 - Dec 2023). Used for the first model.
   ml_dataset_monthly_highgrown.csv   [MADE BY 01_data]
     Tea production joined with the AVERAGE monthly weather of Haputale, Nuwara Eliya and Talawakelle
     (rain_total, rainy_days, temp_mean). 108 rows. Used for the final model.

7) leaf_scenarios.csv   [MADE BY 02_ml_model]
     scenario (low_leaf / expected / high_leaf), model_ratio (final ML prediction for January 2024),
     ratio (prediction + 10th / 50th / 90th percentile of the out-of-sample errors), ratio_std,
     total leaf for the 10 points.

8) leaf_per_point.csv   [MADE BY 03_simulation]
     Expected leaf (kg) at each collection point in each scenario.
   leaf_days.csv   [MADE BY 03_simulation]
     90 random days (3 scenarios x 30 days, seed 42): scenario, day, point_id, leaf_kg.
     Used INSIDE the GA for the late-risk objective.
   leaf_days_test.csv   [MADE BY 03_simulation]
     300 different random days (3 scenarios x 100 days, seed 2026), same columns.
     Used only to test the final routes (notebook 07) - days the GA never saw.

9) pareto_<scenario>.csv, chosen_routes_<scenario>.csv   [MADE BY 06_ga]
     The Pareto-front routes found by NSGA-II and the routes picked from it
     (freshest, shortest, cheapest fuel, balanced) compared with the nearest-neighbour rule.
   evaluation_summary.csv   [MADE BY 07_evaluation]
     Brute-force, multiple-run, random-search, t-test and tuning results for the report.
   eval_ga_runs.csv, eval_final_runs.csv, eval_random_runs.csv, eval_grid.csv, eval_robustness.csv,
   true_pareto_front.csv   [MADE BY 07_evaluation]   -> detailed tables used by the dashboard
   ml_walkforward.csv, ml_comparison.csv, ml_runs.csv   [MADE BY 02_ml_model]
     Walk-forward predictions, model comparison and 10-run t-test results (used by the dashboard).

Note on "normal" leaf: the normal_leaf_kg_per_day values are read as a normal day for the planning
month (January); the ML ratio says how much above/below that normal the planned month will be.
