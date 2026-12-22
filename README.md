# Tea Leaf Collection Route Optimisation – Haputale, Sri Lanka

CM4607 Computational Intelligence – Coursework Part A.

A tea factory lorry leaves **Dambatenne Tea Factory**, collects green leaf from **10 collection points** around Haputale and returns to the factory. This project combines **machine learning** (how much leaf will there be?) with a **multi-objective genetic algorithm** (NSGA-II: which order should the lorry visit the points?).

## How it works

```
Tea production + weather ──► ML model ──► leaf scenarios (low / expected / high)
                                                │
Collection points ─────────────────────► Simulation ──► kg of leaf at each point (+ 90 random days)
                                                │
Road distances, times, elevations ─────► NSGA-II GA ──► Pareto front of best trade-off routes
```

**Objectives (all minimised):** weighted freshness loss · distance · fuel cost · late risk
**Constraints:** lorry weight (≤ 6,000 kg incl. crates), back at the factory by 20:30, overtime limit

## Run the notebooks in order

| Notebook | What it does | Main output |
|---|---|---|
| `01_data.ipynb` | Cleans tea production and Haputale weather, builds monthly features | `ml_dataset_monthly.csv` |
| `02_ml_model.ipynb` | Baselines, Linear Regression, Random Forest, ratio model, leaf scenarios | `leaf_scenarios.csv` |
| `03_simulation.ipynb` | Leaf at each point per scenario + 90 random days, lorry capacity | `leaf_per_point.csv`, `leaf_days.csv` |
| `04_distances.ipynb` | Road distances / times (OpenRouteService) and elevations (Open-Meteo) – needs internet + API key | `distance_matrix_m.csv`, `duration_matrix_s.csv`, `point_elevations.csv` |
| `05_objectives.ipynb` | Explains and tests the route model and the 4 objectives | – |
| `06_ga.ipynb` | NSGA-II search, Pareto front, chosen routes, convergence, map | `pareto_<scenario>.csv`, `chosen_routes_<scenario>.csv` |

The route model (shared by notebooks 05–06) is in **`src/tea_route.py`**.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Notebook 04 only: create a file `.env` in the repo folder containing `ORS_API_KEY=your_key` (free key from openrouteservice.org). `.env` is in `.gitignore`, so the key never goes to GitHub. All other notebooks run offline from the CSV files in `dataset/`.

## Data sources

See `dataset/README.txt` for every file, its columns and its source.
