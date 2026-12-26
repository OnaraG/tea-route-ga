"""
Tea Leaf Collection Route Optimisation – project dashboard (CM4607 Part A)

Run from the repo folder:
    source venv/bin/activate
    streamlit run app/dashboard.py

Works offline: it reads the CSV files in dataset/ (made by the notebooks) and runs
the GA live with the fast batch route model (a few seconds).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent          # repo folder
DATA = ROOT / "dataset"
sys.path.append(str(ROOT / "src"))
from tea_route import load_problem, load_days, simulate_route, late_risk, clock_text, max_leaf_per_trip
from ga_runner import run_nsga2, nearest_neighbour

st.set_page_config(page_title="Tea Route GA – Haputale", page_icon="🍃", layout="wide")

# ---------------------------------------------------------------------------
# Look & feel: one colour per module (same colours as the modular diagram)
# ---------------------------------------------------------------------------
COL = {"data": "#4a5568", "ml": "#2f7d4f", "sim": "#b7791f", "model": "#6b46c1",
       "ga": "#2b6cb0", "eval": "#c53030", "tea": "#1f5135"}

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
[data-testid="stSidebar"] {background: linear-gradient(180deg, #1f5135 0%, #2f7d4f 100%);}
[data-testid="stSidebar"] * {color: #f0fff4 !important;}
.hero {border-radius: 14px; padding: 22px 28px; color: white; margin-bottom: 18px;}
.hero h1 {color: white; margin: 0 0 4px 0; font-size: 2.0rem;}
.hero p {color: #f0fff4; margin: 0; font-size: 1.02rem;}
.kpi {border-radius: 12px; padding: 14px 16px; color: white; height: 100%;}
.kpi .v {font-size: 1.7rem; font-weight: 700; line-height: 1.2;}
.kpi .l {font-size: 0.85rem; opacity: 0.92;}
.card {background: #ffffff; border: 1px solid #e2e8f0; border-left: 6px solid #2f7d4f;
       border-radius: 10px; padding: 14px 18px; margin-bottom: 12px;}
.card h4 {margin: 0 0 6px 0;}
.pill {display: inline-block; padding: 3px 12px; border-radius: 999px; color: white;
       font-size: 0.8rem; font-weight: 600; margin-bottom: 6px;}
.viva {background: #fffaf0; border: 1px dashed #dd6b20; border-radius: 10px; padding: 12px 18px; margin-top: 18px;}
[data-testid="stMetric"] {background: #f7fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 10px 14px;}
.stTabs [data-baseweb="tab"] {font-weight: 600;}
</style>
""", unsafe_allow_html=True)


def hero(title, subtitle, color):
    """Coloured banner at the top of each page."""
    st.markdown(f'<div class="hero" style="background: linear-gradient(90deg, {color} 0%, {color}cc 100%);">'
                f'<h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def kpis(items):
    """Row of coloured number cards: items = [(value, label, colour), ...]."""
    cols = st.columns(len(items))
    for col, (value, label, color) in zip(cols, items):
        col.markdown(f'<div class="kpi" style="background:{color};"><div class="v">{value}</div>'
                     f'<div class="l">{label}</div></div>', unsafe_allow_html=True)
    st.write("")

def card(title, body, color):
    """White card with a coloured left edge (body may contain simple HTML)."""
    st.markdown(f'<div class="card" style="border-left-color:{color};"><h4 style="color:{color};">{title}</h4>'
                f'{body}</div>', unsafe_allow_html=True)

def pill(text, color):
    st.markdown(f'<span class="pill" style="background:{color};">{text}</span>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data (loaded once and cached)
# ---------------------------------------------------------------------------
@st.cache_data
def load_csv(name):
    return pd.read_csv(DATA / name)

@st.cache_resource
def problem():
    return load_problem(str(DATA))

prob = problem()
points = load_csv("collection_points.csv").set_index("id")
leaf_table = load_csv("leaf_per_point.csv")
scenarios = load_csv("leaf_scenarios.csv")

def say(lines):
    items = "".join(f"<li>{line}</li>" for line in lines)
    st.markdown(f'<div class="viva"><b></b><ul style="margin:6px 0 0 0;">{items}</ul></div>',
                unsafe_allow_html=True)

def route_map(route, leaf, title):
    """Matplotlib map: factory + points, lines in visiting order, return trips dashed red."""
    cap = max_leaf_per_trip(prob)
    path, load = [0], 0
    for stop in route:                                  # same return rule as the route model
        if load + leaf[stop] > cap:
            path.append(0)
            load = 0
        path.append(stop)
        load += leaf[stop]
    path.append(0)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for k, (a, b) in enumerate(zip(path[:-1], path[1:])):
        mid_return = (a == 0 or b == 0) and 0 < k < len(path) - 2
        ax.plot([points.loc[a, "longitude"], points.loc[b, "longitude"]],
                [points.loc[a, "latitude"], points.loc[b, "latitude"]],
                linestyle="--" if mid_return else "-", color="#c53030" if mid_return else "#2f7d4f", lw=1.8)
    for pid, p in points.iterrows():
        factory = pid == 0
        ax.scatter(p["longitude"], p["latitude"], s=220 if factory else 130,
                   marker="s" if factory else "o", color="#b45309" if factory else "#2f7d4f", zorder=3)
        label = p["name"] if factory else f"{p['name']} ({route.index(pid) + 1})"
        ax.annotate(label, (p["longitude"], p["latitude"]), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_aspect(1 / np.cos(np.radians(6.8)))
    ax.grid(alpha=0.3)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("🍃 Tea Route GA")
st.sidebar.caption("Haputale tea leaf collection · ML + NSGA-II")
page = st.sidebar.radio("Page", ["1 · Overview", "2 · ML forecast", "3 · Route planner",
                                 "4 · Evaluation", "5 · Data & assumptions"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Pipeline**<br>📊 Data → 🤖 ML → 🎲 Simulation → 🧬 NSGA-II → ✅ Evaluation",
                    unsafe_allow_html=True)
st.sidebar.markdown("---")


# ===========================================================================
# 1. OVERVIEW
# ===========================================================================
if page.startswith("1"):
    hero("🍃 Tea leaf collection route optimisation",
         "Haputale, Sri Lanka · one lorry, one factory, 10 collection points · ML + multi-objective GA (NSGA-II)", COL["tea"])
    kpis([("3,628,800", "possible visiting orders (10!)", COL["ga"]),
          ("3.2%", "feasible on a high-leaf day (back by 20:30)", COL["eval"]),
          ("4", "objectives: freshness · km · fuel · late risk", COL["model"]),
          ("0.33%", "of all routes checked by the GA", COL["ml"])])

    tab1, tab2, tab3 = st.tabs(["🎯 Problem", "🧩 Solution design", "📍 Collection points"])
    with tab1:
        a, b = st.columns(2)
        with a:
            card("Why it matters",
                 "<ul><li>Green leaf loses quality from the moment it is plucked.</li>"
                 "<li><b>Transport time</b> is the 2nd biggest factor in made-tea quality (Samanga &amp; Sachitra, 2017).</li>"
                 "<li>Sri Lanka produced 199 million kg of tea in Jan–Sep 2025 (Daily Mirror, 2025).</li></ul>", COL["tea"])
            card("Rules the lorry must follow",
                 "<ul><li>Leaf at the factory <b>before 20:30</b> the same day (Tea Board).</li>"
                 "<li>Lorry + crates + leaf ≤ <b>6,000 kg</b> → about <b>3,180 kg</b> of leaf per trip.</li>"
                 "<li>Driver overtime limited to about 2 hours a day.</li></ul>", COL["eval"])
        with b:
            card("Why it is hard",
                 "<ul><li>Leaf amounts change with the weather → on heavy days the lorry needs a <b>return trip</b>.</li>"
                 "<li>Goals conflict: the freshest route is not the shortest, a short route can be late.</li>"
                 "<li>3.6 million possible orders – too many to compare by hand.</li></ul>", COL["ga"])
            card("What the solution gives the manager",
                 "<ul><li>A set of <b>best trade-off routes</b> (Pareto front).</li>"
                 "<li>For each: visiting order, km, fuel cost, late risk, return time and a map.</li></ul>", COL["ml"])
    with tab2:
        pill("Holistic view", COL["tea"])
        st.image(str(ROOT / "docs/diagrams/holistic_view.png"))
        pill("Modular diagram – modules, inputs and outputs", COL["ga"])
        st.image(str(ROOT / "docs/diagrams/modular_diagram.png"))
    with tab3:
        a, b = st.columns([1, 1.1])
        with a:
            tbl = points.loc[1:, ["name", "elevation_m", "supplier_type", "normal_leaf_kg_per_day", "importance_value_1to10"]]
            tbl.columns = ["Point", "Elevation (m)", "Type", "Normal leaf (kg/day)", "Importance (1–10)"]
            st.dataframe(tbl, width="stretch", height=390)
            st.caption("Importance = quality score (higher = better tea) + urgency score (smallholder / warm place = spoils faster).")
        with b:
            leaf_exp = dict(zip(leaf_table["id"], leaf_table["expected"]))
            st.pyplot(route_map(list(range(1, 11)), leaf_exp, "Factory (square) and the 10 collection points"))
    say(["A real Sri Lankan industry problem: daily green-leaf collection for one factory near Haputale.",
         "ML predicts how much leaf there will be (with uncertainty); a simulation turns that into kg at each point; NSGA-II finds the best trade-off visiting orders.",
         "It is multi-objective: freshness loss, distance, fuel cost and late risk – there is no single best route, so we return a Pareto front.",
         "Constraints: lorry weight (handled by returning to the factory when full), 20:30 deadline, overtime limit."])


# ===========================================================================
# 2. ML FORECAST
# ===========================================================================
elif page.startswith("2"):
    wf = load_csv("ml_walkforward.csv")
    comp = load_csv("ml_comparison.csv")
    runs = load_csv("ml_runs.csv")
    hero("🤖 ML forecast – how much leaf will there be?",
         "Random Forest: last month's level + weather correction · weather from 3 high-grown areas", COL["ml"])
    comp = comp[comp["Method"] != "ML – Haputale weather"].reset_index(drop=True)      # final model + 2 baselines
    comp["Method"] = comp["Method"].replace({"ML – high-grown weather (3 areas)": "ML model (final)"})
    kpis([(f"{comp.iloc[2, 1]:.1f}%", "ML error (MAPE, 2019–2023)", COL["ml"]),
          (f"{comp.iloc[1, 1]:.1f}%", "baseline: same as last month", COL["data"]),
          (f"{comp.iloc[0, 1]:.1f}%", "baseline: usual monthly average", "#718096"),
          ("10 / 10", "runs where the ML beats both baselines", COL["ga"])])

    tab1, tab2, tab3 = st.tabs(["📈 Forecast vs actual", "⚖️ Model comparison", "🎲 Leaf scenarios"])
    with tab1:
        card("How it was tested",
             "<b>Walk-forward:</b> each year 2019–2023 is predicted using only the years before it (5 tests, 60 months) – "
             "the way a forecast is used in real life.", COL["ml"])
        wf["date"] = pd.to_datetime(dict(year=wf["year"].astype(int), month=wf["month"].astype(int), day=1))
        chart = wf.set_index("date")[["actual_kg", "ml_kg", "persist_kg"]] / 1e6
        chart.columns = ["Actual", "ML model", "Same as last month"]
        st.line_chart(chart, y_label="Million kg", color=["#1a202c", COL["ml"], "#dd6b20"])
    with tab2:
        a, b = st.columns(2)
        with a:
            pill("Error of each method (lower = better)", COL["ml"])
            fig, ax = plt.subplots(figsize=(6, 3.4))
            colors = ["#a0aec0", "#dd6b20", COL["ml"]]
            ax.barh(comp.iloc[:, 0], comp.iloc[:, 1], color=colors)
            for i, v in enumerate(comp.iloc[:, 1]):
                ax.text(v + 0.2, i, f"{v:.2f}%", va="center", fontsize=9)
            ax.set_xlim(0, 19.5); ax.set_xlabel("MAPE (%)")   # axis starts at 0 so bar lengths are honest; ax.grid(axis="x", alpha=0.3)
            fig.tight_layout(); st.pyplot(fig)
        with b:
            pill("10 independent runs (different seeds)", COL["ga"])
            r10 = runs[["seed", "ML MAPE", "same-as-last-month MAPE"]].copy()
            r10.columns = ["Run (seed)", "ML model MAPE (%)", "Same as last month MAPE (%)"]
            st.dataframe(r10.round(2), width="stretch", hide_index=True, height=300)
    with tab3:
        sc = scenarios[["scenario", "weather", "ratio", "total_leaf_kg"]].copy()
        cols = st.columns(3)
        for col, (_, r), color in zip(cols, sc.iterrows(), [COL["sim"], COL["ml"], COL["ga"]]):
            trip = "fits in one trip" if r["total_leaf_kg"] <= max_leaf_per_trip(prob) else "needs a return trip"
            col.markdown(f'<div class="kpi" style="background:{color};"><div class="v">{r["total_leaf_kg"]:,.0f} kg</div>'
                         f'<div class="l"><b>{r["scenario"]}</b> · {r["weather"]}<br>ratio {r["ratio"]:.2f} · {trip}</div></div>',
                         unsafe_allow_html=True)
        st.write("")
        st.caption("Scenarios = prediction for January 2024 + the 10th / 50th / 90th percentile of the model's errors on unseen months (80% of real months fall inside).")
        lt = leaf_table[["name", "importance_value_1to10", "low_leaf", "expected", "high_leaf"]]
        st.dataframe(lt, width="stretch", hide_index=True)
    say(["Weather is averaged over the 3 main high-grown areas (Haputale, Nuwara Eliya, Talawakelle) to match the national high-grown target.",
         "Tested fairly: walk-forward over 5 years and 10 runs; the ML beats both baselines in every run.",
         "The ML's main value is an honest prediction range: 10th / 50th / 90th percentile errors → low / expected / high leaf scenarios.",
         "On a high-leaf day the leaf exceeds one lorry load, so the ML changes the routing problem."])


# ===========================================================================
# 3. ROUTE PLANNER
# ===========================================================================
elif page.startswith("3"):
    hero("🧬 Route planner – run NSGA-II live",
         "Choose a leaf scenario, run the GA, then compare the best trade-off routes", COL["ga"])
    with st.container(border=True):
        c1, c2, c3 = st.columns([1.3, 1, 1])
        scenario = c1.selectbox("Leaf scenario", ["high_leaf", "expected", "low_leaf"],
                                format_func=lambda s: {"high_leaf": "🌧️ High leaf (good month)", "expected": "🌤️ Expected",
                                                       "low_leaf": "🌵 Low leaf (bad month)"}[s])
        seed = c2.number_input("Seed (same seed = same result)", 0, 999, 42)
        c3.markdown("<br>", unsafe_allow_html=True)
        go = c3.button("▶ Run GA", type="primary", width="stretch")
        leaf = dict(zip(leaf_table["id"], leaf_table[scenario]))
        days = load_days(scenario, str(DATA))
        st.caption(f"Total leaf **{sum(leaf.values()):,.0f} kg** · lorry limit ≈ {max_leaf_per_trip(prob):,} kg per trip · "
                   "NSGA-II: population 120 × 100 generations, order crossover, swap mutation 0.1 (12,000 evaluations)")

    key = (scenario, int(seed))
    if go:
        start = time.time()
        routes, F = run_nsga2(leaf, days, prob, seed=int(seed))
        st.session_state["ga"] = {"key": key, "routes": routes, "F": F, "secs": time.time() - start}

    res = st.session_state.get("ga")
    if not res or res["key"] != key:
        st.info("Press **▶ Run GA** to search the 3.6 million possible routes.")
    else:
        pareto = pd.DataFrame(res["F"], columns=["freshness", "km", "fuel_rs", "late_risk_%"])
        pareto["route"] = res["routes"]
        Fn = pareto[["freshness", "km", "fuel_rs", "late_risk_%"]].values
        scaled = (Fn - Fn.min(0)) / (Fn.max(0) - Fn.min(0) + 1e-9)
        picks = {"⚖️ Balanced": int(np.argmin(np.sqrt((scaled ** 2).sum(1)))),
                 "🍃 Freshest leaf": int(pareto["freshness"].idxmin()),
                 "🛣️ Shortest": int(pareto["km"].idxmin()),
                 "⛽ Cheapest fuel": int(pareto["fuel_rs"].idxmin())}
        st.success(f"Found **{len(pareto)} Pareto-optimal routes** in {res['secs']:.1f} s.")

        choice = st.radio("Show route", list(picks) + ["🚚 Nearest neighbour (no GA)"], horizontal=True)
        route = nearest_neighbour(prob) if "Nearest" in choice else pareto.loc[picks[choice], "route"]
        r = simulate_route(route, leaf, prob, keep_log=True)
        risk = late_risk(route, days, prob)
        nn = nearest_neighbour(prob)
        rn = simulate_route(nn, leaf, prob)
        risk_nn = late_risk(nn, days, prob)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("🍃 Freshness loss", f"{r['freshness_loss']:,.0f}", f"{r['freshness_loss'] - rn['freshness_loss']:+,.0f} vs NN", delta_color="inverse")
        m2.metric("🛣️ Distance", f"{r['distance_km']:.1f} km", f"{r['distance_km'] - rn['distance_km']:+.1f} vs NN", delta_color="inverse")
        m3.metric("⛽ Fuel cost", f"Rs {r['fuel_cost_rs']:,.0f}", f"{r['fuel_cost_rs'] - rn['fuel_cost_rs']:+,.0f} vs NN", delta_color="inverse")
        m4.metric("⏰ Late risk", f"{risk:.0f}%", f"{risk - risk_nn:+.0f} pts vs NN", delta_color="inverse")
        m5.metric("🏭 Back at factory", clock_text(r["arrival_min"]), f"{r['trips']} trip(s)", delta_color="off")

        tab1, tab2, tab3 = st.tabs(["🗺️ Map & timeline", "📊 Pareto front", "📋 All Pareto routes"])
        with tab1:
            a, b = st.columns([1.1, 1])
            with a:
                st.pyplot(route_map(route, leaf, f"{choice}: {route}"))
                st.caption("Numbers = visiting order · red dashed line = return to the factory to unload (lorry full).")
            with b:
                log = pd.DataFrame(r["log"])
                log["time"] = log["time"].apply(lambda m: clock_text(m) if pd.notna(m) else "")
                log = log.astype(object).where(log.notna(), "").astype(str)     # blanks instead of NaN
                st.dataframe(log, width="stretch", hide_index=True, height=480)
        with tab2:
            fig, ax = plt.subplots(figsize=(8, 4.6))
            s_ = ax.scatter(pareto["km"], pareto["freshness"], c=pareto["late_risk_%"], cmap="RdYlGn_r", s=40)
            fig.colorbar(s_, ax=ax, label="Late risk (%)")
            for name, i in picks.items():
                ax.scatter(pareto.loc[i, "km"], pareto.loc[i, "freshness"], marker="*", s=300, edgecolor="black",
                           color="gold" if name == choice else "white", zorder=3)
                ax.annotate(name[2:], (pareto.loc[i, "km"], pareto.loc[i, "freshness"]), xytext=(6, 5),
                            textcoords="offset points", fontsize=8)
            ax.set_xlabel("Distance (km)"); ax.set_ylabel("Weighted freshness loss")
            ax.set_title("Each dot = one best trade-off route (no other route beats it on all 4 objectives)", fontsize=10)
            ax.grid(alpha=0.3); fig.tight_layout()
            st.pyplot(fig)
        with tab3:
            st.dataframe(pareto.sort_values("freshness").round(1), width="stretch", hide_index=True)
    say(["Chromosome = the visiting order (a permutation of the 10 points); order crossover and swap mutation keep every route valid.",
         "NSGA-II ranks routes by Pareto dominance and keeps the front spread out with crowding distance; it checks 12,000 routes (0.33%) in about a second here.",
         "The route model returns to the factory when the next load won't fit – the dashed red line – so the weight constraint is always met.",
         "The manager chooses from the front: e.g. the balanced route beats the nearest-neighbour rule on all four objectives on a high-leaf day."])


# ===========================================================================
# 4. EVALUATION
# ===========================================================================
elif page.startswith("4"):
    from scipy import stats
    ga = load_csv("eval_ga_runs.csv")
    rnd = load_csv("eval_random_runs.csv")
    final = load_csv("eval_final_runs.csv")
    grid = load_csv("eval_grid.csv")
    robust = load_csv("eval_robustness.csv")
    true_front = load_csv("true_pareto_front.csv")
    p = stats.ttest_ind(ga["hv_ratio"], rnd["hv_ratio"], equal_var=False).pvalue

    hero("✅ Evaluation – is the GA really good?",
         "Checked against the true answer (brute force), over 10 runs, against random search and on unseen days (Lecture 5)", COL["eval"])
    kpis([(f"{len(true_front)}", "true Pareto routes (brute force of 3,628,800)", COL["data"]),
          (f"{final['hv_ratio'].mean():.3f}", "GA hypervolume ratio (1.0 = true front)", COL["ga"]),
          (f"{rnd['hv_ratio'].mean():.3f}", f"random search, same budget (p = {p:.0e})", "#718096"),
          (f"{(final['hv_ratio'] >= 0.99).mean() * 100:.0f}%", "Success Rate (hv ≥ 0.99)", COL["eval"])])

    tab1, tab2, tab3, tab4 = st.tabs(["🎯 Brute force & MBF", "🎲 GA vs random", "🔧 Tuning", "🌧️ Robustness"])
    with tab1:
        card("How", "All 3,628,800 routes were scored with the fast route model (same rules as the slow one, proven identical). "
                    "Only feasible, non-dominated routes form the true Pareto front.", COL["data"])
        best_true = true_front[["freshness", "km", "fuel_rs", "late_risk_%"]].min()
        mbf = pd.DataFrame({"true best (brute force)": best_true.values,
                            "MBF – mean best of 10 runs": final[["best_freshness", "best_km", "best_fuel_rs", "best_late_risk"]].mean().values},
                           index=["freshness", "km", "fuel_rs", "late_risk_%"])
        st.dataframe(mbf.round(2), width="stretch")
    with tab2:
        a, b = st.columns([1.2, 1])
        with a:
            fig, ax = plt.subplots(figsize=(6, 4))
            bp = ax.boxplot([ga["hv_ratio"], final["hv_ratio"], rnd["hv_ratio"]], patch_artist=True)
            for patch, c in zip(bp["boxes"], ["#90cdf4", COL["ga"], "#cbd5e0"]):
                patch.set_facecolor(c)
            ax.set_xticks([1, 2, 3], ["NSGA-II\n(first settings)", "NSGA-II\n(tuned)", "Random\nsearch"])
            ax.set_ylabel("Hypervolume ratio (1.0 = true front)"); ax.grid(alpha=0.3); fig.tight_layout()
            st.pyplot(fig)
        with b:
            card("Fair comparison", "Random search gets the <b>same 12,000 routes</b> as the GA. "
                 f"The t-test p-value is <b>{p:.1e}</b> → the difference is not luck.", COL["ga"])
    with tab3:
        a, b = st.columns([1.2, 1])
        with a:
            table = grid.pivot(index="pop_size", columns="prob_swap", values="mean_hv_ratio")
            fig, ax = plt.subplots(figsize=(6, 4))
            im = ax.imshow(table.values, cmap="Greens", vmin=table.values.min() - 0.01, vmax=1)
            for i in range(table.shape[0]):
                for j in range(table.shape[1]):
                    ax.text(j, i, f"{table.values[i, j]:.3f}", ha="center", va="center")
            ax.set_xticks(range(table.shape[1]), table.columns); ax.set_yticks(range(table.shape[0]), table.index)
            ax.set_xlabel("Swap mutation probability"); ax.set_ylabel("Population size")
            fig.colorbar(im, ax=ax); fig.tight_layout()
            st.pyplot(fig)
        with b:
            card("Grid search", "3 population sizes × 3 mutation rates, 5 runs each, <b>same 12,000-evaluation budget</b>. "
                 "Chosen: <b>population 120, swap 0.1</b> – the most consistent setting.", COL["eval"])
    with tab4:
        card("Unseen days", "The chosen routes were driven on <b>100 new random days</b> the GA never saw (different seed).", COL["sim"])
        st.dataframe(robust.round(1), width="stretch", hide_index=True)
    say(["Brute force over all 3,628,800 routes gives the true Pareto front, so the GA is checked against the real answer.",
         "Lecture 5: never trust one run – 10 independent runs, Mean Best Fitness and Success Rate.",
         "Fair comparison: random search with the same budget covers far less of the front; the t-test shows the difference is not luck.",
         "Grid search with a fixed budget chose population 120 / swap 0.1; the chosen routes stay on time on 100 unseen days, while nearest neighbour is late on 28%."])


# ===========================================================================
# 5. DATA & ASSUMPTIONS
# ===========================================================================
else:
    hero("📊 Data sources and assumptions", "Where every number comes from – real (with source) or assumed (with reason)", COL["data"])
    tab1, tab2, tab3 = st.tabs(["🗂️ Data sources", "⚙️ Parameters", "⚠️ Limitations"])
    with tab1:
        a, b = st.columns(2)
        with a:
            card("Tea production", "Forbes &amp; Walker Tea Brokers – monthly production by elevation, 2015–2023", COL["ml"])
            card("Weather", "Open-Meteo Historical Weather API – Haputale, Nuwara Eliya, Talawakelle", COL["ml"])
            card("Roads", "OpenRouteService Matrix API (HeiGIT) – lorry (driving-hgv) distances and times", COL["ga"])
        with b:
            card("Elevations &amp; locations", "Open-Meteo Elevation API · Wikipedia / Mapcarta", COL["ga"])
            card("Costs &amp; rules", "NewsFirst (diesel, 2026) · WageIndicator Sri Lanka (pay, overtime) · Sri Lanka Tea Board GI specification", COL["eval"])
    with tab2:
        params = load_csv("model_parameters.csv")
        st.dataframe(params, width="stretch", hide_index=True, height=520)
    with tab3:
        card("Limitations",
             "<ul><li>Town-level monthly leaf data is not public → national high-grown production gives the <b>pattern</b>; amounts at each point are assumptions.</li>"
             "<li>Weather explains only part of tea output (fertiliser, labour and policy also matter).</li>"
             "<li>The lorry returns to the factory only when the next stop does not fit (a simple rule).</li>"
             "<li>Maps draw straight lines between stops; distances and times come from real roads.</li></ul>", COL["sim"])
    say(["Every number in model_parameters.csv is marked REAL (with a source) or ASSUMED (with a reason).",
         "The assumed values (leaf per point, lorry weights, quality loss per block, roadside weight) are the first things to replace with real factory data.",
         "All data is public; the API key for OpenRouteService is kept in .env and never committed to GitHub."])
