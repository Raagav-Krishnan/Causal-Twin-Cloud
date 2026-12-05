"""CausalTwin Cloud — Streamlit dashboard.  Run:  streamlit run app.py
All data is SYNTHETIC (ShopSphere simulator). Recommendations are simulator-tested, not production-validated."""
import pandas as pd, streamlit as st
from config import *
from pipeline import run_all, public
from digital_twin.scenario_manager import load_scenario, SCENARIOS
from digital_twin.what_if_simulator import compare, monte_carlo
from digital_twin.structural_model import simulate, to_frame
from causal_engine.causal_graph import build_graph, propagation_path, candidate_root_causes
from optimization.recommendation import recommend
from optimization.cost_model import build_candidates
from prediction import failure_model as fm
from dashboard import charts

st.set_page_config(page_title="CausalTwin Cloud", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="Training models & running causal discovery (≈15 s, once)…")
def pipeline_cache():
    return run_all()


R = pipeline_cache()
O = R["_objects"]
G = build_graph(O["disc"])

with st.sidebar:
    st.title("🧭 CausalTwin Cloud")
    st.caption("AI that discovers why your cloud infrastructure is failing")
    scen = st.selectbox("Incident scenario", list(SCENARIOS), format_func=SCENARIOS.get)
    seed = st.number_input("Episode seed", 1, 99999, 7)
    tau = st.slider("Reliability target τ (max simulated failure share)", 0.0, 0.3, 0.05, 0.01)
    horizon = st.slider("Simulation horizon (steps ≈ minutes)", 15, 60, 40)
    st.info("⚠️ Synthetic ShopSphere data. Costs are illustrative units. Decision support only — a human must approve any real change.")

ep, df, t_detect = load_scenario(scen, int(seed))
t0 = st.sidebar.slider("Intervention start t₀", 20, ep.T - 20, t_detect)
df["predicted_failure_risk"] = fm.predict_risk(O["clf"], df)

tab_ov, tab_cg, tab_sim, tab_rec, tab_exp, tab_ev = st.tabs(
    ["Overview", "Causal Graph", "What-if Simulator", "Recommendations", "Explainability", "Evaluation"])

with tab_ov:
    now = df.loc[t0]
    c = st.columns(5)
    c[0].metric("Availability", f"{now.availability:.1f}%")
    c[1].metric("API latency", f"{now.api_latency:.0f} ms")
    c[2].metric("DB latency", f"{now.db_latency:.0f} ms")
    c[3].metric("CPU", f"{now.cpu:.0f}%")
    c[4].metric("Predicted failure risk (t+3)", f"{now.predicted_failure_risk:.0%}")
    st.plotly_chart(charts.timeseries(df, ["db_latency", "api_latency", "queue", "cpu", "memory", "availability"],
                                      "ShopSphere telemetry (SYNTHETIC) — dotted line = intervention start t₀", t0, 620), use_container_width=True)
    st.caption(f"Scenario: **{SCENARIOS[scen]}**. Simulated root cause label: `{ep.root_cause}`. "
               "The simulator knows the true cause; the app must recover it from telemetry (see Causal Graph / Evaluation).")

with tab_cg:
    root = ep.root_cause if ep.root_cause != "none" else "db_latency"
    path = propagation_path(G, root, "availability")
    st.plotly_chart(charts.causal_graph(G, path), use_container_width=True)
    st.markdown(f"**Candidate upstream drivers** (no incoming edges, ancestors of symptoms): `{candidate_root_causes(G)}`  \n"
                f"**Highlighted propagation path from `{root}`:** {' → '.join(charts.NICE[p] for p in path)}")
    st.warning("Edges are **candidate hypotheses** from time-series discovery (PCMCI) conditional on assumptions "
               "(linearity, no hidden confounders, stationarity). Green = recovered and matches simulator ground truth; "
               "grey = simulator-known but not recovered; red = discovered but not in ground truth (possible false edge).")
    st.dataframe(O["disc"].round(4), use_container_width=True, hide_index=True)

with tab_sim:
    cands = build_candidates()
    pick = st.selectbox("Intervention", [c.name for c in cands])
    cand = next(c for c in cands if c.name == pick)
    st.write(f"**Mechanism (simulated):** {cand.mechanism}  \n**Guardrail:** {cand.guardrail}  \n**Illustrative cost:** {cand.cost} CU")
    base, cf = compare(ep, cand.do, t0, horizon)
    st.plotly_chart(charts.compare_chart(base, cf, ["db_latency", "api_latency", "cpu", "availability", "risk"], t0), use_container_width=True)
    mc0, mc1 = monte_carlo(ep, None, t0, horizon), monte_carlo(ep, cand.do, t0, horizon)
    a, b, d = st.columns(3)
    a.metric("Simulated failure share", f"{mc1['fail_share']:.0%}", f"{mc1['fail_share'] - mc0['fail_share']:+.0%} vs no action", delta_color="inverse")
    b.metric("Min availability", f"{mc1['min_availability']:.1f}%", f"{mc1['min_availability'] - mc0['min_availability']:+.1f} pp")
    d.metric("Mean API latency", f"{mc1['mean_api_latency']:.0f} ms", f"{mc1['mean_api_latency'] - mc0['mean_api_latency']:+.0f} ms", delta_color="inverse")
    st.caption("do() replaces the structural equation of the chosen variable; the same exogenous noise is reused (abduction) so the curves are a true counterfactual pair. "
               "Metrics above are Monte-Carlo over fresh noise ±15% coefficient perturbation.")

with tab_rec:
    base_mc, table, expl = recommend(ep, df, t0, G, O["effect"], tau, horizon)
    if expl is None:
        st.error("No candidate satisfies the reliability target and safety/feasibility constraints. Escalate to a human operator.")
    else:
        st.success(f"✅ Recommended: **{expl['Recommended action']}**")
        for k, v in expl.items():
            st.markdown(f"**{k}:** {v}")
    st.subheader("All candidates (feasible first, cheapest first)")
    show = table[["name", "cost", "fail_share", "fail_share_p10", "fail_share_p90", "min_availability", "mean_api_latency", "feasible", "reasons"]]
    st.dataframe(show.round(3), use_container_width=True, hide_index=True)
    st.caption("Optimisation: minimise cost s.t. simulated failure share ≤ τ, safety caps, and feasibility evidence from telemetry. Failure share is a SIMULATED risk score, not a calibrated probability.")

with tab_exp:
    e = O["effect"]
    st.subheader("Effect estimate: DB latency → API latency (backdoor-adjusted)")
    st.write(f"Estimate **{e['estimate']:.3f}** ms per ms (95% CI {e['ci95'][0]:.3f}–{e['ci95'][1]:.3f}); simulator truth **{e['simulator_truth']:.3f}**; "
             f"naive unadjusted **{e['naive_unadjusted']:.3f}** (confounded by autocorrelation); placebo **{e['placebo_estimate']:.3f}** (should be ≈0); "
             f"random-subset range {e['subset_range'][0]:.3f}–{e['subset_range'][1]:.3f}; DoWhy cross-check: {e['dowhy_estimate']}")
    st.write("**Assumptions:** " + e["assumptions"])
    st.subheader("Limitations & status")
    st.markdown("- Synthetic data from a known SCM; results show internal consistency, **not** production accuracy.\n"
                "- Linear discovery (ParCorr) on a nonlinear simulator → missed and spurious edges are expected (see Evaluation).\n"
                "- Hidden confounders (e.g. the unobserved DB shock) are not modelled in the observed graph.\n"
                "- Validation status of every recommendation: **simulator-tested only**.")

with tab_ev:
    p = public(R)
    st.subheader("Failure prediction (held-out episodes)")
    st.json(p["prediction"])
    st.caption("Failure label is a near-deterministic function of lagged telemetry in the simulator, so high scores are expected and are NOT evidence of real-world performance.")
    st.subheader("Causal discovery vs ground truth")
    st.json(p["discovery"])
    st.subheader("Intervention validation (twin with *estimated* coefficients vs *true* SCM, held-out DB episodes)")
    st.json(p["intervention_validation"])
