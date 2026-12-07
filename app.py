"""CausalTwin Cloud — enterprise-style cloud operations control panel.

Run:  streamlit run app.py

All data is SYNTHETIC (ShopSphere simulator). Recommendations are simulator-tested,
not production-validated. This module is presentation-only: every model, simulation,
causal-discovery, optimisation and metric function is imported unchanged from the
existing backend modules.
"""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from config import NICE
from pipeline import run_all, public
from digital_twin.scenario_manager import load_scenario, SCENARIOS
from digital_twin.what_if_simulator import compare, monte_carlo
from causal_engine.causal_graph import build_graph, propagation_path, candidate_root_causes
from causal_engine import real_data
from optimization.recommendation import recommend
from optimization.cost_model import build_candidates
from prediction import failure_model as fm
from dashboard import charts
from dashboard import theme as T
from dashboard.causal_graph_view import build_graph_payload, format_value, node_detail
from dashboard.service_map import service_map_figure
from explainability.narrative import incident_narrative
from explainability import llm_explainer as AI
from ingestion import live_collector


def _ai_config():
    """LLM config from env or st.secrets. Placeholder values count as not configured."""
    try:
        cfg = AI.get_config(st.secrets)
    except Exception:
        cfg = AI.get_config(None)
    if cfg and ("paste-" in cfg["api_key"] or "paste-" in cfg["model"]):
        return None
    return cfg


AI_CFG = _ai_config()

# Neo-brutalist Ask-Anything console for module 07 (self-contained frontend).
_AI_CHAT_DIR = Path(__file__).resolve().parent / "components" / "ai_chat"
CTW_AI_CHAT = components.declare_component("ctw_ai_chat", path=str(_AI_CHAT_DIR))

# Neo-brutalist animated causal graph for module 02 (self-contained frontend;
# receives the backend graph/path/values unchanged via causal_graph_view).
_CAUSAL_GRAPH_DIR = Path(__file__).resolve().parent / "components" / "causal_graph"
CTW_CAUSAL_GRAPH = components.declare_component("ctw_causal_graph", path=str(_CAUSAL_GRAPH_DIR))


# ----------------------------------------------------------------------------------
# Page shell
# ----------------------------------------------------------------------------------
st.set_page_config(
    page_title="CausalTwin Cloud — Control Panel",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)
T.inject_css()

PLOT_CONFIG = {"displayModeBar": False, "responsive": True, "scrollZoom": False}

NAV = [
    ("Overview", "01", "Operations Overview",
     "Live service health, incident posture and the causal story behind the current ShopSphere incident."),
    ("Causal Graph", "02", "Causal Discovery",
     "Candidate causal hypotheses recovered from telemetry, overlaid on the simulator's known structure."),
    ("What-if Simulator", "03", "Counterfactual Simulator",
     "Test an intervention against a structural digital twin using do-operator semantics and frozen noise."),
    ("Recommendations", "04", "Intervention Recommendations",
     "Cost-aware, safety-constrained action ranking with Monte-Carlo outcome distributions."),
    ("Explainability", "05", "Explainability & Trust",
     "Effect estimation, refutation checks, assumptions and the limits of every claim shown here."),
    ("Evaluation", "06", "Model Evaluation",
     "Held-out performance for failure prediction, causal recovery and intervention validation."),
    ("Incident Report", "07", "Incident Report",
     "Plain-English summary of what is happening, the likely cause, and what to do. Generated from the computed numbers."),
    ("Real Data & Live", "08", "Real Data & Live",
     "Run anomaly detection and causal hypothesis discovery on your own telemetry — uploaded CSV or live samples from this device and network."),
]
NAV_BY_NAME = {name: (num, title, sub) for name, num, title, sub in NAV}

# One shared root-cause label per scenario. The service-map node names are the
# topology equivalents of the simulator's root-cause variables.
SERVICE_ROOT_NODE = {"db_latency": "Database", "traffic_surge": "API Gateway", "packet_loss": "Network"}


@st.cache_resource(show_spinner="Initialising control plane — training models and running causal discovery (≈15 s, once)…")
def pipeline_cache():
    return run_all()


def plot(fig, key: str | None = None):
    st.plotly_chart(fig, use_container_width=True, config=PLOT_CONFIG, key=key)


# ----------------------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------------------
def series_window(df, col, t0, n=40):
    return df[col].iloc[max(0, t0 - n):t0 + 1].tolist()


def delta_meta(cur, prev, higher_is_better=True, digits=2, unit=""):
    """Return (text, arrow direction, colour tone) for an actual data delta."""
    d = float(cur) - float(prev)
    if abs(d) < 1e-12:
        return f"{d:+.{digits}f}{unit}", "flat", "neutral"
    direction = "up" if d > 0 else "down"
    improved = (d > 0) == higher_is_better
    return f"{d:+.{digits}f}{unit}", direction, ("good" if improved else "bad")


def system_posture(now):
    risk = float(now.predicted_failure_risk)
    avail = float(now.availability)
    if risk >= 0.5 or avail < 95:
        return "Incident critical", "bad"
    if risk >= 0.2 or avail < 99 or float(now.api_latency) > 700 or float(now.db_latency) > 250:
        return "Incident active", "warn"
    return "System nominal", "good"


def severity(now):
    risk = float(now.predicted_failure_risk)
    avail = float(now.availability)
    if risk >= 0.75 or avail < 90:
        return "SEV-1"
    if risk >= 0.5 or avail < 95:
        return "SEV-2"
    if risk >= 0.2 or avail < 99 or float(now.api_latency) > 700 or float(now.db_latency) > 250:
        return "SEV-3"
    return "SEV-4"


def block_head(title: str, sub: str = "", meta: str = ""):
    meta_html = f'<div class="block-meta">{T.esc(meta)}</div>' if meta else ""
    sub_html = f'<div class="block-sub">{T.esc(sub)}</div>' if sub else ""
    st.markdown(
        f'<div class="block-head"><div><div class="block-title">{T.esc(title)}</div>{sub_html}</div>{meta_html}</div>',
        unsafe_allow_html=True,
    )


def section_header(name: str):
    num, title, sub = NAV_BY_NAME[name]
    st.markdown(
        f"""
        <div class="section-head">
          <div>
            <div class="section-eyebrow">{num} / {T.esc(name)}</div>
            <h1 class="page-title">{T.esc(title)}</h1>
            <p class="page-sub">{T.esc(sub)}</p>
          </div>
          <div class="section-meta">
            <div class="meta-line">EPISODE <span class="meta-strong">#{int(seed):05d}</span></div>
            <div class="meta-line">t₀ <span class="meta-strong">{int(t0):02d}</span> · H <span class="meta-strong">{int(horizon)}</span> · τ <span class="meta-strong">{tau:.0%}</span></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def narrative_body(markdown_text: str) -> str:
    """Render the templated narrative inside an existing panel-body, keeping its bold lead-ins."""
    paras = []
    for para in markdown_text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        para = T.esc(para)
        para = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", para)
        paras.append(
            f'<p style="margin:0 0 9px;font-size:11.5px;line-height:1.7;color:var(--ink-2)">{para}</p>'
        )
    return "".join(paras)


def new_card(key: str, title: str, icon_name: str = "activity", sub: str = "", tone: str = "neutral"):
    """A streamlit container styled with the site's existing panel rules (scoped ctw-new- prefix)."""
    box = st.container(border=True, key=key)
    with box:
        sub_html = f'<div class="panel-sub">{T.esc(sub)}</div>' if sub else ""
        st.markdown(
            f'<div class="panel-head"><div class="panel-title-wrap">'
            f'<span class="panel-icon" style="color:{T.TONES.get(tone, T.PALETTE["ink"])}">{T.icon(icon_name, 14)}</span>'
            f'<div><div class="panel-title">{T.esc(title)}</div>{sub_html}</div></div></div>',
            unsafe_allow_html=True,
        )
    return box


@st.cache_data(show_spinner=False)
def real_analysis_cache(frame: pd.DataFrame):
    return real_data.analyze(frame)


# ----------------------------------------------------------------------------------
# Global AI Ask console — one reusable component, per-module grounded context
# ----------------------------------------------------------------------------------
CHAT_IDS = {
    "Overview": "overview",
    "Causal Graph": "causal",
    "What-if Simulator": "whatif",
    "Recommendations": "recs",
    "Explainability": "explain",
    "Evaluation": "eval",
    "Incident Report": "incident",
    "Real Data & Live": "realdata",
}

CHAT_SUGGESTIONS = {
    "Overview": (
        "Why is availability dropping?",
        "What is causing the latency spike?",
        "Which metric is most concerning?",
    ),
    "Causal Graph": (
        "Why is this node connected?",
        "What does this edge represent?",
        "Which node is the root cause?",
        "How does this metric affect availability?",
        "Explain the complete propagation path.",
        "Which relationships are hypotheses?",
    ),
    "What-if Simulator": (
        "What happens if I increase CPU capacity?",
        "Which scenario performs best?",
        "Why did the failure share change?",
    ),
    "Recommendations": (
        "Why was this recommendation selected?",
        "Why did scaling compute fail?",
        "What are the risks of this action?",
    ),
    "Explainability": (
        "Explain the complete causal chain.",
        "Which relationships are hypotheses?",
        "What evidence supports this conclusion?",
    ),
    "Evaluation": (
        "How accurate are these predictions?",
        "What do the evaluation metrics mean?",
        "What are the limitations of this model?",
    ),
    "Incident Report": (
        "Why didn't scaling compute fix it?",
        "What does the causal path mean?",
        "What are the risks of this recommendation?",
    ),
    "Real Data & Live": (
        "What anomalies were found in this data?",
        "Which candidate relationships were discovered?",
        "How reliable are these candidate edges?",
    ),
}

CHAT_PLACEHOLDERS = {
    "Overview": "Ask about availability, latency, failure risk or the current incident…",
    "Causal Graph": "Ask about the graph, specific edges, the root cause or the propagation path…",
    "What-if Simulator": "Ask about this intervention, its parameters or the before/after results…",
    "Recommendations": "Ask why this action was chosen, its risks, cost or alternatives…",
    "Explainability": "Ask about the effect estimate, assumptions, evidence or uncertainty…",
    "Evaluation": "Ask about model accuracy, evaluation metrics or the limits of this evaluation…",
    "Incident Report": "Ask about database latency, API latency, availability, the causal path, simulations or the recommendation…",
    "Real Data & Live": "Ask about anomalies, candidate edges or this real-data analysis…",
}

_GLOSSARY_COMMON = {
    "synthetic_data": "Telemetry is generated by the known ShopSphere simulator, not captured from production.",
    "simulator_tested": "Results come from the digital twin/simulator, not from a live production change.",
    "human_approval": "Any real change requires a human operator's review and approval.",
    "hypothesis": "A discovered relationship is a statistical candidate, not a proven cause.",
    "failure_share": "Simulated share of Monte-Carlo runs that breach the reliability target; not a calibrated probability.",
    "availability": "Percentage of successful requests; higher is better.",
    "api_latency": "API request round-trip time in milliseconds; lower is better.",
    "db_latency": "Database response time in milliseconds; lower is better.",
    "cpu_pct": "CPU utilisation percentage; sustained high values can indicate saturation.",
    "predicted_failure_risk": "Model forecast of failure risk over the next three steps.",
    "monte_carlo": "Repeated simulation over fresh random noise to estimate outcome distributions.",
    "do_operator": "do(x) sets a variable by intervention rather than passively observing it.",
    "counterfactual": "What would have happened under an intervention, reusing the same exogenous noise.",
    "min_availability": "Worst simulated availability across Monte-Carlo runs.",
    "reliability_target": "Maximum simulated failure share allowed (τ).",
    "cost_units": "Illustrative cost units, not vendor pricing.",
}


def _chat_key(chat_id: str, suffix: str) -> str:
    return f"ctw-ai-{chat_id}-{suffix}"


def _incident_signature(extra: str = "") -> str:
    base = f"{scen}|{int(seed)}|{int(t0)}|{tau:.3f}|{int(horizon)}"
    return f"{base}|{extra}" if extra else base


def _chat_source_labels(out) -> tuple[str, str]:
    """Provider/model labels taken from the REAL backend result; never invented."""
    source = str(out.get("source") or "template")
    base_url = str((AI_CFG or {}).get("base_url") or "")
    model = ""
    match = re.search(r"\((.*?)\)", source)
    if match:
        model = match.group(1)
    haystack = f"{source} {base_url}".lower()
    if "gemini" in haystack or "generativelanguage" in haystack:
        provider = "GEMINI"
    elif "groq" in haystack:
        provider = "GROQ"
    elif "openrouter" in haystack:
        provider = "OPENROUTER"
    elif "ollama" in haystack:
        provider = "OLLAMA"
    elif source.lower().startswith("ai"):
        provider = "AI"
    else:
        provider = "TEMPLATE"
    return provider, model


def _chat_status(out) -> str:
    if out.get("error"):
        return "AI UNAVAILABLE / FALLBACK"
    if str(out.get("source") or "").lower().startswith("ai"):
        return "RESPONSE GENERATED"
    return "TEMPLATE FALLBACK"


def _base_facts(module_name: str) -> dict:
    num, title, _ = NAV_BY_NAME[module_name]
    return {
        "active_module": f"{num} / {title}",
        "module_focus": title,
        "data_is": "synthetic ShopSphere simulation; no production data",
        "scenario": SCENARIOS[scen],
        "episode_seed": int(seed),
        "episode_length_steps": int(ep.T),
        "minute_t0": int(t0),
        "simulation_horizon_minutes": int(horizon),
        "reliability_target_max_failure_share_pct": round(100 * tau),
        "incident_posture": status_text,
        "incident_severity": severity(now),
        "simulated_root_cause_label": NICE.get(ROOT, ROOT),
        "validation_status": "simulator-tested only; human approval required",
        "costs_are": "illustrative cost units, not vendor pricing",
        "causal_edges_are": "candidate statistical hypotheses, not proven causes",
    }


def _metric_facts(row) -> dict:
    return {
        "availability_pct": round(float(row.availability), 2),
        "api_latency_ms": round(float(row.api_latency)),
        "db_latency_ms": round(float(row.db_latency)),
        "cpu_pct": round(float(row.cpu), 1),
        "predicted_failure_risk_pct": round(100 * float(row.predicted_failure_risk), 1),
    }


def _mc_facts(mc) -> dict:
    return {
        "failure_share_pct": round(100 * float(mc["fail_share"])),
        "min_availability_pct": round(float(mc["min_availability"]), 1),
        "mean_api_latency_ms": round(float(mc["mean_api_latency"])),
    }


def _rec_fact(expl, table):
    if expl is None:
        return None
    match = table[table["name"] == expl["Recommended action"]]
    if match.empty:
        return None
    best = match.iloc[0]
    return {
        "action": str(best["name"]),
        "cost_units": round(float(best["cost"]), 1),
        "projected_failure_share_pct": round(100 * float(best["fail_share"])),
        "failure_share_p10_pct": round(100 * float(best["fail_share_p10"])),
        "failure_share_p90_pct": round(100 * float(best["fail_share_p90"])),
        "minimum_availability_pct": round(float(best["min_availability"]), 1),
        "mean_api_latency_ms": round(float(best["mean_api_latency"])),
        "feasible": bool(best["feasible"]),
        "why": expl.get("Why"),
        "estimated_effect": expl.get("Estimated effect"),
        "constraints_checked": expl.get("Constraints checked"),
        "uncertainty": expl.get("Uncertainty"),
        "validation_status": expl.get("Validation status"),
    }


def _candidate_facts(table) -> list[dict]:
    rows = []
    for _, r in table.head(20).iterrows():
        reason = r["reasons"]
        if not isinstance(reason, str) or not reason.strip():
            reason = None
        rows.append({
            "action": str(r["name"]),
            "family": str(r.get("family", "")),
            "cost_units": round(float(r["cost"]), 1),
            "projected_failure_share_pct": round(100 * float(r["fail_share"])),
            "minimum_availability_pct": round(float(r["min_availability"]), 1),
            "mean_api_latency_ms": round(float(r["mean_api_latency"])),
            "feasible": bool(r["feasible"]),
            "reason_if_rejected": reason,
        })
    return rows


def _fallback_summary(facts: dict) -> str:
    """A truthful, computed fallback used only when the AI provider is unavailable."""
    module = facts.get("active_module", "this module")
    bits = [f"Computed summary for {module}."]
    if facts.get("incident_posture"):
        bits.append(f"Incident posture: {facts['incident_posture']} ({facts.get('incident_severity', 'n/a')}).")
    cm = facts.get("current_metrics")
    if isinstance(cm, dict) and cm:
        bits.append(
            f"At t₀ = {facts.get('minute_t0')}: availability {cm.get('availability_pct')}%, "
            f"API latency {cm.get('api_latency_ms')} ms, DB latency {cm.get('db_latency_ms')} ms, "
            f"CPU {cm.get('cpu_pct')}%, predicted failure risk {cm.get('predicted_failure_risk_pct')}%."
        )
    chain = facts.get("likely_cause_chain") or facts.get("recovered_path_from_root_to_availability")
    if chain:
        bits.append("Recovered path: " + " → ".join(chain) + ".")
    rec = facts.get("recommended_action")
    if isinstance(rec, dict) and rec:
        bits.append(
            f"Recommended action: {rec.get('action')} at {rec.get('cost_units')} illustrative cost units; "
            f"projected failure share {rec.get('projected_failure_share_pct')}%, minimum availability "
            f"{rec.get('minimum_availability_pct')}%."
        )
    sel_node = facts.get("selected_node")
    if isinstance(sel_node, dict) and sel_node:
        bits.append(
            f"Selected node: {sel_node.get('label')} = {sel_node.get('value_text')}{sel_node.get('unit', '')} "
            f"({sel_node.get('metric_status')}); upstream: {', '.join(sel_node.get('upstream_labels') or []) or 'none'}; "
            f"downstream: {', '.join(sel_node.get('downstream_labels') or []) or 'none'}."
        )
    sel = facts.get("selected_intervention")
    if isinstance(sel, dict) and sel:
        base = facts.get("baseline_no_action") or {}
        cf = facts.get("counterfactual_with_intervention") or {}
        bits.append(
            f"Selected intervention: {sel.get('name')} (cost {sel.get('cost_units')} CU). "
            f"Failure share {base.get('failure_share_pct')}% → {cf.get('failure_share_pct')}%; "
            f"minimum availability {base.get('min_availability_pct')}% → {cf.get('min_availability_pct')}%."
        )
    eff = facts.get("effect_estimate")
    if isinstance(eff, dict) and eff:
        bits.append(
            f"Adjusted DB→API effect: {eff.get('estimate_ms_per_ms')} ms/ms "
            f"(95% CI {eff.get('ci95_low')}–{eff.get('ci95_high')}); simulator truth "
            f"{eff.get('simulator_truth_ms_per_ms')} ms/ms."
        )
    pred = facts.get("failure_prediction")
    if isinstance(pred, dict) and pred:
        bits.append(
            f"Failure prediction: precision {pred.get('precision')}, recall {pred.get('recall')}, "
            f"F1 {pred.get('f1')}, ROC AUC {pred.get('roc_auc')} on {pred.get('test_rows')} held-out rows."
        )
    bits.append("All data is synthetic and simulator-tested only; recommendations need human approval.")
    return " ".join(bits)


def overview_ai_facts(prev, path, rec_table, expl) -> dict:
    facts = _base_facts("Overview")
    facts.update({
        "module_focus": "current system health, incident posture and what each live metric means",
        "current_metrics": _metric_facts(now),
        "five_minutes_ago_metrics": _metric_facts(prev),
        "change_vs_5m_ago": {
            "availability_pp": round(float(now.availability) - float(prev.availability), 2),
            "api_latency_ms": round(float(now.api_latency) - float(prev.api_latency)),
            "db_latency_ms": round(float(now.db_latency) - float(prev.db_latency)),
            "cpu_pp": round(float(now.cpu) - float(prev.cpu), 1),
            "predicted_failure_risk_pp": round(
                100 * (float(now.predicted_failure_risk) - float(prev.predicted_failure_risk)), 1
            ),
        },
        "warning_thresholds": {
            "availability_target_pct": 99,
            "availability_warning_pct": 95,
            "api_latency_warning_ms": 700,
            "db_latency_warning_ms": 250,
            "predicted_failure_risk_warning_pct": 20,
            "predicted_failure_risk_critical_pct": 50,
        },
        "detected_at_step": int(t_detect),
        "intervention_start_step": int(t0),
        "likely_cause_chain": [NICE.get(p, p) for p in path],
        "candidate_upstream_drivers": [NICE.get(c, c) for c in candidate_root_causes(G)],
        "recommended_action": _rec_fact(expl, rec_table),
        "concept_glossary": {
            **_GLOSSARY_COMMON,
            "incident_posture": "A status band derived from availability, predicted failure risk, API latency and DB latency.",
            "severity": "A SEV band derived from availability and predicted failure risk thresholds.",
        },
    })
    return facts


def causal_ai_facts(path, disc, d, selected_detail=None) -> dict:
    facts = _base_facts("Causal Graph")
    graph_edges = []
    for a, b, attrs in G.edges(data=True):
        strength = attrs.get("strength")
        graph_edges.append({
            "source": NICE.get(a, a),
            "target": NICE.get(b, b),
            "status": attrs.get("status"),
            "lag_steps": int(attrs["lag"]) if attrs.get("lag") is not None else None,
            "strength": round(float(strength), 3) if strength is not None else None,
        })
    facts.update({
        "module_focus": "what the causal graph represents, edge relationships, upstream/downstream dependencies, the propagation path and which edges are hypotheses",
        "recovered_path_from_root_to_availability": [NICE.get(p, p) for p in path],
        "candidate_upstream_drivers": [NICE.get(c, c) for c in candidate_root_causes(G)],
        "graph_recovery_metrics": {
            "true_positives": int(d["tp"]),
            "false_positives": int(d["fp"]),
            "false_negatives": int(d["fn"]),
            "precision": round(float(d["precision"]), 3),
            "recall": round(float(d["recall"]), 3),
            "f1": round(float(d["f1"]), 3),
            "shd": int(d["shd"]),
            "method": str(d.get("method")),
            "total_edges": int(len(disc)),
        },
        "graph_edges": graph_edges[:30],
        "false_edges_vs_simulator_truth": [f"{a} → {b}" for a, b in (d.get("false_edges") or [])],
        "missed_edges_vs_simulator_truth": [f"{a} → {b}" for a, b in (d.get("missed_edges") or [])],
        "concept_glossary": {
            **_GLOSSARY_COMMON,
            "causal_graph": "Nodes are telemetry variables; directed edges are lagged candidate influences.",
            "upstream": "A variable earlier in a causal path that can influence later variables.",
            "downstream": "A variable later in a causal path that is influenced by earlier variables.",
            "lag_steps": "How many time steps earlier the source variable precedes the target variable.",
            "propagation_path": "The recovered route from the root-cause variable to availability.",
            "precision": "Of the recovered edges, the share that match the simulator's ground truth.",
            "recall": "Of the simulator's ground-truth edges, the share recovered.",
            "f1": "Harmonic mean of precision and recall.",
            "shd": "Structural Hamming distance: false positives plus false negatives.",
            "q_value": "FDR-corrected significance for a discovered edge hypothesis.",
        },
    })
    # Actual current values for every graph node (from the t0 row only).
    node_values = {}
    for n in G.nodes:
        try:
            if n in now.index:
                txt, unit = format_value(n, float(now.loc[n]))
                node_values[NICE.get(n, n)] = f"{txt}{unit}"
        except Exception:
            continue
    facts["current_node_values_at_t0"] = node_values
    facts["current_metrics"] = _metric_facts(now)
    if isinstance(selected_detail, dict) and selected_detail:
        # Grounded selected-node context: the AI must answer about THIS node,
        # its actual neighbours/values and the evidence behind each edge.
        facts["selected_node"] = selected_detail
        facts["selected_node_instruction"] = (
            "The user has selected a node in the graph (see selected_node). Answer about that node first, "
            "using its actual current value, upstream/downstream edges, lag, status and evidence. "
            "Do not present hypothesised edges as proven causes."
        )
    return facts


def whatif_ai_facts(cand, mc0, mc1, rec_table, expl) -> dict:
    facts = _base_facts("What-if Simulator")
    do_values = {
        k: round(float(v), 3)
        for k, v in cand.do.items()
        if isinstance(v, (int, float)) and not callable(v)
    }
    facts.update({
        "module_focus": "how the simulator works, what the selected intervention and parameters do, and the baseline vs counterfactual outcome",
        "parameters": {
            "intervention_start_step": int(t0),
            "horizon_steps": int(horizon),
            "reliability_target_pct": round(100 * tau),
        },
        "selected_intervention": {
            "name": cand.name,
            "family": cand.family,
            "mechanism": cand.mechanism,
            "guardrail": cand.guardrail,
            "do_values": do_values,
            "cost_units": round(float(cand.cost), 1),
        },
        "baseline_no_action": _mc_facts(mc0),
        "counterfactual_with_intervention": _mc_facts(mc1),
        "change": {
            "failure_share_pp": round(
                100 * (float(mc1["fail_share"]) - float(mc0["fail_share"])), 1
            ),
            "min_availability_pp": round(
                float(mc1["min_availability"]) - float(mc0["min_availability"]), 1
            ),
            "mean_api_latency_ms": round(
                float(mc1["mean_api_latency"]) - float(mc0["mean_api_latency"])
            ),
        },
        "all_candidate_outcomes_from_optimiser": _candidate_facts(rec_table),
        "recommended_action": _rec_fact(expl, rec_table),
        "concept_glossary": {
            **_GLOSSARY_COMMON,
            "what_if": "The module applies do(intervention) in the structural twin and compares the counterfactual with no action.",
            "same_noise": "The abducted exogenous noise is reused so the curves form a true counterfactual pair.",
            "coefficient_perturbation": "Monte-Carlo metrics use fresh noise and ±15% perturbation of key coefficients.",
        },
    })
    return facts


def recommendations_ai_facts(base_mc, table, expl) -> dict:
    facts = _base_facts("Recommendations")
    facts.update({
        "module_focus": "why the recommendation was generated, its expected benefit, cost, alternatives, risks and the need for human approval",
        "baseline_no_action": _mc_facts(base_mc),
        "recommended_action": _rec_fact(expl, table),
        "all_candidate_outcomes": _candidate_facts(table),
        "no_feasible_action": expl is None,
        "human_approval_required": True,
        "why_human_approval": "The ranking is decision support from a synthetic simulator and is not production-validated.",
        "concept_glossary": {
            **_GLOSSARY_COMMON,
            "feasible": "An action that passes the reliability target, safety caps and telemetry-evidence checks.",
            "cost_units": "Illustrative cost units used to rank actions; not vendor pricing.",
            "p10_p90": "The 10th to 90th percentile simulated failure-share band.",
            "cheapest_feasible": "The lowest-cost action that satisfies every constraint.",
        },
    })
    return facts


def explainability_ai_facts(e, path, rec_table, expl) -> dict:
    dowhy = e.get("dowhy_estimate")
    facts = _base_facts("Explainability")
    facts.update({
        "module_focus": "the causal effect estimate, identification assumptions, refutation checks, uncertainty and why the recommendation was selected",
        "effect_estimate": {
            "estimate_ms_per_ms": round(float(e["estimate"]), 3),
            "ci95_low": round(float(e["ci95"][0]), 3),
            "ci95_high": round(float(e["ci95"][1]), 3),
            "simulator_truth_ms_per_ms": round(float(e["simulator_truth"]), 3),
            "naive_unadjusted_ms_per_ms": round(float(e["naive_unadjusted"]), 3),
            "placebo_estimate_ms_per_ms": round(float(e["placebo_estimate"]), 3),
            "dowhy_cross_check_ms_per_ms": round(float(dowhy), 3) if dowhy is not None else None,
            "random_subset_range_low": round(float(e["subset_range"][0]), 3),
            "random_subset_range_high": round(float(e["subset_range"][1]), 3),
            "absolute_error_vs_truth": round(float(e["abs_error"]), 4),
            "assumptions": e.get("assumptions"),
        },
        "estimand": "Effect of DB latency at t−1 on API latency at t, backdoor-adjusted for API latency(t−1) and packet loss(t−1).",
        "causal_chain": [NICE.get(p, p) for p in path],
        "recommended_action": _rec_fact(expl, rec_table),
        "limitations": [
            "Synthetic data from a known SCM; results show internal consistency, not production accuracy.",
            "Linear discovery on a nonlinear simulator means missed and spurious edges are expected.",
            "Hidden confounders such as the unobserved DB shock are not modelled in the observed graph.",
            "Every recommendation is simulator-tested only.",
        ],
        "concept_glossary": {
            **_GLOSSARY_COMMON,
            "effect_estimate": "Estimated change in API latency (ms) per 1 ms change in DB latency.",
            "confidence_interval": "A 95% interval for the estimated effect under the stated assumptions.",
            "naive_unadjusted": "The confounded estimate without backdoor adjustment.",
            "placebo": "A refutation test using a permuted treatment; it should be near zero.",
            "backdoor_adjustment": "Adjusting for observed common causes to identify the effect.",
            "refutation": "A sensitivity/placebo check that probes whether the estimate is fragile.",
            "assumption": "A condition required for the causal estimate to be interpreted as causal.",
        },
    })
    return facts


def evaluation_ai_facts(p) -> dict:
    pred, disc, iv = p["prediction"], p["discovery"], p["intervention_validation"]
    facts = _base_facts("Evaluation")
    facts.update({
        "module_focus": "failure-prediction accuracy, causal-discovery recovery, intervention-validation results and the limits of the evaluation",
        "failure_prediction": {
            "precision": round(float(pred["precision"]), 3),
            "recall": round(float(pred["recall"]), 3),
            "f1": round(float(pred["f1"]), 3),
            "roc_auc": round(float(pred["roc_auc"]), 3),
            "test_rows": int(pred["n_test"]),
            "positive_rate_pct": round(100 * float(pred["positive_rate"]), 1),
            "model": "Random Forest predicting failure at t+3",
        },
        "causal_discovery": {
            "true_positives": int(disc["tp"]),
            "false_positives": int(disc["fp"]),
            "false_negatives": int(disc["fn"]),
            "precision": round(float(disc["precision"]), 3),
            "recall": round(float(disc["recall"]), 3),
            "f1": round(float(disc["f1"]), 3),
            "shd": int(disc["shd"]),
            "method": disc.get("method"),
            "false_edges": [f"{a} → {b}" for a, b in (disc.get("false_edges") or [])],
            "missed_edges": [f"{a} → {b}" for a, b in (disc.get("missed_edges") or [])],
        },
        "intervention_validation": {
            "heldout_db_episodes": int(iv["n_heldout_db_episodes"]),
            "mean_relative_error_api_latency_pct": (
                round(100 * float(iv["mean_rel_error_api_latency"]), 1)
                if iv.get("mean_rel_error_api_latency") is not None else None
            ),
            "recommendation_success_rate_pct": (
                round(100 * float(iv["recommendation_success_rate"]), 1)
                if iv.get("recommendation_success_rate") is not None else None
            ),
        },
        "anomaly_flag_rate_on_incident_test_pct": round(
            100 * float(p["anomaly_detector_flag_rate_on_incident_test"]), 1
        ),
        "caveats": [
            "Failure labels are a near-deterministic function of lagged telemetry in the simulator, so high scores are expected and are not real-world evidence.",
            "Intervention validation uses only a handful of held-out DB episodes.",
        ],
        "concept_glossary": {
            **_GLOSSARY_COMMON,
            "precision": "Of the predicted failures, the share that were actual failures.",
            "recall": "Of the actual failures, the share the model predicted.",
            "f1": "Harmonic mean of precision and recall.",
            "roc_auc": "Ranking quality: the chance a positive case scores above a negative case.",
            "held_out": "Rows or episodes not used to train the model.",
            "shd": "Structural Hamming distance: false positives plus false negatives.",
            "true_positive": "A ground-truth edge that was recovered.",
            "false_positive": "A recovered edge not present in the simulator ground truth.",
            "false_negative": "A ground-truth edge that was missed.",
        },
    })
    return facts


def _reset_ai_chat(chat_id: str, signature: str) -> None:
    st.session_state[_chat_key(chat_id, "sig")] = signature
    st.session_state[_chat_key(chat_id, "messages")] = []
    st.session_state[_chat_key(chat_id, "chat-rev")] = int(
        st.session_state.get(_chat_key(chat_id, "chat-rev"), 0)
    ) + 1
    st.session_state[_chat_key(chat_id, "draft")] = ""
    st.session_state[_chat_key(chat_id, "draft-rev")] = int(
        st.session_state.get(_chat_key(chat_id, "draft-rev"), 0)
    ) + 1
    st.session_state[_chat_key(chat_id, "last-nonce")] = None
    st.session_state.pop(_chat_key(chat_id, "animate-id"), None)


def render_ai_chat(module_name: str, facts: dict, signature: str, fallback_text: str = "") -> None:
    """Render the interactive Ask-Anything console for the active module.

    The component is identical everywhere; only the grounded facts, suggested
    questions and session-state namespace change. Backend calls stay in AI.explain.
    """
    chat_id = CHAT_IDS[module_name]

    def k(suffix: str) -> str:
        return _chat_key(chat_id, suffix)

    if st.session_state.get(k("sig")) != signature:
        _reset_ai_chat(chat_id, signature)

    messages = st.session_state.get(k("messages"), [])
    animate_id = st.session_state.pop(k("animate-id"), None)
    num, title, _ = NAV_BY_NAME[module_name]

    payload = CTW_AI_CHAT(
        messages=messages,
        chat_rev=int(st.session_state.get(k("chat-rev"), 0)),
        draft=st.session_state.get(k("draft"), ""),
        draft_rev=int(st.session_state.get(k("draft-rev"), 0)),
        configured=bool(AI_CFG),
        suggestions=list(CHAT_SUGGESTIONS.get(module_name, ())),
        module_label=f"{num} · {title.upper()}",
        context_line=(
            f"CONTEXT · EPISODE #{int(seed):05d} · t₀ {int(t0):02d} · "
            f"H {int(horizon)} · τ {tau:.0%}"
        ),
        placeholder=CHAT_PLACEHOLDERS.get(module_name, "Ask about this module…"),
        animate_id=animate_id,
        key=f"ctw-ai-console-{chat_id}",
    )

    if not isinstance(payload, dict):
        return
    nonce = payload.get("nonce")
    if nonce is None or nonce == st.session_state.get(k("last-nonce")):
        return
    st.session_state[k("last-nonce")] = nonce

    question = str(payload.get("text") or "").strip()
    if not question:
        return

    # Replay real user turns and real AI replies, but never a fallback/template turn.
    history = [
        {"role": m["role"], "content": m["text"]}
        for m in messages
        if m.get("role") in ("user", "assistant")
        and m.get("text")
        and (
            m.get("role") == "user"
            or str(m.get("status") or "") == "RESPONSE GENERATED"
        )
    ][-6:]

    task = (
        f"Active module: {num} / {title}. Focus on this module's facts. "
        f"Do not mix in information from other modules unless the user explicitly asks for a comparison. "
        f"User question: {question}"
    )
    fallback = fallback_text or _fallback_summary(facts)

    try:
        out = AI.explain(
            facts, AI_CFG, question=task,
            fallback_text=fallback,
            history=history,
        )
    except Exception as exc:  # last-resort guard: the page must never crash
        out = dict(
            text=fallback, source="template", unsupported_numbers=[],
            error=f"AI unavailable ({type(exc).__name__}); showing the computed summary",
        )

    user_no = sum(1 for m in messages if m.get("role") == "user") + 1
    provider, model = _chat_source_labels(out)
    seq = int(st.session_state.get(k("msg-seq"), 0)) + 1
    st.session_state[k("msg-seq")] = seq
    assistant_id = f"{chat_id}-ai-{seq}"

    st.session_state[k("messages")] = (messages + [
        {"id": f"{chat_id}-u-{seq}", "role": "user", "text": question, "q_no": user_no},
        {
            "id": assistant_id,
            "role": "assistant",
            "text": out["text"],
            "source": str(out.get("source") or "template"),
            "source_label": provider,
            "model_label": model,
            "status": _chat_status(out),
            "error": out["error"],
            "unsupported": list(out["unsupported_numbers"]),
        },
    ])[-40:]
    st.session_state[k("chat-rev")] = int(st.session_state.get(k("chat-rev"), 0)) + 1
    st.session_state[k("draft")] = ""
    st.session_state[k("draft-rev")] = int(st.session_state.get(k("draft-rev"), 0)) + 1
    st.session_state[k("animate-id")] = assistant_id
    st.rerun()


# ----------------------------------------------------------------------------------
# Real-time simulation clock — advances the EXISTING t0 slider through the
# already-simulated episode dataframe (no fabricated data, no new engine).
# A 1s fragment checks the playing flag; when playing it increments the
# t0 widget state by one step and reruns the app so KPIs, charts and the
# causal graph all re-render from the same live row.
# ----------------------------------------------------------------------------------
_SIM_TRANSPORT_CSS = """
<style>
.st-key-ctw-sim-transport{
  border:3px solid var(--ink) !important; background:#efefef !important; border-radius:0 !important;
  box-shadow:5px 5px 0 var(--ink) !important; padding:9px 12px 11px !important; margin-bottom:2px;
}
.st-key-ctw-sim-transport [data-testid="stButton"] > button{
  border:2.5px solid var(--ink) !important; border-radius:0 !important; background:#fff !important;
  color:var(--ink) !important; box-shadow:4px 4px 0 var(--ink) !important;
  font-family:var(--mono) !important; font-size:10px !important; font-weight:700 !important;
  letter-spacing:.1em !important; text-transform:uppercase !important; min-height:34px !important;
}
.st-key-ctw-sim-transport [data-testid="stButton"] > button:hover:not(:disabled){
  background:var(--red) !important; color:#fff !important;
  transform:translate(-1px,-1px) !important; box-shadow:5px 5px 0 var(--ink) !important;
}
.st-key-ctw-sim-transport [data-testid="stButton"] > button:active:not(:disabled){
  transform:translate(2px,2px) !important; box-shadow:1px 1px 0 var(--ink) !important;
}
.st-key-ctw-sim-transport [data-testid="stButton"] > button:disabled{ opacity:.45 !important; box-shadow:4px 4px 0 #8a8a8a !important; }
.sim-transport-head{
  display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap;
  font-family:var(--mono); font-size:9px; font-weight:700; letter-spacing:.12em; text-transform:uppercase; margin-bottom:7px;
}
.sim-transport-head .sim-state{ background:var(--red); color:#fff; border:2px solid var(--ink); padding:2px 7px; }
.sim-bar{ height:10px; border:2.5px solid var(--ink); background:#fff; margin-bottom:10px; }
.sim-bar-fill{ height:100%; background:var(--red); }
</style>
"""


@st.fragment(run_every=1)
def _sim_clock_tick():
    # Always render one element: a fragment with no elements does not get
    # its run_every timer registered by the frontend.
    st.caption(
        "Simulation clock: RUNNING — t₀ advances every second. "
        "Drag the slider or press PAUSE in the transport strip to take control."
        if st.session_state.get("ctw-sim-playing")
        else "Simulation clock: paused — press PLAY in the transport strip to run in real time."
    )
    if not st.session_state.get("ctw-sim-playing"):
        return
    # This body also executes inline during every full app run. Without a
    # guard, its rerun(scope="app") would hot-loop app reruns back to back.
    # Advance at most once per real second.
    _now = time.time()
    if _now - float(st.session_state.get("ctw-sim-last-tick", 0.0)) < 0.9:
        return
    st.session_state["ctw-sim-last-tick"] = _now
    cur = st.session_state.get("ctw-sim-t0")
    if cur is None:
        return
    t_min = int(st.session_state.get("ctw-sim-t-min", 20))
    t_max = int(st.session_state.get("ctw-sim-t-max", 100))
    nxt = int(cur) + 1
    # Streamlit forbids modifying an already-instantiated widget key, so the
    # tick writes a pending value that the main script applies to the t0
    # slider BEFORE the slider is created on the rerun below.
    st.session_state["ctw-sim-t0-next"] = t_min if nxt > t_max else nxt
    st.rerun(scope="app")


# Transport actions as on_click callbacks: they run BEFORE the script body,
# so a clock tick that aborts/re-runs the body cannot swallow the click.
def _sim_on_play():
    st.session_state["ctw-sim-playing"] = True


def _sim_on_pause():
    st.session_state["ctw-sim-playing"] = False


def _sim_on_restart():
    st.session_state["ctw-sim-t0-next"] = int(st.session_state.get("ctw-sim-t-detect", 42))
    st.session_state["ctw-sim-playing"] = True


def _sim_on_reset():
    st.session_state["ctw-sim-t0-next"] = int(st.session_state.get("ctw-sim-t-detect", 42))
    st.session_state["ctw-sim-playing"] = False


def _render_sim_transport():
    """Play/pause/restart/reset for the live simulation clock (existing t0)."""
    st.markdown(_SIM_TRANSPORT_CSS, unsafe_allow_html=True)
    playing = bool(st.session_state.get("ctw-sim-playing"))
    t_min = int(st.session_state.get("ctw-sim-t-min", 20))
    t_max = int(st.session_state.get("ctw-sim-t-max", 100))
    pct = 0.0 if t_max <= t_min else max(0.0, min(1.0, (int(t0) - t_min) / (t_max - t_min)))
    status = "Running" if playing else "Paused"
    with st.container(key="ctw-sim-transport"):
        st.markdown(
            f'<div class="sim-transport-head"><span>Simulation Clock · t = {int(t0)} / {t_max}</span>'
            f'<span class="sim-state">{status}</span></div>'
            f'<div class="sim-bar"><div class="sim-bar-fill" style="width:{pct:.1%}"></div></div>',
            unsafe_allow_html=True,
        )
        c_play, c_pause, c_restart, c_reset = st.columns(4)
        c_play.button("▶ Play", key="sim-play", use_container_width=True, disabled=playing, on_click=_sim_on_play)
        c_pause.button("❚❚ Pause", key="sim-pause", use_container_width=True, disabled=not playing, on_click=_sim_on_pause)
        c_restart.button("↺ Restart", key="sim-restart", use_container_width=True, on_click=_sim_on_restart)
        c_reset.button("Reset", key="sim-reset", use_container_width=True, on_click=_sim_on_reset)


# ----------------------------------------------------------------------------------
# Sidebar — numbered module navigation + incident parameters
# ----------------------------------------------------------------------------------
if "section" not in st.session_state:
    st.session_state.section = NAV[0][0]
if "ctw-sim-playing" not in st.session_state:
    # Starts paused at t_detect; PLAY in the transport strip starts the clock.
    st.session_state["ctw-sim-playing"] = False

with st.sidebar:
    st.markdown(
        f"""
        <div class="brand">
          <div class="brand-mark">{T.icon("layers", 20)}</div>
          <div>
            <div class="brand-name">CAUSALTWIN <span>CLOUD</span></div>
            <div class="brand-sub">Control Panel · v2.0</div>
          </div>
        </div>
        <div class="brand-accent"><span>Production Simulation · Synthetic</span></div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="nav-label">Module Index</div>', unsafe_allow_html=True)
    for name, num, _title, _sub in NAV:
        active = st.session_state.section == name
        if st.button(
            f"{num}  ·  {name}",
            key=f"nav_{name}",
            use_container_width=True,
            type="primary" if active else "secondary",
        ):
            st.session_state.section = name
            st.rerun()

    st.markdown('<div class="side-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="nav-label">Incident Parameters</div>', unsafe_allow_html=True)
    scen = st.selectbox("Incident scenario", list(SCENARIOS), format_func=SCENARIOS.get)
    seed = st.number_input("Episode seed", 1, 99999, 7)
    tau = st.slider("Reliability target τ (max simulated failure share)", 0.0, 0.3, 0.05, 0.01)
    horizon = st.slider("Simulation horizon (steps ≈ minutes)", 15, 60, 40)

# Load the scenario before the t₀ control (its bounds depend on the episode length).
ep, df, t_detect = load_scenario(scen, int(seed))

with st.sidebar:
    _sim_t_min, _sim_t_max = 20, ep.T - 20
    st.session_state["ctw-sim-t-min"] = _sim_t_min
    st.session_state["ctw-sim-t-max"] = _sim_t_max
    st.session_state["ctw-sim-t-detect"] = int(t_detect)
    # Apply a pending tick/restart value BEFORE the slider widget is created.
    _sim_pending = st.session_state.get("ctw-sim-t0-next")
    if _sim_pending is not None:
        st.session_state["ctw-sim-t0"] = max(_sim_t_min, min(_sim_t_max, int(_sim_pending)))
        st.session_state["ctw-sim-t0-next"] = None
    _sim_cur = st.session_state.get("ctw-sim-t0")
    if _sim_cur is not None and not (_sim_t_min <= int(_sim_cur) <= _sim_t_max):
        st.session_state["ctw-sim-t0"] = max(_sim_t_min, min(_sim_t_max, int(t_detect)))
        _sim_cur = st.session_state["ctw-sim-t0"]
    t0 = st.slider("Intervention start t₀", _sim_t_min, _sim_t_max,
                   int(_sim_cur) if _sim_cur is not None else int(t_detect), key="ctw-sim-t0")
    _sim_clock_tick()
    st.markdown(
        T.note(
            "<strong>Synthetic environment.</strong> ShopSphere telemetry is generated by a known structural simulator. "
            "Costs are illustrative units. Recommendations are decision support only — a human must approve any real change.",
            tone="warn",
            icon_name="alert",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div style="padding:10px 4px 0;font-family:var(--mono);font-size:9px;letter-spacing:.08em;'
        'color:var(--faint);text-transform:uppercase">CausalTwin Cloud · ShopSphere / prod-sim</div>',
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------------------
# Backend outputs (unchanged) + derived display context
# ----------------------------------------------------------------------------------
R = pipeline_cache()
O = R["_objects"]
G = build_graph(O["disc"])
df["predicted_failure_risk"] = fm.predict_risk(O["clf"], df)

now = df.loc[t0]
section = st.session_state.section
status_text, status_tone = system_posture(now)

# Single shared root cause for this scenario: used by Overview, Causal Graph and
# Incident Report, and mapped to the equivalent service-map node.
ROOT = ep.root_cause if ep.root_cause != "none" else "db_latency"
ROOT_SERVICE_NODE = SERVICE_ROOT_NODE.get(ep.scenario, "Database")


# ----------------------------------------------------------------------------------
# Top bar
# ----------------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="topbar">
      <div class="topbar-left">
        <div class="topbar-live">Live</div>
        <div class="topbar-title">CAUSALTWIN <span>CLOUD</span></div>
        <div class="topbar-sub">ShopSphere / Production Simulation</div>
      </div>
      <div class="topbar-right">
        <span class="tb-item">Synthetic Data</span>
        <span class="tb-item tb-status {status_tone}"><span class="dot"></span>{T.esc(status_text)}</span>
        <span class="tb-item">EP {int(seed):05d}</span>
        <span class="tb-item">t₀ {int(t0):02d}</span>
        <span class="tb-item">τ {tau:.0%}</span>
        <span class="tb-item">H {int(horizon)}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
section_header(section)
_render_sim_transport()


# ==================================================================================
# 01 — OVERVIEW
# ==================================================================================
def render_overview():
    risk = float(now.predicted_failure_risk)
    avail = float(now.availability)
    api = float(now.api_latency)
    db = float(now.db_latency)
    cpu = float(now.cpu)

    prev_idx = max(0, t0 - 5)
    prev = df.loc[prev_idx]

    d_avail = delta_meta(avail, prev.availability, True, 2, " pp")
    d_api = delta_meta(api, prev.api_latency, False, 0, " ms")
    d_db = delta_meta(db, prev.db_latency, False, 0, " ms")
    d_cpu = delta_meta(cpu, prev.cpu, False, 1, " pp")
    d_risk = delta_meta(risk * 100, float(prev.predicted_failure_risk) * 100, False, 1, " pp")

    cards = [
        T.kpi_card("Availability", f"{avail:.2f}", "%", *d_avail,
                   tone=T.tone_for(avail, 99, 95), icon_name="shield",
                   spark_values=series_window(df, "availability", t0), footnote="5m trend"),
        T.kpi_card("API latency", f"{api:.0f}", "ms", *d_api,
                   tone=T.tone_for(api, 250, 700, reverse=True), icon_name="activity",
                   spark_values=series_window(df, "api_latency", t0), footnote="5m trend"),
        T.kpi_card("DB latency", f"{db:.0f}", "ms", *d_db,
                   tone=T.tone_for(db, 80, 200, reverse=True), icon_name="database",
                   spark_values=series_window(df, "db_latency", t0), footnote="5m trend"),
        T.kpi_card("Predicted failure risk", f"{risk * 100:.1f}", "%", *d_risk,
                   tone=T.tone_for(risk, 0.15, 0.5, reverse=True), icon_name="alert",
                   spark_values=series_window(df, "predicted_failure_risk", t0), footnote="t+3 forecast"),
    ]
    st.markdown(T.kpi_grid(cards, cols=4), unsafe_allow_html=True)

    avail_tone = T.tone_for(avail, 99, 95)
    health_body = f"""
        <div class="health-wrap">
          <div class="health-ring" style="--pct:{max(0.0, min(100.0, avail)):.2f};--tone:{T.TONES[avail_tone]}">
            <span class="health-val">{avail:.1f}<small>%</small></span>
          </div>
          <div class="health-copy">
            Availability is <b>{avail:.2f}%</b> at the intervention point.<br>
            Failure risk is <b>{risk:.0%}</b> over the next 3 steps.<br>
            CPU utilisation is <b>{cpu:.1f}%</b> ({d_cpu[0]} vs 5m ago).<br>
            Incident posture: <b>{T.esc(status_text)}</b>.
          </div>
        </div>
        <div style="height:13px"></div>
        {T.kv_rows([
            ("Incident state", f"{T.esc(status_text)} · {severity(now)}"),
            ("Scenario", SCENARIOS[scen]),
            ("Detected at", f"t = {int(t_detect)}"),
            ("Intervention t₀", f"t = {int(t0)}"),
            ("Episode length", f"{int(ep.T)} steps"),
        ])}
    """
    health_panel = T.panel(
        "System Health & Incident", health_body, icon_name="shield",
        right=T.chip(status_text, avail_tone), tone=avail_tone,
    )

    root = ROOT
    path = propagation_path(G, root, "availability")
    candidates = candidate_root_causes(G)
    path_html = ' <span style="color:var(--faint)">→</span> '.join(
        T.chip(NICE.get(p, p), "accent") for p in path
    ) if path else T.chip("No path recovered", "warn")
    candidate_html = " ".join(T.chip(NICE.get(c, c), "neutral") for c in candidates) or T.chip("None", "neutral")
    root_body = f"""
        <div style="font-size:8.5px;letter-spacing:.16em;text-transform:uppercase;color:var(--faint);margin-bottom:2px">
          Simulator ground truth
        </div>
        <div style="font-size:20px;font-weight:700;color:var(--ink);letter-spacing:-.01em;margin-bottom:13px">
          {T.esc(NICE.get(root, root))}
        </div>
        <div style="font-size:8.5px;letter-spacing:.16em;text-transform:uppercase;color:var(--faint);margin-bottom:6px">
          Recovered propagation path
        </div>
        <div style="line-height:2.15;margin-bottom:11px">{path_html}</div>
        <div style="font-size:8.5px;letter-spacing:.16em;text-transform:uppercase;color:var(--faint);margin-bottom:5px">
          Candidate upstream drivers
        </div>
        <div>{candidate_html}</div>
    """
    root_panel = T.panel(
        "Root Cause Summary", root_body, icon_name="route",
        right=T.chip(f"{len(path)} hops" if path else "unresolved", "accent" if path else "warn"),
        tone="accent",
    )

    base_mc, rec_table, expl = recommend(ep, df, t0, G, O["effect"], tau, horizon)
    if expl is None:
        rec_body = T.note(
            "No candidate satisfies the reliability target and safety/feasibility constraints. "
            "Escalate to a human operator.", tone="bad", icon_name="alert"
        )
        rec_panel = T.panel("Recommended Action", rec_body, icon_name="target", tone="bad",
                            right=T.chip("No feasible action", "bad"))
    else:
        best = rec_table[rec_table["name"] == expl["Recommended action"]].iloc[0]
        rec_body = f"""
            <div style="font-size:14.5px;font-weight:700;color:var(--ink);line-height:1.35;margin-bottom:9px">
              {T.esc(expl["Recommended action"])}
            </div>
            <div style="margin-bottom:11px">
              {T.chip("Simulator-tested", "warn", "beaker")}
              {T.chip(f"{float(best['cost']):.1f} CU", "neutral", "gauge")}
            </div>
            {T.bar_row("Projected failure share", float(best["fail_share"]), 1.0, f"{float(best['fail_share']):.0%}", "good" if float(best["fail_share"]) <= tau else "bad")}
            {T.bar_row("Minimum availability", float(best["min_availability"]), 100.0, f"{float(best['min_availability']):.1f}%", "good")}
            {T.kv_rows([
                ("Mean API latency", f"{float(best['mean_api_latency']):.0f} ms"),
                ("Reliability target", f"≤ {tau:.0%} simulated failure share"),
            ])}
        """
        rec_panel = T.panel(
            "Recommended Action", rec_body, icon_name="target", tone="good",
            right=T.chip("Human approval", "warn", "alert"),
        )

    st.markdown(T.panel_grid([health_panel, root_panel, rec_panel], 240), unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="chart-head">
          <div>
            <div class="block-title">Service Map</div>
            <div class="block-sub">ShopSphere topology · state at t₀</div>
          </div>
          <div class="chart-meta">t₀ = {int(t0)} · synthetic</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    map_layout = {k: v for k, v in charts._base_layout(420).items() if k != "height"}
    map_layout["font"] = {**map_layout["font"], "family": charts.MONO}
    plot(
        service_map_figure(
            df.loc[t0],
            root=ROOT_SERVICE_NODE,
            layout=map_layout,
            colors=dict(
                healthy=T.PALETTE["ink"],
                degraded=T.PALETTE["amber"],
                critical=T.PALETTE["red"],
                neutral=T.PALETTE["faint"],
                line=charts.AXIS,
                ring_root=T.PALETTE["amber"],
                ring_default=T.PALETTE["ink"],
            ),
        ),
        key="overview_service_map",
    )
    st.caption(
        "Black = healthy, amber = degraded, red = critical; ring = simulated root cause. "
        "Auth / Product / Inventory / Payment colours are inferred from the database they depend on."
    )

    st.markdown(
        f"""
        <div class="chart-head">
          <div>
            <div class="block-title">Telemetry Stream</div>
            <div class="block-sub">ShopSphere service and resource signals · dotted line = intervention start t₀</div>
          </div>
          <div class="chart-meta">t = 0 … {int(ep.T) - 1} · synthetic</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    plot(
        charts.timeseries(
            df,
            ["db_latency", "api_latency", "queue", "cpu", "memory", "availability"],
            "ShopSphere telemetry (SYNTHETIC)",
            t0,
            560,
        ),
        key="overview_ts",
    )
    st.caption(
        f"Scenario: **{SCENARIOS[scen]}**. Simulated root-cause label: `{ep.root_cause}`. "
        "The simulator knows the true cause; the app must recover it from telemetry (see Causal Graph / Evaluation)."
    )

    # ---- Global AI assistant: Operations Overview context ----
    facts = overview_ai_facts(prev, path, rec_table, expl)
    render_ai_chat("Overview", facts, _incident_signature(), _fallback_summary(facts))


# ==================================================================================
# 02 — CAUSAL GRAPH
# ==================================================================================
_CAUSAL_CSS = """
<style>
.st-key-ctw-causal-nodepick{
  border:3px solid var(--ink) !important; background:#efefef !important; border-radius:0 !important;
  box-shadow:5px 5px 0 var(--ink) !important; padding:10px 12px 4px !important;
}
.st-key-ctw-causal-suggest [data-testid="stButton"] > button{
  border:2.5px solid var(--ink) !important; border-radius:0 !important; background:#fff !important;
  color:var(--ink) !important; box-shadow:4px 4px 0 var(--ink) !important;
  font-family:var(--mono) !important; font-size:9.5px !important; font-weight:700 !important;
  letter-spacing:.06em !important; text-transform:uppercase !important; min-height:38px !important;
}
.st-key-ctw-causal-suggest [data-testid="stButton"] > button:hover{
  background:var(--red) !important; color:#fff !important;
  transform:translate(-1px,-1px) !important; box-shadow:6px 6px 0 var(--ink) !important;
}
.st-key-ctw-causal-suggest [data-testid="stButton"] > button:active{
  transform:translate(2px,2px) !important; box-shadow:1px 1px 0 var(--ink) !important;
}
.cg-exp-lab{ font-family:var(--mono); font-size:8.5px; font-weight:700; letter-spacing:.14em; text-transform:uppercase; color:var(--muted); margin:11px 0 4px; }
.cg-exp-lab:first-child{ margin-top:0; }
.cg-exp-val{ font-family:var(--mono); font-size:12px; font-weight:700; color:var(--ink); line-height:1.45; }
.cg-exp-list{ margin:0; padding-left:16px; }
.cg-exp-list li{ font-size:10.5px; line-height:1.6; color:var(--ink-2); margin:0 0 4px; }
.cg-exp-list li b{ color:var(--ink); }
.cg-exp-role{ font-size:11px; line-height:1.65; color:var(--ink-2); }
.cg-exp-empty{ font-family:var(--mono); font-size:10px; color:var(--muted); }
.cg-suggest-title{ font-family:var(--mono); font-size:9px; font-weight:700; letter-spacing:.14em; text-transform:uppercase; margin:4px 0 8px; }
</style>
"""


def _sync_causal_node_from_widget():
    """selectbox on_change: the widget becomes the canonical selected node."""
    picked = st.session_state.get("ctw-causal-node-select")
    if picked:
        st.session_state["ctw-causal-selected"] = picked


def _edge_short(status) -> str:
    s = str(status or "")
    if s == "discovered + simulator-known":
        return "discovered + simulator-known"
    if "not in ground truth" in s:
        return "discovered hypothesis only"
    return "simulator-known"


def render_causal_graph():
    st.markdown(_CAUSAL_CSS, unsafe_allow_html=True)
    disc = O["disc"]
    d = R["discovery"]
    root = ROOT
    path = propagation_path(G, root, "availability")
    candidates = candidate_root_causes(G)

    # Presentation payload only: same G, same path, same t0 values -- no new
    # causal computation. Layout layers are derived from the actual G.
    payload = build_graph_payload(G, now, path, root, candidates)
    node_ids = [n["id"] for n in payload["nodes"]]
    label_by_id = {n["id"]: n["label"] for n in payload["nodes"]}

    sel_key = "ctw-causal-selected"
    if st.session_state.get(sel_key) not in node_ids:
        st.session_state[sel_key] = path[0] if path else (root if root in node_ids else (node_ids[0] if node_ids else None))
    selected_id = st.session_state.get(sel_key)

    stats = [
        T.stat_card("Precision", f"{float(d['precision']):.3f}", "recovered edges", "good", "target", mono=True),
        T.stat_card("Recall", f"{float(d['recall']):.3f}", "of ground truth", "warn", "activity", mono=True),
        T.stat_card("F1 score", f"{float(d['f1']):.3f}", "harmonic mean", "good", "gauge", mono=True),
        T.stat_card("SHD", f"{int(d['shd'])}", "structural distance", "warn", "layers", mono=True),
        T.stat_card("Edges discovered", f"{len(disc)}", "cross-variable lags", "accent", "route", mono=True),
    ]
    st.markdown(T.stat_grid(stats, 150), unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="chart-head">
          <div>
            <div class="block-title">Causal Hypothesis Graph</div>
            <div class="block-sub">Neo-Brutalist causal console · red pulse = recovered propagation path · click any node for its explanation</div>
          </div>
          <div class="chart-meta">{T.esc(str(d.get('method', 'discovery')))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    graph_payload = CTW_CAUSAL_GRAPH(
        nodes=payload["nodes"],
        edges=payload["edges"],
        path=payload["path"],
        root=root,
        selected_id=selected_id,
        world=payload["world"],
        structure_signature=payload["structure_signature"],
        data_signature=payload["data_signature"],
        key="ctw-causal-graph-console",
    )
    if isinstance(graph_payload, dict):
        nonce = graph_payload.get("nonce")
        if nonce is not None and nonce != st.session_state.get("ctw-causal-graph-last-nonce"):
            st.session_state["ctw-causal-graph-last-nonce"] = nonce
            picked = graph_payload.get("selected_id")
            if picked in node_ids and picked != selected_id:
                st.session_state[sel_key] = picked
                st.rerun()

    # Accessible mirror of graph selection (keyboard / touch / small screens).
    widget_key = "ctw-causal-node-select"
    if st.session_state.get(widget_key) != selected_id:
        st.session_state[widget_key] = selected_id
    with st.container(key="ctw-causal-nodepick"):
        st.selectbox(
            "Selected node — or click a node in the graph above",
            node_ids,
            format_func=lambda n: label_by_id.get(n, n),
            key=widget_key,
            on_change=_sync_causal_node_from_widget,
        )
        st.caption(
            "Controls inside the graph: PLAY PROPAGATION animates the recovered root → Availability path from the "
            "actual graph edges; drag to pan, Ctrl+scroll/pinch or ± to zoom, FIT shows the whole layout, RESET VIEW restores the readable starting view."
        )
    selected_id = st.session_state.get(sel_key, selected_id)
    detail = node_detail(G, selected_id, now, path, root, candidates, disc) if selected_id in node_ids else None

    path_html = ' <span style="color:var(--faint)">→</span> '.join(
        T.chip(NICE.get(p, p), "accent") for p in path
    ) if path else T.chip("No path recovered", "warn")
    candidate_html = " ".join(T.chip(NICE.get(c, c), "neutral") for c in candidates) or T.chip("None", "neutral")

    # ---- Causal explanation panel for the selected node (actual G + t0 row) ----
    if detail is not None:
        def _edge_list(items, neighbour_key, neighbour_label_key):
            if not items:
                return '<div class="cg-exp-empty">None in the current graph</div>'
            lis = []
            for e in items:
                lag_txt = f" · lag {e['lag']}" if e.get("lag") is not None else ""
                lis.append(
                    f"<li><b>{T.esc(e[neighbour_label_key])}</b>{T.esc(lag_txt)} · "
                    f"{T.esc(_edge_short(e.get('status')))}</li>"
                )
            return '<ul class="cg-exp-list">' + "".join(lis) + "</ul>"

        status_tone = {"CRITICAL": "bad", "WARNING": "warn", "NORMAL": "good"}.get(detail["metric_status"], "neutral")
        evidence_html = (
            '<ul class="cg-exp-list">' + "".join(f"<li>{T.esc(ev)}</li>" for ev in detail["evidence"]) + "</ul>"
            if detail["evidence"] else '<div class="cg-exp-empty">No edge evidence for this node in the current graph</div>'
        )
        explain_body = (
            f'<div class="cg-exp-lab">Selected Node</div>'
            f'<div class="cg-exp-val">{T.esc(detail["label"])} <span style="color:var(--muted);font-size:10px">({T.esc(detail["id"])})</span></div>'
            f'<div class="cg-exp-lab">Current Value</div>'
            f'<div class="cg-exp-val">{T.esc(detail["value_text"])}{T.esc(detail["unit"])}</div>'
            f'<div class="cg-exp-lab">Node Status</div>'
            f'<div>{T.chip(detail["metric_status"], status_tone)}'
            + "".join(T.chip(r, "accent") for r in detail["roles"]) + "</div>"
            f'<div class="cg-exp-lab">Upstream Factors</div>{_edge_list(detail["upstream"], "source", "source_label")}'
            f'<div class="cg-exp-lab">Downstream Effects</div>{_edge_list(detail["downstream"], "target", "target_label")}'
            f'<div class="cg-exp-lab">Causal Role</div>'
            f'<div class="cg-exp-role">{T.esc(detail["causal_role"])}</div>'
            f'<div class="cg-exp-lab">Available Evidence</div>{evidence_html}'
        )
        explain_panel = T.panel(
            "Causal Explanation — Selected Node",
            explain_body,
            icon_name="route", tone=status_tone,
            right=T.chip(detail["metric_status"], status_tone),
        )
    else:
        explain_panel = T.panel(
            "Causal Explanation — Selected Node",
            '<div class="cg-exp-empty">Select a node in the graph to see its value, neighbours and evidence.</div>',
            icon_name="route", tone="neutral",
        )

    path_body = (
        f'<div style="line-height:2.2">{path_html}</div>'
        f'<div style="height:9px"></div>'
        f'<div style="font-size:10.5px;color:var(--muted);line-height:1.6">'
        f'Highlighted route from <b>{T.esc(NICE.get(root, root))}</b> to <b>Availability</b>. '
        f'Edges are candidate hypotheses, not verified causal truth.</div>'
        f'<div class="cg-exp-lab">Candidate Upstream Drivers</div>'
        f'<div>{candidate_html}</div>'
        f'<div style="height:9px"></div>'
        f'<div style="font-size:10.5px;color:var(--muted);line-height:1.6">'
        f'Observed variables with no incoming edges that are ancestors of the symptoms. '
        f'These are candidates for the next investigation step.</div>'
    )
    path_panel = T.panel(
        "Recovered Propagation Path",
        path_body,
        icon_name="target", tone="accent",
        right=T.chip(f"{len(path)} hops" if path else "unresolved", "accent" if path else "warn"),
    )
    st.markdown(T.panel_grid([explain_panel, path_panel], 320), unsafe_allow_html=True)

    # ---- Suggested AI questions: load into the AI input, never auto-send ----
    if detail is not None:
        _up = detail["upstream_labels"]
        _down = detail["downstream_labels"]
        _lab = detail["label"]
        _neighbour = _down[0] if _down else (_up[0] if _up else "the rest of the graph")
        _edge_q = (
            f"What does the edge from {_up[0]} to {_lab} represent?"
            if _up else (f"What does the edge from {_lab} to {_down[0]} represent?" if _down else "What does this edge represent?")
        )
        ai_questions = [
            f"Why is {_lab} connected to {_neighbour}?",
            _edge_q,
            "Which node is the root cause?",
            f"How does {_lab} affect Availability?",
            "Explain the complete propagation path.",
            "Which relationships in this graph are hypotheses?",
        ]
        st.markdown(
            '<div class="cg-suggest-title">Ask AI about this node — click to load into the AI input below (not sent automatically)</div>',
            unsafe_allow_html=True,
        )
        with st.container(key="ctw-causal-suggest"):
            for _row_start in range(0, len(ai_questions), 3):
                _cols = st.columns(3)
                for _off, _q in enumerate(ai_questions[_row_start:_row_start + 3]):
                    if _cols[_off].button(_q, key=f"ctw-causal-ai-q-{_row_start + _off}", use_container_width=True):
                        _ck = CHAT_IDS["Causal Graph"]
                        st.session_state[_chat_key(_ck, "draft")] = _q
                        st.session_state[_chat_key(_ck, "draft-rev")] = int(st.session_state.get(_chat_key(_ck, "draft-rev"), 0)) + 1

    st.markdown(
        T.note(
            "<strong>Read the graph carefully.</strong> Edges are candidate hypotheses from time-series discovery "
            "(PCMCI where available, lagged-VAR fallback) conditional on linearity, no hidden confounders and stationarity. "
            "<span style='color:var(--good)'>Black</span> = recovered and matches simulator ground truth; "
            "<span style='color:var(--faint)'>grey</span> = simulator-known but not recovered; "
            "<span style='color:var(--bad)'>red dashed</span> = discovered but not in ground truth (possible false edge); "
            "the moving red pulse overlays only the recovered root → Availability path.",
            tone="warn",
        ),
        unsafe_allow_html=True,
    )

    block_head("Discovered Edge Hypotheses", "Rows are lagged, directed candidate edges with FDR-corrected q-values.", f"{len(disc)} edges")
    st.dataframe(
        disc.round(4),
        use_container_width=True,
        hide_index=True,
        column_config={
            "source": st.column_config.TextColumn("Source", width="medium"),
            "target": st.column_config.TextColumn("Target", width="medium"),
            "lag": st.column_config.NumberColumn("Lag", format="%d", width="small"),
            "strength": st.column_config.NumberColumn("Strength", format="%.4f"),
            "q_value": st.column_config.NumberColumn("q-value", format="%.2e"),
            "method": st.column_config.TextColumn("Method", width="large"),
            "status": st.column_config.TextColumn("Status", width="medium"),
        },
    )

    # ---- Global AI assistant: Causal Graph context (incl. selected node) ----
    facts = causal_ai_facts(path, disc, d, selected_detail=detail)
    render_ai_chat("Causal Graph", facts, _incident_signature(), _fallback_summary(facts))


# ==================================================================================
# 03 — WHAT-IF SIMULATOR
# ==================================================================================
def render_what_if():
    cands = build_candidates()
    pick = st.selectbox("Intervention", [c.name for c in cands])
    cand = next(c for c in cands if c.name == pick)

    info = [
        T.panel(
            "Mechanism (simulated)",
            f'<div style="font-size:11.5px;line-height:1.65;color:var(--ink-2)">{T.esc(cand.mechanism)}</div>',
            icon_name="beaker", tone="accent",
        ),
        T.panel(
            "Guardrail",
            f'<div style="font-size:11.5px;line-height:1.65;color:var(--ink-2)">{T.esc(cand.guardrail)}</div>',
            icon_name="shield", tone="warn",
        ),
        T.panel(
            "Illustrative Cost",
            f'<div style="font-family:var(--mono);font-size:25px;font-weight:600;color:var(--ink)">{float(cand.cost):.1f}'
            f'<span style="font-size:11px;color:var(--muted);margin-left:5px">CU</span></div>'
            f'<div style="font-size:10px;color:var(--faint);margin-top:4px">NOT vendor pricing</div>',
            icon_name="gauge", tone="neutral",
        ),
    ]
    st.markdown(T.panel_grid(info, 260), unsafe_allow_html=True)

    base, cf = compare(ep, cand.do, t0, horizon)
    st.markdown(
        f"""
        <div class="chart-head">
          <div>
            <div class="block-title">Counterfactual Response</div>
            <div class="block-sub">Baseline vs do(intervention) · same exogenous noise reused (abduction) from t₀</div>
          </div>
          <div class="chart-meta">H = {int(horizon)} steps</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    plot(charts.compare_chart(base, cf, ["db_latency", "api_latency", "cpu", "availability", "risk"], t0), key="whatif_compare")

    mc0, mc1 = monte_carlo(ep, None, t0, horizon), monte_carlo(ep, cand.do, t0, horizon)

    fail_chg = float(mc1["fail_share"]) - float(mc0["fail_share"])
    avail_chg = float(mc1["min_availability"]) - float(mc0["min_availability"])
    api_chg = float(mc1["mean_api_latency"]) - float(mc0["mean_api_latency"])

    cards = [
        T.kpi_card(
            "Simulated failure share", f"{float(mc1['fail_share']):.0%}", "",
            f"{fail_chg:+.0%} vs no action", "down" if fail_chg < 0 else "up",
            delta_tone="good" if fail_chg < 0 else "bad",
            tone=T.tone_for(float(mc1["fail_share"]), 0.05, 0.2, reverse=True),
            icon_name="alert", footnote="Monte-Carlo",
        ),
        T.kpi_card(
            "Minimum availability", f"{float(mc1['min_availability']):.1f}", "%",
            f"{avail_chg:+.1f} pp", "up" if avail_chg > 0 else "down",
            delta_tone="good" if avail_chg > 0 else "bad",
            tone=T.tone_for(float(mc1["min_availability"]), 99, 95),
            icon_name="shield", footnote="Monte-Carlo",
        ),
        T.kpi_card(
            "Mean API latency", f"{float(mc1['mean_api_latency']):.0f}", "ms",
            f"{api_chg:+.0f} ms", "down" if api_chg < 0 else "up",
            delta_tone="good" if api_chg < 0 else "bad",
            tone=T.tone_for(float(mc1["mean_api_latency"]), 250, 700, reverse=True),
            icon_name="activity", footnote="Monte-Carlo",
        ),
    ]
    st.markdown(T.kpi_grid(cards), unsafe_allow_html=True)

    st.caption(
        "do() replaces the structural equation of the chosen variable; the same exogenous noise is reused "
        "(abduction) so the curves are a true counterfactual pair. Metrics above are Monte-Carlo over fresh "
        "noise ±15% coefficient perturbation."
    )

    # ---- Global AI assistant: What-if Simulator context ----
    _, rec_table, rec_expl = recommend(ep, df, t0, G, O["effect"], tau, horizon)
    facts = whatif_ai_facts(cand, mc0, mc1, rec_table, rec_expl)
    render_ai_chat(
        "What-if Simulator", facts,
        _incident_signature(f"intervention={pick}"),
        _fallback_summary(facts),
    )


# ==================================================================================
# 04 — RECOMMENDATIONS
# ==================================================================================
def render_recommendations():
    base_mc, table, expl = recommend(ep, df, t0, G, O["effect"], tau, horizon)

    if expl is None:
        st.markdown(
            T.note(
                "<strong>No feasible action.</strong> No candidate satisfies the reliability target and "
                "safety/feasibility constraints. Escalate to a human operator.",
                tone="bad", icon_name="alert",
            ),
            unsafe_allow_html=True,
        )
        facts = recommendations_ai_facts(base_mc, table, expl)
        render_ai_chat("Recommendations", facts, _incident_signature(), _fallback_summary(facts))
        return

    best = table[table["name"] == expl["Recommended action"]].iloc[0]
    banner = T.panel(
        "Recommended Intervention",
        f"""
        <div style="font-size:21px;font-weight:800;color:var(--ink);letter-spacing:-.01em;line-height:1.25;margin-bottom:9px">
          {T.esc(expl["Recommended action"])}
        </div>
        <div>
          {T.chip("Simulator-tested only", "warn", "beaker")}
          {T.chip(f"{float(best['cost']):.1f} CU illustrative", "neutral", "gauge")}
          {T.chip(f"Fail share ≤ {tau:.0%}", "good", "check")}
          {T.chip("Human approval required", "warn", "alert")}
        </div>
        """,
        icon_name="target", tone="good",
        right=T.chip("Cheapest feasible", "good", "check"),
    )
    st.markdown(T.panel_grid([banner], 320), unsafe_allow_html=True)

    cards = [
        T.kpi_card("Projected failure share", f"{float(best['fail_share']):.0%}", "",
                   f"p10–p90 {float(best['fail_share_p10']):.0%}–{float(best['fail_share_p90']):.0%}",
                   "flat", delta_tone="neutral",
                   tone=T.tone_for(float(best["fail_share"]), tau, 0.2, reverse=True),
                   icon_name="alert", footnote="simulated"),
        T.kpi_card("Minimum availability", f"{float(best['min_availability']):.1f}", "%",
                   f"{float(best['min_availability']) - float(base_mc['min_availability']):+.1f} pp",
                   "up" if float(best["min_availability"]) >= float(base_mc["min_availability"]) else "down",
                   delta_tone="good" if float(best["min_availability"]) >= float(base_mc["min_availability"]) else "bad",
                   tone=T.tone_for(float(best["min_availability"]), 99, 95),
                   icon_name="shield", footnote="vs baseline"),
        T.kpi_card("Mean API latency", f"{float(best['mean_api_latency']):.0f}", "ms",
                   f"{float(best['mean_api_latency']) - float(base_mc['mean_api_latency']):+.0f} ms",
                   "down" if float(best["mean_api_latency"]) <= float(base_mc["mean_api_latency"]) else "up",
                   delta_tone="good" if float(best["mean_api_latency"]) <= float(base_mc["mean_api_latency"]) else "bad",
                   tone=T.tone_for(float(best["mean_api_latency"]), 250, 700, reverse=True),
                   icon_name="activity", footnote="vs baseline"),
        T.kpi_card("Illustrative cost", f"{float(best['cost']):.1f}", "CU",
                   "NOT vendor pricing", "flat", delta_tone="neutral",
                   tone="accent", icon_name="gauge", footnote="cost units"),
    ]
    st.markdown(T.kpi_grid(cards), unsafe_allow_html=True)

    block_head("Decision Record", "Every field is produced by the existing explanation template from simulator evidence.")
    detail_panels = [
        T.panel("Why", f'<div style="font-size:11px;line-height:1.7;color:var(--ink-2)">{T.esc(expl["Why"])}</div>', icon_name="route", tone="accent"),
        T.panel("Estimated effect", f'<div style="font-size:11px;line-height:1.7;color:var(--ink-2)">{T.esc(expl["Estimated effect"])}</div>', icon_name="activity", tone="good"),
        T.panel("Estimated cost / effort", f'<div style="font-size:11px;line-height:1.7;color:var(--ink-2)">{T.esc(expl["Estimated cost/effort"])}</div>', icon_name="gauge", tone="neutral"),
        T.panel("Constraints checked", f'<div style="font-size:11px;line-height:1.7;color:var(--ink-2)">{T.esc(expl["Constraints checked"])}</div>', icon_name="shield", tone="warn"),
        T.panel("Uncertainty", f'<div style="font-size:11px;line-height:1.7;color:var(--ink-2)">{T.esc(expl["Uncertainty"])}</div>', icon_name="beaker", tone="warn"),
        T.panel("Validation status", f'<div style="font-size:11px;line-height:1.7;color:var(--ink-2)">{T.esc(expl["Validation status"])}</div>', icon_name="alert", tone="bad"),
    ]
    st.markdown(T.panel_grid(detail_panels, 280), unsafe_allow_html=True)

    block_head("All Candidates", "Feasible first, then cheapest; infeasible rows are retained for audit.", f"{int(table['feasible'].sum())} / {len(table)} feasible")
    show = table[["name", "cost", "fail_share", "fail_share_p10", "fail_share_p90", "min_availability", "mean_api_latency", "feasible", "reasons"]]
    st.dataframe(
        show.round(3),
        use_container_width=True,
        hide_index=True,
        column_config={
            "name": st.column_config.TextColumn("Candidate", width="large"),
            "cost": st.column_config.NumberColumn("Cost (CU)", format="%.2f"),
            "fail_share": st.column_config.NumberColumn("Fail share", format="%.3f"),
            "fail_share_p10": st.column_config.NumberColumn("P10", format="%.3f"),
            "fail_share_p90": st.column_config.NumberColumn("P90", format="%.3f"),
            "min_availability": st.column_config.NumberColumn("Min avail. (%)", format="%.2f"),
            "mean_api_latency": st.column_config.NumberColumn("Mean API (ms)", format="%.1f"),
            "feasible": st.column_config.CheckboxColumn("Feasible"),
            "reasons": st.column_config.TextColumn("Constraints", width="large"),
        },
    )
    st.caption(
        "Optimisation: minimise cost s.t. simulated failure share ≤ τ, safety caps, and feasibility evidence from telemetry. "
        "Failure share is a SIMULATED risk score, not a calibrated probability."
    )

    # ---- Global AI assistant: Recommendations context ----
    facts = recommendations_ai_facts(base_mc, table, expl)
    render_ai_chat("Recommendations", facts, _incident_signature(), _fallback_summary(facts))


# ==================================================================================
# 05 — EXPLAINABILITY
# ==================================================================================
def render_explainability():
    e = O["effect"]
    dowhy = e.get("dowhy_estimate")
    cards = [
        T.stat_card("Effect estimate", f"{float(e['estimate']):.3f}", "ms per ms", "good", "target", mono=True),
        T.stat_card("95% CI", f"{float(e['ci95'][0]):.3f}–{float(e['ci95'][1]):.3f}", "confidence interval", "neutral", "gauge", mono=True),
        T.stat_card("Simulator truth", f"{float(e['simulator_truth']):.3f}", "known SCM effect", "good", "check", mono=True),
        T.stat_card("Naive unadjusted", f"{float(e['naive_unadjusted']):.3f}", "confounded", "warn", "alert", mono=True),
        T.stat_card("Placebo", f"{float(e['placebo_estimate']):.3f}", "≈ 0 expected", "good", "beaker", mono=True),
        T.stat_card("DoWhy cross-check", f"{float(dowhy):.3f}" if dowhy is not None else "n/a",
                    "optional library" if dowhy is not None else "not installed", "neutral", "layers", mono=True),
    ]
    st.markdown(T.stat_grid(cards, 160), unsafe_allow_html=True)

    max_val = max(float(e["estimate"]), float(e["naive_unadjusted"]), float(e["simulator_truth"]), 0.01)
    evidence_body = (
        T.bar_row("Backdoor-adjusted estimate", float(e["estimate"]), max_val * 1.08, f"{float(e['estimate']):.3f} ms/ms", "good")
        + T.bar_row("Simulator truth", float(e["simulator_truth"]), max_val * 1.08, f"{float(e['simulator_truth']):.3f} ms/ms", "accent")
        + T.bar_row("Naive unadjusted", float(e["naive_unadjusted"]), max_val * 1.08, f"{float(e['naive_unadjusted']):.3f} ms/ms", "bad")
        + T.bar_row("Placebo (permuted treatment)", float(e["placebo_estimate"]), max_val * 1.08, f"{float(e['placebo_estimate']):.3f} ms/ms", "warn")
        + f'<div style="height:8px"></div>'
        + T.kv_rows([
            ("Random-subset range", f"{float(e['subset_range'][0]):.3f}–{float(e['subset_range'][1]):.3f}"),
            ("Absolute error vs truth", f"{float(e['abs_error']):.4f} ms/ms"),
        ])
    )
    assumptions_body = (
        f'<div style="font-size:11.5px;line-height:1.7;color:var(--ink-2)">{T.esc(e["assumptions"])}</div>'
        f'<div style="height:11px"></div>'
        + T.note(
            "Estimand: effect of DB latency at t−1 on API latency at t, backdoor-adjusted for API latency(t−1) "
            "and packet loss(t−1).",
            tone="accent", icon_name="route",
        )
    )
    limitations_body = (
        "<ul style='margin:0;padding-left:16px;color:var(--ink-2);font-size:11px;line-height:1.8'>"
        "<li>Synthetic data from a known SCM; results show internal consistency, <b>not</b> production accuracy.</li>"
        "<li>Linear discovery (ParCorr) on a nonlinear simulator → missed and spurious edges are expected.</li>"
        "<li>Hidden confounders (e.g. the unobserved DB shock) are not modelled in the observed graph.</li>"
        "<li>Validation status of every recommendation: <b>simulator-tested only</b>.</li>"
        "</ul>"
    )
    st.markdown(
        T.panel_grid([
            T.panel("Refutation & Sensitivity", evidence_body, icon_name="activity", tone="good", right=T.chip("Stable", "good", "check")),
            T.panel("Identification Assumptions", assumptions_body, icon_name="shield", tone="accent", right=T.chip("Explicit", "accent")),
            T.panel("Limitations & Status", limitations_body, icon_name="alert", tone="warn", right=T.chip("Not production-validated", "warn")),
        ], 250),
        unsafe_allow_html=True,
    )

    # ---- Global AI assistant: Explainability context ----
    path = propagation_path(G, ROOT, "availability")
    _, rec_table, rec_expl = recommend(ep, df, t0, G, O["effect"], tau, horizon)
    facts = explainability_ai_facts(e, path, rec_table, rec_expl)
    render_ai_chat("Explainability", facts, _incident_signature(), _fallback_summary(facts))


# ==================================================================================
# 06 — EVALUATION
# ==================================================================================
def render_evaluation():
    p = public(R)
    pred = p["prediction"]
    disc = p["discovery"]
    iv = p["intervention_validation"]

    block_head("Failure Prediction", "Held-out episodes · Random Forest predicts failure at t+3.", f"{int(pred['n_test'])} test rows")
    st.markdown(T.stat_grid([
        T.stat_card("Precision", f"{float(pred['precision']):.3f}", "positive predictive value", "good", "target", mono=True),
        T.stat_card("Recall", f"{float(pred['recall']):.3f}", "sensitivity", "good", "activity", mono=True),
        T.stat_card("F1 score", f"{float(pred['f1']):.3f}", "harmonic mean", "good", "gauge", mono=True),
        T.stat_card("ROC AUC", f"{float(pred['roc_auc']):.3f}", "ranking quality", "good", "layers", mono=True),
        T.stat_card("Test rows", f"{int(pred['n_test'])}", "held-out", "neutral", "database", mono=True),
        T.stat_card("Positive rate", f"{float(pred['positive_rate']):.1%}", "failure label share", "warn", "alert", mono=True),
    ], 150), unsafe_allow_html=True)
    st.caption(
        "Failure label is a near-deterministic function of lagged telemetry in the simulator, so high scores are "
        "expected and are NOT evidence of real-world performance."
    )

    block_head("Causal Discovery vs Ground Truth", "Directed, time-ordered edges; SHD = false positives + false negatives.", str(disc.get("method", "")))
    st.markdown(T.stat_grid([
        T.stat_card("True positives", f"{int(disc['tp'])}", "recovered", "good", "check", mono=True),
        T.stat_card("False positives", f"{int(disc['fp'])}", "spurious", "bad", "alert", mono=True),
        T.stat_card("False negatives", f"{int(disc['fn'])}", "missed", "warn", "minus", mono=True),
        T.stat_card("Precision", f"{float(disc['precision']):.3f}", "", "good", "target", mono=True),
        T.stat_card("Recall", f"{float(disc['recall']):.3f}", "", "warn", "activity", mono=True),
        T.stat_card("F1 score", f"{float(disc['f1']):.3f}", "", "good", "gauge", mono=True),
        T.stat_card("SHD", f"{int(disc['shd'])}", "structural distance", "warn", "layers", mono=True),
    ], 145), unsafe_allow_html=True)
    false_edges = disc.get("false_edges") or []
    missed_edges = disc.get("missed_edges") or []
    false_html = " ".join(T.chip(f"{a} → {b}", "bad") for a, b in false_edges) or T.chip("None", "good")
    missed_html = " ".join(T.chip(f"{a} → {b}", "warn") for a, b in missed_edges) or T.chip("None", "good")
    st.markdown(
        T.panel_grid([
            T.panel("False Edges", f'<div>{false_html}</div>', icon_name="alert", tone="bad",
                    right=T.chip(f"{len(false_edges)}", "bad")),
            T.panel("Missed Edges", f'<div>{missed_html}</div>', icon_name="minus", tone="warn",
                    right=T.chip(f"{len(missed_edges)}", "warn")),
        ], 300),
        unsafe_allow_html=True,
    )

    block_head("Intervention Validation", "Twin built from estimated coefficients vs true SCM on held-out DB episodes.")
    iv_cards = [
        T.stat_card("Held-out DB episodes", f"{int(iv['n_heldout_db_episodes'])}", "validation sample", "neutral", "database", mono=True),
        T.stat_card("Mean relative error", f"{float(iv['mean_rel_error_api_latency']):.2%}" if iv.get("mean_rel_error_api_latency") is not None else "n/a",
                    "API latency", "good" if (iv.get("mean_rel_error_api_latency") or 0) < 0.05 else "warn", "activity", mono=True),
        T.stat_card("Recommendation success", f"{float(iv['recommendation_success_rate']):.0%}" if iv.get("recommendation_success_rate") is not None else "n/a",
                    "under true coefficients", "good" if (iv.get("recommendation_success_rate") or 0) >= 0.8 else "warn", "check", mono=True),
        T.stat_card("Anomaly flag rate", f"{float(p['anomaly_detector_flag_rate_on_incident_test']):.0%}",
                    "incident test episodes", "warn", "alert", mono=True),
    ]
    st.markdown(T.stat_grid(iv_cards, 180), unsafe_allow_html=True)
    st.markdown(
        T.note(
            "<strong>Tiny sample warning.</strong> Intervention validation uses only a handful of held-out DB episodes. "
            "Treat success rates as directional evidence with wide uncertainty, not a guarantee.",
            tone="warn",
        ),
        unsafe_allow_html=True,
    )

    # ---- Global AI assistant: Evaluation context ----
    facts = evaluation_ai_facts(p)
    render_ai_chat("Evaluation", facts, _incident_signature(), _fallback_summary(facts))


# ==================================================================================
# 07 — INCIDENT REPORT
# ==================================================================================
def render_incident_report():
    st.markdown(_REAL_CARD_CSS, unsafe_allow_html=True)
    path = propagation_path(G, ROOT, "availability")
    base_mc, table, expl = recommend(ep, df, t0, G, O["effect"], tau, horizon)
    text = incident_narrative(df, t0, path, base_mc, table, expl, tau, SCENARIOS[scen], horizon)

    chips = (
        T.chip("Simulator-tested", "warn", "beaker")
        + T.chip("Human approval required", "warn", "alert")
        + T.chip("Synthetic data", "neutral", "database")
    )
    body = narrative_body(text) + f'<div style="height:4px"></div><div>{chips}</div>'
    st.markdown(
        T.panel_grid([
            T.panel("Incident Narrative", body, icon_name="route", tone="accent"),
        ], 320),
        unsafe_allow_html=True,
    )

    # ---- Grounded AI explainer: the model only sees facts this page computed ----
    facts = AI.build_facts(df, t0, SCENARIOS[scen], path, base_mc, table, tau, horizon, O["effect"])
    facts["active_module"] = "07 / Incident Report"
    facts["module_focus"] = "the plain-English incident narrative, likely cause and recommendation"
    facts["concept_glossary"] = {**_GLOSSARY_COMMON}
    signature = f"{scen}|{int(seed)}|{int(t0)}|{tau:.3f}|{int(horizon)}"

    # ---- Neo-Brutalist Ask-Anything console (same grounded facts, Gemini backend) ----
    render_ai_chat("Incident Report", facts, signature, text)


# ==================================================================================
# 08 — REAL DATA & LIVE
# ==================================================================================
_REAL_CARD_CSS = """
<style>
.st-key-ctw-new-source, .st-key-ctw-new-findings, .st-key-ctw-new-ai{
  background:var(--card) !important;
  border:1px solid var(--ink) !important;
  border-radius:0 !important;
  padding:13px 14px !important;
}
.st-key-ctw-new-source:hover, .st-key-ctw-new-findings:hover, .st-key-ctw-new-ai:hover{ background:#e9e9e9 !important; }
.st-key-ctw-new-source [data-testid="stVerticalBlockBorderWrapper"],
.st-key-ctw-new-findings [data-testid="stVerticalBlockBorderWrapper"],
.st-key-ctw-new-ai [data-testid="stVerticalBlockBorderWrapper"]{
  background:transparent !important;
  border:none !important;
  padding:0 !important;
}
</style>
"""


def render_real_data():
    st.markdown(_REAL_CARD_CSS, unsafe_allow_html=True)

    source = new_card(
        "ctw-new-source", "Source", icon_name="database",
        sub="Upload a CSV or sample this device and its network connection.", tone="accent",
    )
    real = None
    with source:
        src = st.radio("Data source", ["Upload CSV", "Live: this device + my Wi-Fi/network"], horizontal=True)
        if src == "Upload CSV":
            up = st.file_uploader("CSV: one row per time step, numeric metric columns", type="csv")
            if up is not None:
                try:
                    real = pd.read_csv(up)
                except Exception as exc:  # malformed upload: friendly message, never a stack trace
                    st.markdown(
                        T.note(f"Could not read CSV: {T.esc(exc)}", tone="bad", icon_name="alert"),
                        unsafe_allow_html=True,
                    )
        else:
            host = st.text_input("Probe host", "1.1.1.1")
            port = st.number_input("Port", 1, 65535, 443)
            n = st.slider("Seconds to sample", 30, 180, 60)
            if st.button("Start live sampling"):
                bar = st.progress(0.0)
                try:
                    st.session_state["live"] = live_collector.collect(host, int(port), n, progress=bar.progress)
                except Exception as exc:  # never surface a stack trace for sampling failures
                    st.markdown(
                        T.note(f"Live sampling failed: {T.esc(exc)}", tone="bad", icon_name="alert"),
                        unsafe_allow_html=True,
                    )
            real = st.session_state.get("live")
            st.caption(
                "Samples TCP-connect latency (RTT proxy) and probe-failure rate (loss proxy) to the host, plus CPU, "
                "memory and network throughput. Tip: start a big download or move away from the router during sampling "
                "to create a real disturbance."
            )
        if real is not None and (real.get("probe_loss_pct", pd.Series([0])) == 100).all():
            st.markdown(
                T.note("Probe host unreachable from this network — try another host/port.", tone="bad", icon_name="alert"),
                unsafe_allow_html=True,
            )

    findings = new_card(
        "ctw-new-findings", "Findings", icon_name="activity",
        sub="Anomalies and candidate lagged relationships in the loaded data.", tone="good",
    )
    with findings:
        st.markdown(
            T.note(
                "Real data has no ground-truth cause and does not match ShopSphere’s equations. The app runs anomaly "
                "detection and causal hypothesis discovery only; the what-if twin is not applied to real data.",
                tone="warn", icon_name="alert",
            ),
            unsafe_allow_html=True,
        )
        summary_text = None
        if real is None:
            st.markdown(
                T.note(
                    "No dataset loaded yet. Upload a CSV with at least 40 rows and two varying numeric columns, "
                    "or start a live sample.",
                    tone="neutral", icon_name="database",
                ),
                unsafe_allow_html=True,
            )
        else:
            try:
                num, flags, score, edges = real_analysis_cache(real)
                summary_text = real_data.summarize(num, flags, edges)
            except ValueError as exc:
                st.markdown(T.note(str(exc), tone="warn", icon_name="alert"), unsafe_allow_html=True)
            except Exception as exc:  # keep the failure inside the existing notice style
                st.markdown(
                    T.note(f"Analysis could not run: {T.esc(exc)}", tone="bad", icon_name="alert"),
                    unsafe_allow_html=True,
                )

        if summary_text is not None:
            st.markdown(narrative_body(summary_text), unsafe_allow_html=True)
            st.caption("Only the computed summary is sent to the AI provider, not your raw data.")
            plot(
                charts.timeseries(
                    num.assign(anomaly_score=score),
                    list(num.columns) + ["anomaly_score"],
                    "Real telemetry (uploaded / live · no ground truth)",
                    None,
                    520,
                ),
                key="real_data_ts",
            )
            block_head(
                "Candidate Edges",
                "Lagged, directed hypotheses with FDR-corrected q-values. Real data has no ground truth.",
                f"{len(edges)} edges",
            )
            st.dataframe(
                edges.round(4),
                use_container_width=True,
                hide_index=True,
                column_config={
                    "source": st.column_config.TextColumn("Source", width="medium"),
                    "target": st.column_config.TextColumn("Target", width="medium"),
                    "lag": st.column_config.NumberColumn("Lag", format="%d", width="small"),
                    "strength": st.column_config.NumberColumn("Strength", format="%.4f"),
                    "q_value": st.column_config.NumberColumn("q-value", format="%.2e"),
                    "method": st.column_config.TextColumn("Method", width="large"),
                    "status": st.column_config.TextColumn("Status", width="medium"),
                },
            )

    # ---- Global AI assistant: Real Data & Live (same console as every other module) ----
    _real_glossary = {
        **_GLOSSARY_COMMON,
        "anomaly": "Samples that look unusual versus the rest of this dataset (Isolation Forest).",
        "candidate_edge": "A lagged statistical relationship found in this data; a hypothesis, not a proven cause.",
    }
    if summary_text:
        facts = AI.build_real_facts(summary_text, edges, num.columns)
        facts["active_module"] = "08 / Real Data & Live"
        facts["module_focus"] = "anomalies and candidate lagged relationships in uploaded/live real telemetry (no ground truth)"
        facts["concept_glossary"] = _real_glossary
        signature = "realdata|" + hashlib.sha256(summary_text.encode()).hexdigest()[:16]
        fallback = summary_text
    else:
        facts = {
            "active_module": "08 / Real Data & Live",
            "module_focus": "real-data analysis: no usable dataset is loaded yet",
            "data_is": "no real dataset loaded yet",
            "how_to_load_data": "Upload a CSV with at least 40 rows and two varying numeric columns, or start a live sample, in the Source card above.",
            "validation_status": "real data has no ground truth; candidate edges are hypotheses only",
            "concept_glossary": _real_glossary,
        }
        signature = f"realdata|empty|{src}"
        fallback = (
            "No usable real dataset is loaded yet. Upload a CSV with at least 40 rows and two varying numeric "
            "columns, or start a live sample, then ask about its anomalies and candidate relationships."
        )
    render_ai_chat("Real Data & Live", facts, signature, fallback)


# ==================================================================================
# Route active section
# ==================================================================================
RENDERERS = {
    "Overview": render_overview,
    "Causal Graph": render_causal_graph,
    "What-if Simulator": render_what_if,
    "Recommendations": render_recommendations,
    "Explainability": render_explainability,
    "Evaluation": render_evaluation,
    "Incident Report": render_incident_report,
    "Real Data & Live": render_real_data,
}
RENDERERS.get(section, render_overview)()
