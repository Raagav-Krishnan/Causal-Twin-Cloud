
# CausalTwin Cloud
**AI that discovers why your cloud infrastructure is failing** — detect → explain → simulate → optimise.

A fictional e-commerce stack (*ShopSphere*) suffers a database-latency incident that cascades
(DB latency → API latency → queue → CPU/memory → errors → availability). CausalTwin Cloud
1. predicts near-term failure risk (Random Forest, Isolation Forest),
2. discovers candidate lagged causal edges (Tigramite PCMCI; lagged-VAR fallback),
3. estimates a causal effect with backdoor adjustment + refutation (OLS; DoWhy cross-check),
4. tests interventions in a **structural digital twin** using do-operator semantics (abduction → action → prediction),
5. ranks interventions: minimise cost s.t. simulated failure share ≤ τ, safety caps and telemetry-based feasibility.

> ⚠️ **All data is synthetic; all costs are illustrative units; equations are prototype assumptions.**
> Results show internal consistency with a known simulator, **not** production accuracy. Decision-support only — a human approves any real change.

## Run
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # Python 3.10+ (developed on 3.12)
streamlit run app.py                                  # dashboard (first load ≈15 s: trains + discovery)
python pipeline.py                                    # CLI: metrics -> docs/results.json
python -m pytest -q                                   # 12 tests (simulation, causal, optimiser, prediction, app smoke test)
```

## Demo flow (≈2:30)
Overview (incident) → Causal Graph (propagation path, hypothesis status) → What-if Simulator (try *Scale compute x3*: fails; try *DB query optimisation*: recovers) → Recommendations (cheapest feasible action, uncertainty, validation status) → Evaluation tab.
Try the other scenarios in the sidebar: *Traffic surge* → scale-up wins; *Packet loss* → network remediation wins. The recommendation changes with the cause — that is the point.

## Structure
`data_generator/` synthetic telemetry · `digital_twin/` SCM + what-if · `causal_engine/` discovery, graph, effects, validation ·
`prediction/` · `optimization/` · `explainability/` · `dashboard/` charts · `app.py` UI · `pipeline.py` evaluation · `tests/` · `docs/`

## Honest results (seed 7, 20 train / 12 held-out episodes; see docs/results.json)
- Failure prediction: high scores are expected — the label is a near-deterministic function of lagged telemetry in the simulator.
- PCMCI recovery: precision ≈ 1.0, recall ≈ 0.67 (misses nonlinear cpu/memory→error edges: linear ParCorr on a thresholded simulator). Over 5 seeds mean F1 ≈ 0.78.
- DB→API effect: 1.393 vs simulator truth 1.400 (DoWhy agrees); naive unadjusted estimate is biased (1.96); placebo ≈ 0.
- Intervention validation: twin built from *estimated* coefficients vs true SCM → ~0.4% mean error in API latency; recommendation success 3/3 held-out DB episodes (tiny sample).

## Limitations
Linear/lag-1 discovery assumptions; hidden confounders; synthetic data; risk score is not a calibrated probability; costs are made up; no live telemetry connectors.

# CausalTwin-Cloud
AI-powered cloud incident diagnosis using causal discovery, digital twins, counterfactual simulation, and cost-aware intervention optimization.

