# Methodology (summary)
**SCM** (`digital_twin/structural_model.py`): each variable = f(direct causes at t-1, noise). do(X=x) replaces X's equation from t0.
What-if = abduction (reuse the episode's noise) → action (do) → prediction. Monte-Carlo mode resamples noise after t0 and perturbs key coefficients ±15%.
**Ground-truth edges** (12 cross-variable lag-1): request_rate→{db_latency,queue,cpu}; packet_loss→{api_latency,error_rate}; db_latency→api_latency; api_latency→queue; queue→{cpu,memory}; cpu/memory→error_rate; error_rate→availability. The DB shock is hidden (not observed).
**Failure** = simulated risk score (cpu, memory, api latency, error-rate breach; lagged) > 0.5. Not a calibrated probability.
**Discovery**: PCMCI (ParCorr, τmax=2, FDR α=1e-6) on pooled episodes; fallback lagged-VAR. Edge status: simulator-known / discovered+known / discovered-not-in-truth.
**Effect estimation**: db_latency(t-1)→api_latency(t), adjust {api_latency(t-1), packet_loss(t-1)}; placebo + subset refuters; DoWhy cross-check.
**Optimisation**: min cost s.t. E[failure share over horizon] ≤ τ, safety caps (pool ≤ 2.5x, capacity ≤ 4x, dropped traffic ≤ 25%), feasibility evidence from last 3 observed steps.
**Validation**: held-out episodes; twin with estimated coefficients vs true SCM; recommendation verified under true coefficients with fresh noise.
