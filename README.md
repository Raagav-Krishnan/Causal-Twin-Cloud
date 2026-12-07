# CausalTwin Cloud

**AI that finds *why* your cloud app is failing, tests fixes on a virtual copy, and recommends the cheapest safe action.**

`Detect → Explain → Simulate → Optimise`

> Built by **Team SpectoV** for **SNH'26**.
> 🎥 Demo video: _add link here_  ·  🌐 Live demo: _add link here_

---

## 1. Problem

When a cloud app slows down, engineers get many alerts at once. They can see *what* is red, but not *what caused it*. They often try the wrong fix (for example, adding servers when the real problem is the database). This wastes time and money, and can make the outage longer.

## 2. Our Solution

CausalTwin Cloud turns telemetry (latency, CPU, queue, errors, availability) into a clear answer:

1. **Predict** the chance of failure in the next few minutes.
2. **Discover** which problem causes which (a cause-and-effect graph).
3. **Estimate** how strong a cause really is, and check that estimate with refutation tests.
4. **Simulate** fixes on a **digital twin** (a virtual copy of the system) before touching production.
5. **Recommend** the cheapest fix that still meets the reliability target and safety limits.
6. **Explain** everything in plain English with a grounded AI assistant.

The demo system is a fictional online shop called **ShopSphere**. A database slowdown spreads like this:

`DB latency → API latency → queue → CPU / memory → errors → availability`

---

## 3. Key Features

| # | Module | What it does |
|---|---|---|
| 01 | **Overview** | Live health, incident status, failure-risk score, service map, play/pause timeline |
| 02 | **Causal Graph** | Candidate cause links found from telemetry, shown with the true structure; click a node to see its causes and effects |
| 03 | **What-if Simulator** | Test any intervention on the digital twin using do-operator semantics and see before/after charts |
| 04 | **Recommendations** | Ranks fixes by cost under a reliability target (τ), with safety caps and Monte Carlo outcomes |
| 05 | **Explainability** | Causal effect estimate, refutation checks, assumptions and limits |
| 06 | **Evaluation** | Held-out results for prediction, causal recovery and intervention validation |
| 07 | **Incident Report** | Plain-English incident summary plus the AI assistant |
| 08 | **Real Data & Live** | Upload your own CSV, or sample this device and your network live; runs anomaly detection and causal discovery |

**Three incident scenarios** (sidebar): *Database latency spike*, *Traffic surge*, *Network packet loss*. The recommendation changes with the cause. Scaling up wins for a traffic surge, but fails for a database problem. That is the point of the project.

**Controls:** incident scenario, episode seed, reliability target τ, simulation horizon, intervention start time t₀.

---

## 4. AI Features

| AI part | Type | Purpose |
|---|---|---|
| Failure predictor | Random Forest (scikit-learn) | Forecasts failure risk for the next 3 steps |
| Anomaly detector | Isolation Forest (scikit-learn) | Flags unusual behaviour, including on uploaded data |
| Causal discovery | PCMCI with ParCorr (Tigramite); lagged-VAR fallback | Finds candidate lagged cause links |
| Effect estimation | Backdoor adjustment + OLS; DoWhy cross-check | Measures how strongly one metric affects another |
| **AI explainer + chat** | Any OpenAI-compatible LLM (Groq, Google Gemini, OpenRouter, Ollama) | Explains results in simple English and answers questions on every page |

### How the AI explainer stays honest
- It receives **only a JSON of facts computed by the app**, never raw telemetry or the API key.
- It is told **not to invent numbers**. Every number in its reply is **checked against the facts**, and unsupported figures are flagged.
- It always states that data is synthetic and that discovered links are **hypotheses**, not proof.
- If there is no key, a network error, a timeout or a bad reply, the app **falls back to the built-in templated text**. The UI never breaks.

---

## 5. Technical Workflow

```mermaid
flowchart LR
    A[Telemetry<br/>simulator / CSV / live] --> B[Ingestion &<br/>preprocessing]
    B --> C[Prediction<br/>Random Forest +<br/>Isolation Forest]
    B --> D[Causal discovery<br/>PCMCI]
    D --> E[Effect estimation<br/>+ refutation]
    D --> F[Structural digital twin<br/>do-operator, frozen noise]
    E --> F
    F --> G[Monte Carlo<br/>what-if runs]
    G --> H[Optimiser<br/>min cost s.t. failure share ≤ τ]
    C --> I[Streamlit dashboard]
    H --> I
    I --> J[Grounded AI explainer<br/>+ number check + fallback]
```

**Digital twin (abduction → action → prediction):**
1. *Abduction*: recover the hidden noise of the observed incident.
2. *Action*: apply the intervention with `do(x)`.
3. *Prediction*: replay the system with the same noise, so before and after are a fair comparison.

**Optimiser:** choose the cheapest intervention whose simulated failure share is ≤ τ, within safety caps (for example, DB pool ≤ 2.5×, at most 25% traffic dropped) and telemetry-based feasibility (a DB fix is only allowed if the data shows a slow database).

---

## 6. Technology Stack

| Area | Tools |
|---|---|
| Language | Python 3.10+ (developed on 3.12) |
| Dashboard | Streamlit, Plotly, custom HTML components |
| Data & maths | pandas, NumPy, SciPy, statsmodels |
| Machine learning | scikit-learn |
| Causal analysis | Tigramite (PCMCI), DoWhy (optional cross-check), NetworkX |
| Live sampling | psutil, requests |
| AI explanations | Any OpenAI-compatible `/chat/completions` API |
| Testing | pytest |

---

## 7. Dataset

**All data is synthetic.** It is generated by our own structural simulator (`digital_twin/structural_model.py`, `data_generator/cloud_simulator.py`). No external datasets are used.

Columns: `request_rate, packet_loss, db_latency, api_latency, queue, cpu, memory, error_rate, availability, risk, failure, scenario, episode`

Because the true cause structure is known, we can measure how well each method recovers it.

---

## 8. Run It Locally

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py                 # dashboard (first load ≈ 15 s: trains models + runs discovery)
python pipeline.py                   # command line: metrics → docs/results.json
python -m pytest -q                  # run tests
```

### AI explainer setup (optional)
Create `.streamlit/secrets.toml` (git-ignored) or set environment variables:

```toml
LLM_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
LLM_API_KEY  = "your-key"
LLM_MODEL    = "a-current-model-name-from-the-provider"
```

| Provider | `LLM_BASE_URL` | Notes |
|---|---|---|
| Google Gemini | `https://generativelanguage.googleapis.com/v1beta/openai/` | API key required |
| Groq | `https://api.groq.com/openai/v1` | Free API key |
| OpenRouter | `https://openrouter.ai/api/v1` | Pick a model ending in `:free` |
| Ollama (local) | `http://localhost:11434/v1` | No key; fully offline |

Without a key, the app still works and shows the built-in templated explanation.

---

## 9. Quick Demo Flow

1. **Overview**: see the incident and the failure-risk score.
2. **Causal Graph**: follow the path from database to availability.
3. **What-if Simulator**: try *Scale compute ×3* (still fails), then *DB query optimisation* (recovers).
4. **Recommendations**: see the cheapest feasible fix under τ.
5. **Incident Report**: read the plain-English summary and ask the AI a question.
6. Switch scenarios in the sidebar (*Traffic surge*, *Packet loss*) and watch the best fix change.

---

## 10. Results (seed 7, 20 training / 12 held-out episodes)

| Check | Result |
|---|---|
| Failure prediction | Precision 0.97, Recall 0.99, F1 0.98, ROC-AUC 0.996 |
| Causal discovery (PCMCI) | Precision 1.0, Recall ≈ 0.67, F1 ≈ 0.8 |
| DB → API effect | Estimated **1.393** vs simulator truth **1.400** (DoWhy agrees); naive unadjusted estimate is biased at 1.96; placebo test ≈ 0.01 |
| Intervention validation | Twin built from *estimated* coefficients vs true model: ≈ 0.4% mean error in API latency; recommendation succeeded on 3 of 3 held-out DB episodes |

Full numbers are in `docs/results.json`.

---

## 11. Honest Limitations

- Data is **synthetic**; results show consistency with a known simulator, **not** production accuracy.
- Failure prediction scores are high partly because the label is a near-deterministic function of lagged telemetry in the simulator.
- PCMCI misses some non-linear edges (for example CPU/memory → errors) because it uses linear ParCorr.
- Discovery assumes linear, lag-1 relationships and no hidden confounders.
- The risk score is **not a calibrated probability**. Costs are **illustrative units**, not vendor pricing.
- The validation sample is small (3 held-out database episodes).
- No production telemetry connectors yet.
- **Decision support only:** a human must review and approve any real change.

---

## 12. Project Structure

```
app.py               Streamlit dashboard (8 modules + AI chat)
pipeline.py          Evaluation pipeline → docs/results.json
config.py            Settings
data_generator/      Synthetic telemetry simulator
digital_twin/        Structural model, what-if simulator, scenarios
causal_engine/       Discovery, graph, effect estimation, validation, real-data analysis
prediction/          Failure model, anomaly detection
optimization/        Cost model, intervention engine, recommendations
explainability/      Confidence, explanations, narrative, LLM explainer
ingestion/           Metrics loader, preprocessing, live collector
dashboard/           Charts, theme, service map, causal graph view
components/          HTML components (AI chat, causal graph)
tests/               pytest tests
docs/                Architecture, methodology, results, third-party disclosure
```

More detail: [`docs/architecture.md`](docs/architecture.md), [`docs/methodology.md`](docs/methodology.md), [`docs/third_party_disclosure.md`](docs/third_party_disclosure.md).

---

## 13. Third-Party Tools & AI Disclosure

Python libraries (Streamlit, Plotly, pandas, NumPy, SciPy, scikit-learn, Tigramite, DoWhy, NetworkX, statsmodels, psutil, requests, pytest), an optional LLM provider for explanations, and AI coding assistance (Claude by Anthropic) were used. See [`docs/third_party_disclosure.md`](docs/third_party_disclosure.md) for the full breakdown.

## 14. License

See [`LICENSE`](LICENSE).

---

**SpectoV** · SNH'26