# Architecture
Synthetic generator (SCM) → ingestion/preprocessing → {prediction (RF/IF), causal discovery (PCMCI) → graph (NetworkX)}
→ digital twin (SCM what-if, Monte-Carlo) → optimiser (cost + safety + feasibility) → explainability → Streamlit (Plotly).
Single-process by design (no FastAPI/React) to minimise integration risk for the deadline.
