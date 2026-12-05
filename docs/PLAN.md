# CausalTwin Cloud — execution plan (deadline 6 Dec 2026)

The code in this repo already implements the whole MVP. Your job now is to run it, understand it, polish, and submit.

## Tonight (5 Dec)
1. **Run it (15 min):** `pip install -r requirements.txt && python -m pytest -q && streamlit run app.py`.
2. **Understand it (60–90 min, mandatory — judges may ask):** read in this order:
   `digital_twin/structural_model.py` (the SCM and do-operator) → `digital_twin/what_if_simulator.py` →
   `optimization/intervention_engine.py` → `causal_engine/discovery.py` → `app.py`.
   Be able to explain: abduction→action→prediction, why scale-up fails for a DB root cause, why graph edges are hypotheses.
3. **Own it (60 min):** change something real — e.g. add a 4th scenario (memory exhaustion) in `cloud_simulator.py` + a candidate in `cost_model.py`, and a test.
4. **Look at the UI** on your machine (I could only smoke-test it headlessly, not eyeball it). Fix any layout issues.

## 6 Dec (before the deadline)
5. Screenshots into README; push to a public GitHub repo; deploy to Streamlit Community Cloud (keep the local-run fallback).
6. Edit `docs/third_party_disclosure.md` honestly (AI assistance, what you reviewed/changed/tested).
7. Record the 2:30 demo: incident → causal graph → what-if (scale-up fails, DB fix works) → recommendation → evaluation/limitations.
8. Test links in a private window; submit early; no edits after the deadline.

## Fallbacks
If PCMCI errors: it auto-falls back to lagged-VAR. If deployment fails: demo locally. If time is short: skip optional scenarios; the DB scenario alone is a complete story.
