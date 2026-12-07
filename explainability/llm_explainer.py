"""Grounded AI explanations through ANY OpenAI-compatible chat API (Groq, Google Gemini, OpenRouter, Ollama, ...).

Design rules (important for an honest demo):
  * The model receives ONLY a JSON of facts the app computed. It never sees raw telemetry or your API key logic.
  * It is told not to invent numbers; we then CHECK every number in its answer against the facts and flag unsupported ones.
  * If no key / network error / timeout / bad reply -> automatic fallback to the templated (non-AI) text. The UI never breaks.
Config (env vars or Streamlit secrets):  LLM_BASE_URL, LLM_API_KEY, LLM_MODEL,
  LLM_FALLBACK_MODELS (optional comma-separated extra models tried, in order,
  when the primary is unavailable / high-demand / retired).
"""
from __future__ import annotations
import json, os, re, time
import requests

SYSTEM = (
    "You are the explanation layer of CausalTwin Cloud, a decision-support tool for cloud incidents. "
    "Explain in plain English for a non-expert. STRICT RULES: (1) Use ONLY the numbers and facts in the FACTS JSON; never invent, "
    "estimate or round to new values. (2) If the answer is not in the FACTS, say you cannot tell from the data. "
    "(3) Always make clear the data is synthetic/simulated and results are simulator-tested, not production-validated. "
    "(4) Never state that a cause is proven: discovered relationships are hypotheses. "
    "(5) Recommendations require human approval. (6) Write a full, detailed explanation of at least 350 words in 3-5 short "
    "paragraphs: (a) answer the question directly, (b) walk through EACH relevant fact and metric with its actual numbers and "
    "explain what it means, (c) if there is a causal or propagation chain, explain it link by link, (d) state the risk or "
    "implication, and (e) end with the caveat. Never give a one-sentence or one-paragraph answer; expand on the evidence "
    "instead of repeating the conclusion, and do not use headings."
)
DEFAULT_TASK = ("Explain what is happening, the likely cause chain, why the recommended action beats the alternatives "
                "(mention the tempting-but-weak option if present), and the main caveat.")


def get_config(secrets=None):
    """Return dict(base_url, api_key, model) or None when AI is not configured."""
    g = lambda k: os.environ.get(k) or (secrets.get(k) if secrets is not None and k in secrets else None)
    base, key, model = g("LLM_BASE_URL"), g("LLM_API_KEY"), g("LLM_MODEL")
    if not base or not model:
        return None
    local = any(h in base for h in ("localhost", "127.0.0.1"))      # Ollama needs no key
    if not key and not local:
        return None
    fallbacks = [m.strip() for m in re.split(r"[;,]", g("LLM_FALLBACK_MODELS") or "") if m.strip()]
    return dict(base_url=base, api_key=key or "none", model=model, fallback_models=fallbacks)


def build_facts(df, t0, scenario_label, path, base, table, tau, horizon, effect=None):
    r = df.loc[t0]
    feas = table[table.feasible]
    best = feas.iloc[0] if len(feas) else None
    scale = table[table.family == "scale"].sort_values("fail_share").head(1)
    rej = table[~table.feasible].sort_values("fail_share").head(2)
    row = lambda x: dict(action=x["name"], cost_units=round(float(x["cost"]), 1), failure_share_pct=round(100 * float(x["fail_share"])),
                         min_availability_pct=round(float(x["min_availability"]), 1), feasible=bool(x["feasible"]),
                         reason_if_rejected=x["reasons"] or None)
    facts = dict(
        scenario=scenario_label, data_is="synthetic ShopSphere simulation", minute_t0=int(t0), horizon_minutes=int(horizon),
        failure_forecast_horizon_minutes=3,
        now=dict(api_latency_ms=round(float(r.api_latency)), db_latency_ms=round(float(r.db_latency)), cpu_pct=round(float(r.cpu)),
                 availability_pct=round(float(r.availability), 1)),
        likely_cause_chain=list(path),
        if_no_action=dict(failure_share_pct=round(100 * base["fail_share"]), min_availability_pct=round(base["min_availability"], 1)),
        reliability_target_max_failure_share_pct=round(100 * tau),
        recommended=row(best) if best is not None else None,
        tempting_weak_option=row(scale.iloc[0]) if len(scale) and scale.iloc[0]["fail_share"] > tau else None,
        closest_rejected=[row(x) for _, x in rej.iterrows()],
        dbs_effect_on_api_ms_per_ms=round(float(effect["estimate"]), 2) if effect else None,
        costs_are="illustrative units, not real prices", validation_status="simulator-tested only; human approval required")
    return facts


def build_real_facts(summary_text, edges, columns):
    """Real-data mode: send only the already-computed summary + top edges, never raw rows."""
    top = [dict(source=r.source, target=r.target, lag_steps=int(r.lag), strength=round(float(r.strength), 2)) for r in edges.head(5).itertuples()]
    return dict(data_is="user-provided real telemetry, NO ground truth", columns=list(columns), analysis_summary=summary_text, top_candidate_edges=top,
                note="edges are statistical hypotheses, not proven causes")


_NUM = re.compile(r"\d+(?:\.\d+)?")


def unsupported_numbers(text, facts):
    """Numbers in the AI answer that do not appear (within rounding) in the facts."""
    allowed = [float(x) for x in _NUM.findall(json.dumps(facts))]
    bad = []
    for s in _NUM.findall(text):
        v = float(s)
        if not any(abs(v - a) <= max(0.51, 0.01 * abs(a)) for a in allowed):
            bad.append(s)
    return sorted(set(bad))


def _chat(cfg, messages, timeout=25):
    r = requests.post(cfg["base_url"].rstrip("/") + "/chat/completions",
                      headers={"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"},
                      json=dict(model=cfg["model"], messages=messages, temperature=0.2, max_tokens=4096), timeout=timeout)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


_TRANSIENT_HTTP = {429, 500, 502, 503, 504}
_RETRY_DELAYS = (1.0, 3.0)  # seconds between attempts on the same model


def _retry_sleep(response, attempt):
    delay = _RETRY_DELAYS[min(attempt, len(_RETRY_DELAYS) - 1)]
    if response is not None:
        retry_after = (response.headers or {}).get("Retry-After")
        if retry_after:
            try:
                delay = min(float(retry_after), 15.0)
            except (TypeError, ValueError):
                pass
    time.sleep(delay)


def _chat_with_retries(cfg, messages):
    """Try the configured model, then fallback models, retrying transient
    failures (429/5xx high-demand, timeouts, connection errors) with backoff.
    Returns (text, model_used). Raises the last error when all models fail."""
    models = []
    for m in [cfg.get("model", "")] + list(cfg.get("fallback_models") or []):
        m = (m or "").strip()
        if m and m not in models:
            models.append(m)
    last_exc = None
    for idx, model in enumerate(models):
        # Fast failover: when another model follows, give this one a single
        # attempt (a saturated model returning 503 will not recover within
        # seconds, and retrying it only delays the answer). The LAST model
        # gets the full retry ladder before we give up to the template.
        is_last = idx == len(models) - 1
        max_attempts = len(_RETRY_DELAYS) + 1 if is_last else 1
        timeout = 25 if is_last else 15
        attempt_cfg = dict(cfg, model=model)
        for attempt in range(max_attempts):
            try:
                return _chat(attempt_cfg, messages, timeout=timeout), model
            except requests.HTTPError as e:
                last_exc = e
                status = e.response.status_code if e.response is not None else None
                if status in (400, 401, 403):      # retrying the same key/model cannot help
                    raise
                if status in _TRANSIENT_HTTP and attempt < max_attempts - 1:
                    _retry_sleep(e.response, attempt)
                    continue
                break                                # transient exhausted, or 404 retired model -> next model
            except (requests.Timeout, requests.ConnectionError, ValueError, KeyError, IndexError) as e:
                last_exc = e
                if attempt < max_attempts - 1:
                    _retry_sleep(None, attempt)
                    continue
                break
    raise last_exc


def explain(facts, cfg, question=None, fallback_text="", history=None):
    """Returns dict(text, source, unsupported_numbers, error). Never raises."""
    if not cfg:
        return dict(text=fallback_text, source="template", unsupported_numbers=[], error="AI not configured")
    msgs = [dict(role="system", content=SYSTEM)] + list(history or []) + [
        dict(role="user", content=f"FACTS (JSON):\n{json.dumps(facts, ensure_ascii=False)}\n\nTASK: {question or DEFAULT_TASK}")]
    try:
        text, used_model = _chat_with_retries(cfg, msgs)
        if not text:
            raise ValueError("empty reply")
        return dict(text=text, source=f"AI ({used_model})", unsupported_numbers=unsupported_numbers(text, facts), error=None)
    except Exception as e:                                           # network, quota, timeout, bad JSON ...
        why = type(e).__name__ + (f" HTTP {e.response.status_code}" if isinstance(e, requests.HTTPError) and e.response is not None else "")
        return dict(text=fallback_text, source="template", unsupported_numbers=[], error=f"AI unavailable ({why}); showing built-in explanation")
