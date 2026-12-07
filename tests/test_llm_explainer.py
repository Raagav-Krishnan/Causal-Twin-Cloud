import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from explainability import llm_explainer as L
from digital_twin.scenario_manager import load_scenario
from optimization.intervention_engine import evaluate_all
from causal_engine.causal_graph import build_graph, propagation_path
from pipeline import run_all

REPLY = {"text": "Database latency is 427 ms and failures fall from 82% to 0% with the recommended fix. Costs 999 units."}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        H.last = body
        out = json.dumps({"choices": [{"message": {"content": REPLY["text"]}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(out)
    def log_message(self, *a): pass


def _facts():
    ep, df, t0 = load_scenario("db_latency")
    base, table, _ = evaluate_all(ep, df, t0, M=100)
    G = build_graph(run_all()["_objects"]["disc"])
    return L.build_facts(df, t0, "Database latency spike", propagation_path(G, "db_latency", "availability"), base, table, 0.05, 40)


def test_grounded_call_flags_invented_numbers_and_never_sends_key_in_body():
    srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    facts = _facts()
    cfg = dict(base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key="SECRET", model="m")
    REPLY["text"] = f"Database latency is {facts['now']['db_latency_ms']} ms and failures fall from {facts['if_no_action']['failure_share_pct']}% to " \
                    f"{facts['recommended']['failure_share_pct']}%. This will cost 999 units."
    out = L.explain(facts, cfg, fallback_text="TEMPLATE")
    assert out["source"].startswith("AI") and out["unsupported_numbers"] == ["999"]
    assert "SECRET" not in json.dumps(H.last) and "FACTS (JSON)" in H.last["messages"][1]["content"]
    srv.shutdown()


def test_fallback_when_unconfigured_or_unreachable():
    assert L.explain({}, None, fallback_text="TEMPLATE")["text"] == "TEMPLATE"
    bad = L.explain({}, dict(base_url="http://127.0.0.1:1/v1", api_key="k", model="m"), fallback_text="TEMPLATE")
    assert bad["text"] == "TEMPLATE" and bad["source"] == "template" and "unavailable" in bad["error"]


def test_get_config(monkeypatch):
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"): monkeypatch.delenv(k, raising=False)
    assert L.get_config() is None
    assert L.get_config({"LLM_BASE_URL": "https://x/v1", "LLM_MODEL": "m"}) is None            # remote needs a key
    assert L.get_config({"LLM_BASE_URL": "http://localhost:11434/v1", "LLM_MODEL": "m"})["api_key"] == "none"
