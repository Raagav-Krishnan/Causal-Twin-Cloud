import socket, threading
import numpy as np, pandas as pd
from causal_engine import real_data
from ingestion import live_collector


def test_real_data_finds_planted_lagged_relationship_and_anomaly():
    rng = np.random.default_rng(0); n = 300
    x = rng.normal(size=n); x[150:165] += 6                     # planted disturbance
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.8 * x[t - 1] + 0.2 * rng.normal()
    df = pd.DataFrame(dict(x=x, y=y, z=rng.normal(size=n)))
    num, flags, score, edges = real_data.analyze(df)
    assert ((edges.source == "x") & (edges.target == "y")).any()
    assert flags.iloc[150:166].mean() > 0.5
    assert "x tends to change" in real_data.summarize(num, flags, edges)


def test_live_collector_against_local_server():
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(50)
    port = srv.getsockname()[1]
    threading.Thread(target=lambda: [srv.accept() for _ in range(40)], daemon=True).start()
    df = live_collector.collect("127.0.0.1", port, n=3, interval=0.05, probes=2)
    assert len(df) == 3 and (df.probe_loss_pct == 0).all() and (df.net_latency_ms < 100).all()
    bad = live_collector.collect("127.0.0.1", 1, n=2, interval=0.05, probes=2, timeout=0.2)   # closed port -> loss
    assert (bad.probe_loss_pct == 100).all()
