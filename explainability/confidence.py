"""Evidence summary. No fabricated 'confidence %': we report what supports each claim and its validation status."""
import numpy as np


def edge_evidence(G, src, dst):
    if not G.has_edge(src, dst):
        return None
    e = G.edges[src, dst]
    return dict(edge=f"{src} → {dst}", lag=e.get("lag"), status=e["status"], strength=e.get("strength"), q_value=e.get("q"))


def sensitivity_band(mc_row):
    return (mc_row["fail_share_p10"], mc_row["fail_share_p90"])
