import networkx as nx, pandas as pd
from digital_twin.structural_model import GROUND_TRUTH_EDGES
from config import NICE


def build_graph(discovered: pd.DataFrame, truth=GROUND_TRUTH_EDGES) -> nx.DiGraph:
    """Merge discovered edges with simulator-known edges; status distinguishes them."""
    G = nx.DiGraph()
    T = {(a, b): l for a, b, l in truth}
    for (a, b), l in T.items():
        G.add_edge(a, b, lag=l, status="simulator-known")
    for r in discovered.itertuples():
        k = (r.source, r.target)
        if G.has_edge(*k):
            G.edges[k]["status"] = "discovered + simulator-known"; G.edges[k]["strength"] = r.strength; G.edges[k]["q"] = r.q_value
        else:
            G.add_edge(r.source, r.target, lag=r.lag, status="discovered hypothesis (not in ground truth)", strength=r.strength, q=r.q_value)
    return G


def propagation_path(G, root, sink="availability"):
    try:
        return nx.shortest_path(G, root, sink)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []


def candidate_root_causes(G, symptoms=("availability", "error_rate", "cpu", "api_latency")):
    """Upstream drivers = ancestors of the symptoms that have no incoming edges within the observed set."""
    anc = set()
    for s in symptoms:
        if s in G:
            anc |= nx.ancestors(G, s)
    return sorted(n for n in anc if G.in_degree(n) == 0)
