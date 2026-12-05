from data_generator.cloud_simulator import make_episode
from digital_twin.structural_model import simulate, to_frame
from config import INCIDENT_START

SCENARIOS = {"db_latency": "Database latency spike (primary)", "traffic_surge": "Traffic surge",
             "packet_loss": "Network packet loss"}


def load_scenario(name: str = "db_latency", seed: int = 7):
    ep = make_episode(name, seed=seed)
    df = to_frame(simulate(ep))
    # "detection" time = first step where api latency is 3x baseline or risk > 0.3 (observed signals only)
    det = df.index[(df.api_latency > 300) | (df.risk > 0.3)]
    t_detect = int(det[0]) if len(det) else INCIDENT_START
    return ep, df, t_detect
