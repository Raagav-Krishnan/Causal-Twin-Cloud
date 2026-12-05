"""Global configuration for CausalTwin Cloud (all values are SIMULATED prototype assumptions)."""
OBSERVED_VARS = ["request_rate", "packet_loss", "db_latency", "api_latency",
                 "queue", "cpu", "memory", "error_rate", "availability"]
STATE_VARS = ["db_latency", "api_latency", "queue", "cpu", "memory", "error_rate", "availability"]
EXOG_VARS = ["request_rate", "packet_loss", "capacity", "db_pool"]  # controllable / exogenous nodes
NICE = {"request_rate": "Request rate", "packet_loss": "Packet loss", "db_latency": "DB latency",
        "api_latency": "API latency", "queue": "Request queue", "cpu": "CPU", "memory": "Memory",
        "error_rate": "Error rate", "availability": "Availability"}
FAILURE_THRESHOLD = 0.5      # simulated risk score above which a failure event is flagged
EPISODE_LEN = 120            # steps (1 step = 1 minute, simulated)
INCIDENT_START = 40
SEED = 7
TAU_MAX = 2                  # max lag for causal discovery
DISCOVERY_ALPHA = 1e-6       # strict FDR level: linear ParCorr on a nonlinear simulator over-detects at looser levels
N_EPISODES = 32
TRAIN_SPLIT = 20
