import pandas as pd


def load_csv(path: str) -> pd.DataFrame:
    """Load telemetry CSV (columns = OBSERVED_VARS [+ failure, episode, scenario]).
    A Prometheus adapter would return the same schema (query_range -> wide DataFrame)."""
    return pd.read_csv(path, index_col=0)
