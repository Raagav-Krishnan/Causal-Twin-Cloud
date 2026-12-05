import pathlib
from streamlit.testing.v1 import AppTest

APP = str(pathlib.Path(__file__).resolve().parents[1] / "app.py")


def test_app_runs_all_scenarios_without_exceptions():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, at.exception
    for sc in ("traffic_surge", "packet_loss", "db_latency"):
        at.sidebar.selectbox[0].set_value(sc).run()
        assert not at.exception, (sc, at.exception)
    assert len(at.tabs) == 6
