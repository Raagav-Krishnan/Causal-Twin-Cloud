import pathlib

from streamlit.testing.v1 import AppTest

APP = str(pathlib.Path(__file__).resolve().parents[1] / "app.py")
SECTIONS = ["Overview", "Causal Graph", "What-if Simulator", "Recommendations", "Explainability", "Evaluation",
            "Incident Report", "Real Data & Live"]


def test_app_runs_every_section_for_every_scenario_without_exceptions():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, at.exception
    assert len(at.sidebar.button) == 8

    for sc in ("traffic_surge", "packet_loss", "db_latency"):
        at.sidebar.selectbox[0].set_value(sc).run()
        assert not at.exception, (sc, at.exception)
        for i, name in enumerate(SECTIONS):
            at.sidebar.button[i].click().run()
            assert not at.exception, (sc, name, at.exception)
            assert at.session_state.section == name
