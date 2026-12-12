"""Run the whole Streamlit script headless and check it renders without errors."""

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


@pytest.mark.parametrize(
    "mode",
    ["Single File Analysis", "Compare Recordings", "Batch Processing", "Historical Dashboard"],
)
def test_each_mode_renders(mode):
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    at.sidebar.radio[0].set_value(mode).run()
    assert not at.exception, at.exception
