from streamlit.testing.v1 import AppTest

# The Overview page is the landing page, and it is prose: why the system is
# shaped the way it is, and what is actually built. The specification (tensor
# shapes, per-step mechanics) lives on the Documentation page, so these tests
# check the argument and the honesty of the status rather than any layout.
# Overview must stay static: no model loads, no decoding, no data/ access.


def _page():
    at = AppTest.from_file("dashboard/pages/overview.py", default_timeout=30).run()
    assert not at.exception
    return at


def _body():
    return " ".join(m.value for m in _page().markdown)


def test_overview_is_prose_not_a_specification():
    """Tables, headers and code blocks belong to Documentation, not the landing page."""
    at = _page()
    assert not at.header, [h.value for h in at.header]
    assert not at.code, [c.value for c in at.code]
    assert not at.get("imgs")


def test_overview_makes_the_cross_modal_argument():
    """The whole design rests on it, so the page has to actually say why."""
    body = _body()
    assert "lip-sync" in body.lower()
    # The reason there is no standalone audio classifier is a decision worth stating.
    assert "no standalone audio classifier" in body


def test_overview_states_build_status_without_overclaiming():
    body = _body()
    # The earlier result is quoted with the reason it no longer counts.
    assert "0.994" in body and "bar to re-clear" in body
    assert "Training is not written" in body


def test_overview_points_at_every_live_page():
    body = _body()
    for page in ("Preprocessing", "Detectors", "Audio-Visual", "Documentation"):
        assert page in body, page


def test_overview_is_static_and_touches_no_data():
    # No selector, no manifest read: the page must not populate the dataset
    # registry that the Preprocessing page owns.
    assert "ds_registry" not in _page().session_state
