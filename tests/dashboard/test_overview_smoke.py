from streamlit.testing.v1 import AppTest

# The Overview page is the landing page: the problem, what preprocessing hands
# over, an honest build status, and where to go next. It is deliberately short,
# and the architecture diagram it used to carry has been taken off it. The
# in-depth reference lives on the Documentation page (see
# test_documentation_smoke.py).
# Overview must stay static, no model loads, no decoding, no data/ access.

def _page():
    at = AppTest.from_file("dashboard/pages/overview.py", default_timeout=30).run()
    assert not at.exception
    return at


def test_overview_has_the_four_landing_sections():
    headers = [h.value for h in _page().header]
    assert headers == ["The problem", "What preprocessing produces", "Status", "Where to go"]


def test_overview_carries_no_images():
    """The diagram was removed to keep the landing page short. It lives in the README."""
    assert not _page().get("imgs")


def test_overview_carries_the_tensor_contract():
    contract = " ".join(c.value for c in _page().code)
    assert "faces  [16, 3, 224, 224]" in contract
    assert "mouth  [16, 3,  96,  96]" in contract
    assert "audio  [16, 5600]" in contract


def test_overview_states_build_status_without_overclaiming():
    body = " ".join(m.value for m in _page().markdown)
    # The streams are named, but training is stated as not written, the honest
    # status is the point of the section.
    assert "EfficientNet-B0" in body and "Xception" in body and "DINOv3" in body
    assert "Not written" in body


def test_overview_points_at_the_documentation_page():
    body = " ".join(m.value for m in _page().markdown)
    assert "Documentation" in body


def test_overview_is_static_and_touches_no_data():
    # No selector, no manifest read: the page must not populate the dataset
    # registry that the Preprocessing page owns.
    assert "ds_registry" not in _page().session_state
