"""The Visual page has to say which label its prediction answers to.

A visual stream is trained on the video track's authenticity, not the clip
label, so on a RealVideo-FakeAudio clip a low fake probability is the correct
answer to a clip the dataset calls fake. The page used to show that number
beside a card reading "label fake" and explain neither, which reads as an
inverted model. These tests pin the explanation, not the layout.
"""
import json

import pytest
from streamlit.testing.v1 import AppTest

from preprocessing.dataset import VISUAL_FAKE_TYPES


def _render(row, metrics=None, tmp_path=None):
    """Render just the two widgets, through a tiny host script."""
    script = f"""
import streamlit as st
from dashboard.lib import stream_ui
stream_ui.render_label_context(st, {row!r})
"""
    if metrics is not None:
        ckpt = tmp_path / "best.pt"
        ckpt.write_bytes(b"")
        (tmp_path / "test_metrics.json").write_text(json.dumps(metrics))
        script += f"stream_ui.render_checkpoint_metrics(st, {str(ckpt)!r})\n"
    at = AppTest.from_string(script, default_timeout=30).run()
    assert not at.exception, at.exception
    return at


def test_voice_clone_is_explained_rather_than_looking_like_a_bug():
    """RealVideo-FakeAudio: clip labelled fake, video genuine, low score correct."""
    at = _render({"label": 1, "manipulation_type": "RealVideo-FakeAudio"})
    said = " ".join(i.value for i in at.info)
    assert "right answer" in said
    assert "lip-sync" in said, "the page should say which stream does catch it"


def test_a_fake_video_gets_no_mismatch_notice():
    """Both labels agree here, so there is nothing to explain and no box."""
    at = _render({"label": 1, "manipulation_type": "FakeVideo-FakeAudio"})
    assert not at.info


def test_both_labels_are_shown_side_by_side():
    at = _render({"label": 1, "manipulation_type": "RealVideo-FakeAudio"})
    shown = {m.label: m.value for m in at.metric}
    assert shown["Video track"] == "real"     # what the stream predicts
    assert shown["Whole clip"] == "fake"      # what the dataset records


@pytest.mark.parametrize("mtype", VISUAL_FAKE_TYPES)
def test_every_fakevideo_type_reads_as_a_fake_video_track(mtype):
    at = _render({"label": 1, "manipulation_type": mtype})
    assert {m.label: m.value for m in at.metric}["Video track"] == "fake"


def test_metrics_box_shows_every_requested_number(tmp_path):
    metrics = {"split": "test", "n_clips": 300, "accuracy": 0.99, "auc_roc": 0.998,
               "precision": 1.0, "recall": 0.991, "f1": 0.995, "eer": 0.005,
               "confusion_matrix": [[85, 0], [2, 213]]}
    at = _render({"label": 1, "manipulation_type": "FakeVideo-FakeAudio"},
                 metrics=metrics, tmp_path=tmp_path)
    shown = {m.label: m.value for m in at.metric}
    for label in ("Accuracy", "AUC-ROC", "Precision", "Recall", "F1", "EER"):
        assert label in shown, label
    assert shown["AUC-ROC"] == "0.998"
    assert shown["EER"] == "0.005"
    # Rounding to three places must not turn 0.99 into a claim of 1.000.
    assert shown["Accuracy"] == "0.990"


def test_a_metric_the_run_did_not_produce_reads_as_unavailable(tmp_path):
    """A one-class split leaves AUC and EER undefined; the box must not invent them."""
    metrics = {"split": "test", "n_clips": 300, "accuracy": 0.99, "precision": 1.0,
               "recall": 0.991, "f1": 0.995, "confusion_matrix": [[85, 0], [2, 213]]}
    at = _render({"label": 1, "manipulation_type": "FakeVideo-FakeAudio"},
                 metrics=metrics, tmp_path=tmp_path)
    shown = {m.label: m.value for m in at.metric}
    assert shown["AUC-ROC"] == "n/a" and shown["EER"] == "n/a"


def test_metrics_box_names_the_split_it_measured(tmp_path):
    """Validation numbers are optimistic; the page has to say which it is showing."""
    metrics = {"split": "test", "n_clips": 300, "accuracy": 0.99, "auc_roc": 0.998,
               "precision": 1.0, "recall": 0.991, "f1": 0.995, "eer": 0.005,
               "confusion_matrix": [[85, 0], [2, 213]]}
    at = _render({"label": 1, "manipulation_type": "FakeVideo-FakeAudio"},
                 metrics=metrics, tmp_path=tmp_path)
    body = " ".join(m.value for m in at.markdown)
    assert "test split" in body and "300 clips" in body
