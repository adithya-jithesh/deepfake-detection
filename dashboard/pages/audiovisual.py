"""The two cross-modal streams, as tabs of one page.

Lip-sync and emotion are the same mechanism twice. One modality asks the
questions, the other supplies the evidence, and how cleanly the evidence answers
is the signal. Only the pairing differs: audio against mouth motion, voice
against facial expression. Two sidebar entries implied two unrelated sections,
so they sit side by side here instead, and switching between them is a tab rather
than a page load.

The clip and its settings are shared, and both tabs read faces and mouths from
the same cached detection pass, so the second tab costs no extra decoding.

Note that st.tabs runs both bodies on every rerun, which is why cross_modal.render
returns instead of calling st.stop().
"""
import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

from dashboard.lib import cross_modal
from dashboard.lib.stream_spec import LIPSYNC_STREAM, EMOTION_STREAM

st.title("Audio-Visual")
st.caption("Two streams that compare the two tracks against each other rather than classifying "
           "either one. Neither pair of encoders is built yet.")

lipsync, emotion = st.tabs(["Lip-Sync", "Emotion"])

with lipsync:
    cross_modal.render(st, LIPSYNC_STREAM, key="lipsync", video_source="mouths")

with emotion:
    cross_modal.render(st, EMOTION_STREAM, key="emotion", video_source="faces")
