"""Overview: the landing page.

Prose, deliberately. This page exists to explain the idea to someone who has not
seen the project, and an idea explained in tables and bullet lists reads as a
specification rather than an argument. The specification is the Documentation
page; this one says why the system is shaped the way it is, and what is actually
built.

It is also the one place that states the "no training here" rule, so the other
pages do not each repeat it.

Static by construction: no model loads, no decoding, no data/ access, so it opens
instantly and is safe as the default page.
"""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

# app.py sets layout="wide" because the Preprocessing page needs the room for its
# 8-per-row frame grids, and Streamlit has no per-page override. This page is
# entirely prose, and prose set across 1200px is genuinely hard to read, so it
# renders inside one bounded column. Left-aligned with a wide right margin rather
# than centred: it reads as an editorial column instead of a narrow box floating
# in the middle of the screen.
body, _ = st.columns([5, 3], gap="large")

with body:
    st.title("Audio-Visual Deepfake Detection")

    st.markdown("""
Most of FakeAVCeleb is not the kind of deepfake people picture. Only about a fifth of its clips are
face swaps, where the whole face is synthetic and the blending seams and colour drift are there to
be found. Nearly three quarters are lip-sync repaints, where genuine video has had its mouth region
redrawn to match new audio, and a few hundred are voice clones where the video was never touched at
all. A detector trained to notice manufacturing residue does well on the first group and steadily
worse on the rest, because there is steadily less residue to notice.

What those manipulations cannot repair is agreement between the two tracks. A real recording
captures one physical event twice, as light off a moving mouth and as the sound that mouth made,
and synthesis breaks the correspondence in a way that survives compression and resolution loss. So
this project runs artifact detectors and cross-modal detectors side by side: three visual backbones
over the face crops, and two streams that compare the tracks against each other rather than judging
either one alone. There is no standalone audio classifier, because whether a voice matches a mouth
is a more answerable question than whether a voice sounds synthetic.

Every stream hands fusion a 256-dimensional embedding instead of a score, and fusion learns from
the five together. That is the point of the design. Averaging five scores cannot express "the
pixels look clean but the mouth and the audio disagree", which is precisely the case three quarters
of the dataset presents.

Preprocessing is built, and it is shared: the same functions run in the batch pipeline and in this
dashboard, so the tensors you step through here are the tensors a model receives. Two of the three
visual backbones are trained. On the held-out test split of 300 clips, EfficientNet-B0 scores 0.977
accuracy and 0.996 AUC, and Xception 0.943 and 0.990, both measured against the video track's
authenticity rather than the clip label. DINOv3 is wired but has no trained weights yet. The
lip-sync and emotion streams, fusion and explainability are designed and not built.

Start on Preprocessing. Pick a clip or upload a video, then step through the visual and audio tabs,
where each stage is a toggle applied on top of the last. Detectors picks the result up: Visual walks
one clip through one backbone a stage at a time, and Audio-Visual holds the two cross-modal
streams. Fusion and Explainability are locked, and each says what unlocks it. Documentation is the
reference for how any of it works.
""")

    st.info("Nothing in this dashboard trains a model or writes to `data/processed/`. Training runs "
            "elsewhere as a background script or a Kaggle run, tracked in W&B; what comes back here "
            "is a checkpoint the detector pages can load.")
