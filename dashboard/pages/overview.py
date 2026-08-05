"""Overview: the landing page.

Says what the problem is, what the system produces, and what is built. How
anything works belongs on the Documentation page; this page links there instead
of explaining it twice.

This is also the one place that states the "no training here" rule, so the other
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
# almost entirely prose, and prose set across 1200px is genuinely hard to read, so
# everything renders inside one bounded column. Left-aligned with a wide right
# margin rather than centred: it reads as an editorial column instead of a narrow
# box floating in the middle of the screen.
body, _ = st.columns([5, 3], gap="large")

with body:
    st.title("Audio-Visual Deepfake Detection")
    st.caption("Three detection principles over one clip: visual artifacts, audio-visual "
               "synchrony, and audio-visual affect.")

    st.header("The problem")
    st.markdown("""
"Deepfake" is not one thing, and the kinds hide in different places.

| Family | Methods | Clips | Where the evidence is |
|---|---|---|---|
| **Face swap** | `fsgan`, `faceswap` | 4,694 | In the pixels. The whole face is synthetic. The tractable case. |
| **Lip-sync repaint** | `wav2lip` | 15,872 | Barely in the pixels. Only the mouth is repainted, and compression erases most of it. |
| **Voice clone** | `rtvc` | 500 | Nowhere in the pixels. The video track is genuine. |

What the last two cannot repair is agreement between the two tracks. A real recording captures one
physical event twice, as light off a moving mouth and as the sound that mouth made, and synthesis
breaks that correspondence in a way compression does not. So alongside the artifact detectors this
system measures disagreement between face and voice, which is why it has no standalone audio
classifier.
""")

    st.header("What preprocessing produces")
    st.code("""faces  [16, 3, 224, 224]   ->  visual streams, emotion stream
mouth  [16, 3,  96,  96]   ->  lip-sync stream
audio  [16, 5600]          ->  lip-sync stream, emotion stream""", language="text")
    st.markdown("""
All three are indexed by the **same 16 timestamps**, so frame *i* and audio window *i* describe the
same instant. Each of the five streams then emits a 256-dimensional embedding rather than a score,
so fusion can represent "artifact evidence is weak but synchrony evidence is strong". That
conjunction is what no weighted average of five scores can express.
""")

    st.header("Status")
    st.markdown("""
| Component | State |
|---|---|
| Preprocessing | Built. Shared functions in `preprocessing/ops/`, called by both the batch pipeline and this dashboard. |
| Manifests and splits | Built. Identity-disjoint, verified by `verify_splits.py`. |
| Visual stream module | Built. EfficientNet-B0, Xception and DINOv3 all wired. |
| Training | Not written. |
| Lip-sync and emotion streams | Designed. Stages 4 and 5. |
| Fusion, evaluation, explainability | Designed. Stages 6, 7 and 10. |
""")
    st.caption("An earlier build of the visual stream reached test accuracy 0.963 and AUC 0.994 "
               "in-distribution. The crop has changed since then, so that is the bar to re-clear "
               "rather than a current result.")

    st.header("Where to go")
    st.markdown("""
**Preprocessing** is the working page: pick a clip or upload a video, then step through the visual
and audio tabs to the exact tensor a model receives.

**Streams** picks that tensor up, with a page per stream that walks one clip through the model a
stage at a time. **Audio-Visual** holds the two cross-modal streams.

**Fusion** and **Explainability** are locked, and each says what unlocks it. **Documentation**
covers how every step works.
""")
    st.info("Nothing in this dashboard trains a model or writes to `data/processed/`. Training runs "
            "elsewhere as a background script or a Kaggle run, tracked in W&B; what comes back here "
            "is a checkpoint the Streams pages can load.")
