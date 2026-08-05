"""Shared state and controls for the Streams section.

The section is a hub plus three subpages. The hub (dashboard/pages/streams.py)
gives quick control over all three streams at once; each subpage takes one stream
and walks a clip through it step by step. Both need the same architecture
controls and the same idea of which streams are enabled, so both come from here.

Configuration is stored in plain session_state dicts (`stream_cfg_<key>`) rather
than read off the widgets. Streamlit discards widget state for widgets that were
not rendered on the current run, so a hub setting would reset itself the moment
you navigated to a subpage and back. The dicts survive; the widgets initialise
from them and write back.

dashboard/lib/sticky.py applies the same rule to the other two things that cross
pages: the Preprocessing page's frame count and audio window, and each backbone's
last run. Anything read on a page other than the one whose widget wrote it
belongs in one of these stores.
"""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

from dashboard.lib import sticky
from models.streams.common.config import (
    StreamConfig, DINOV3, EFFICIENTNET_B0, XCEPTION,
)

# Label -> (temporal_type, bidirectional), the three ways to collapse a frame
# sequence into one clip vector.
TEMPORAL = {"BiLSTM": ("lstm", True), "GRU": ("gru", True), "Mean-pool": ("mean", False)}

# The three visual backbones, in the order the Documentation page introduces
# them. Each is the same module with a different backbone name.
VISUAL_MODELS = {
    "xception": ("Xception", XCEPTION),
    "efficientnet": ("EfficientNet-B0", EFFICIENTNET_B0),
    "dinov3": ("DINOv3 (ViT-S/16)", DINOV3),
}

DEFAULTS = {"enabled": True, "temporal": "BiLSTM", "hidden": 256, "dim": 256, "freeze": True}

# How each backbone reduces its per-frame output to one vector. Not a tuning
# choice and not exposed as a control: DINOv3 must pool over the CLS token, and
# the trained checkpoints were written under these values. Building a stream
# with the wrong one still loads every tensor -- the shapes match either way --
# and then quietly computes a different vector than the one that was trained.
GLOBAL_POOL = {"xception": "avg", "efficientnet": "avg", "dinov3": "token"}

# Only the visual streams are configurable: the cross-modal encoders are Stage
# 4 and 5, so there is nothing yet to configure for them.
CROSS_MODAL = {
    "lipsync": ("Lip-Sync", "AV-HuBERT + Whisper", 4),
    "emotion": ("Emotion", "HSEmotions + Wav2Vec2", 5),
}


def settings(key: str) -> dict:
    """The stored architecture settings for one model, created on first use."""
    return st.session_state.setdefault(f"stream_cfg_{key}", dict(DEFAULTS))


def build_config(key: str) -> StreamConfig:
    """A StreamConfig from the stored settings, ready to build.

    pretrained=False because no weights are downloaded here; a trained checkpoint
    is loaded afterwards when one exists. grad_checkpointing off because it only
    saves memory during a backward pass, and there is never one in this app.

    num_frames follows the Preprocessing page's slider rather than the config
    default, so the sequence a stream reads here is the sequence that page just
    showed you. The batch pipeline fixes it at 16.
    """
    current = settings(key)
    temporal_type, bidirectional = TEMPORAL[current["temporal"]]
    return StreamConfig(
        stream_name=key, backbone_name=VISUAL_MODELS[key][1], pretrained=False,
        temporal_type=temporal_type, temporal_bidirectional=bidirectional,
        temporal_hidden=int(current["hidden"]), common_dim=int(current["dim"]),
        freeze_backbone=bool(current["freeze"]), grad_checkpointing=False,
        global_pool=GLOBAL_POOL[key],
        frame_chunk_size=0, num_frames=int(sticky.clip_settings()["n_frames"]),
    )


def render_locked_architecture(container, key: str) -> dict:
    """The architecture, shown and not editable.

    These four were sliders once, which was a trap rather than a feature. Every
    trained checkpoint was written under exactly these values, so moving any of
    them produced a model whose shapes no longer matched the weights you were
    about to load, and the page happily ran the mismatch. There is also nothing
    to learn from the result: an untrained architecture's forward pass says
    nothing about whether the architecture is good.

    They stay in the settings store rather than becoming literals here, because
    build_config still reads them and a later stage may want to sweep them from a
    script. This function is the reason the values no longer drift.
    """
    current = settings(key)
    c1, c2 = container.columns(2)
    c1.caption(f"Temporal model  ·  **{current['temporal']}**")
    c1.caption(f"Temporal hidden  ·  **{current['hidden']}**")
    c2.caption(f"Embedding dim  ·  **{current['dim']}**")
    c2.caption(f"Backbone  ·  **{'frozen' if current['freeze'] else 'trainable'}**")
    container.caption("Fixed to match the trained checkpoints. Changing any of these would "
                      "reshape the model so the weights no longer fit it.")
    return current


def enabled_streams() -> list[str]:
    """Keys of the visual streams currently marked for inclusion in fusion."""
    return [key for key in VISUAL_MODELS if settings(key)["enabled"]]


def inherited_clip():
    """(clip_id, absolute path) of the clip chosen on the Preprocessing page, or None.

    Running a stream means one forward pass over one clip, and the clip you want
    is invariably the one you were just inspecting. Reading the Preprocessing
    page's selection instead of rendering a second picker also means an uploaded
    video flows straight through, and there is only one place a clip is chosen.
    """
    row = st.session_state.get("pp_row")
    path = st.session_state.get("pp_video_path")
    if not row or not path:
        return None
    return row.get("clip_id", "clip"), str(path)


def render_inherited_clip(container) -> str | None:
    """Show the inherited clip read-only; return its path, or None."""
    clip = inherited_clip()
    if clip is None:
        container.info("No clip selected. Choose one on the **Preprocessing** page (a dataset "
                       "clip or your own upload) and it appears here.")
        return None
    clip_id, path = clip
    container.caption(f"Clip inherited from the Preprocessing page: **{clip_id}**")
    return path
