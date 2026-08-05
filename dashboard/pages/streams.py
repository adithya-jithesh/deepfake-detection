"""Streams hub: what the five streams are, and the way into each one.

A directory, not a control panel. The hub used to carry a full copy of every
visual stream's architecture controls, which put the same four widgets in two
places and meant a number could be changed here without ever seeing what it did.
Configuration now lives on the Visual page beside the run it affects, and this
page keeps only the two decisions that are genuinely about the set rather than
about one model: which streams fusion includes, and which one to open.

The settings still live in session_state via dashboard/lib/stream_pages.py, so a
subpage opens with whatever was set last.
"""
import sys
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st

from dashboard.lib import stream_pages
from dashboard.lib.stream_spec import STREAMS

st.title("Detectors")
st.caption(STREAMS["note"])

stream_pages.render_inherited_clip(st)

st.subheader("Visual")
st.caption("Three artifact-focused backbones over the same face-crop sequence, never audio. "
           "Toggle decides what fusion reads; open one to configure and run it.")

for key, (name, backbone) in stream_pages.VISUAL_MODELS.items():
    current = stream_pages.settings(key)
    row = st.container(border=True)
    toggle, label, config, action = row.columns([1, 4, 4, 1], vertical_alignment="center")
    current["enabled"] = toggle.toggle("In fusion", value=bool(current["enabled"]),
                                       key=f"hub_{key}_enabled", label_visibility="collapsed",
                                       help="Include this stream in the fusion input.")
    label.markdown(f"**{name}**")
    label.caption(f"`{backbone}`")
    # A read-only echo, not a control. The hub says what each stream is set to;
    # changing it happens next to the forward pass it changes.
    config.caption(f"{current['temporal']}  ·  hidden {current['hidden']}  ·  "
                   f"dim {current['dim']}  ·  {'frozen' if current['freeze'] else 'trainable'}")
    # A button rather than a page_link: the subpage shows one backbone at a time,
    # so which one you clicked has to travel with you. st.switch_page cannot run
    # from a widget callback, hence the plain if.
    if action.button("Open", key=f"hub_{key}_open", width="stretch",
                     icon=":material/arrow_forward:"):
        st.session_state["visual_backbone"] = key
        st.switch_page("pages/stream_visual.py")

st.subheader("Audio-Visual")
st.caption("Both compare the two tracks by cross-attention rather than classifying either one. "
           "Neither pair of encoders is built.")

row = st.container(border=True)
label, action = row.columns([9, 1], vertical_alignment="center")
label.markdown("  \n".join(
    f"**{name}** · {encoders} · Stage {stage}"
    for name, encoders, stage in stream_pages.CROSS_MODAL.values()))
if action.button("Open", key="hub_crossmodal_open", width="stretch",
                 icon=":material/arrow_forward:"):
    st.switch_page("pages/audiovisual.py")

st.subheader("What fusion will see")
enabled = stream_pages.enabled_streams()
dims = [stream_pages.settings(key)["dim"] for key in enabled]
if enabled:
    st.code(" + ".join(f"{stream_pages.VISUAL_MODELS[k][0]} [{d}]" for k, d in zip(enabled, dims))
            + f"  ->  [{sum(dims)}]", language="text")
    st.caption(f"{len(enabled)} of {len(stream_pages.VISUAL_MODELS)} visual streams, "
               f"concatenated to {sum(dims)}. The two cross-modal streams add to this from "
               "Stage 4. Which streams to keep is a Stage-7 ablation result, not a decision "
               "to make here.")
else:
    st.warning("Every visual stream is off, so fusion would have no visual evidence at all.")
