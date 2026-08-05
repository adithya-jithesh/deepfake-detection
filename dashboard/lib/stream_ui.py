"""Reusable Streamlit pieces for the stream pages: weights, and disabled model boxes.

The dashboard does not train (PROJECT_OVERVIEW.md section 7). It never did, and
it no longer offers to: the Train tab that used to emit a background-trainer
command is gone, because a command builder is not a training feature and having
one here suggested the section was where training lived. Runs happen on Kaggle
or a GPU box and are tracked in W&B. What comes back is a checkpoint, and this
module is where a page picks one.

Everything that renders a *model running* now lives on the per-stream subpages,
which show the forward pass step by step rather than reporting one number.
"""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dashboard.lib import checkpoints
from preprocessing.dataset import VISUAL_FAKE_TYPES


def render_checkpoint_picker(st, stream_name: str, ns: str, store: dict | None = None
                             ) -> Path | None:
    """Choose trained weights for a stream. Returns the chosen file, or None.

    None means untrained random weights, which is the honest default until a
    training run comes back: nothing on disk is a normal state, not an error.

    `store` is a sticky.run_state dict. When given, the selection survives a page
    switch, which Streamlit would otherwise reset by discarding the widget state.
    A remembered file that has since left the disk drops back to untrained.
    """
    found = checkpoints.discover(stream_name)
    labels = {checkpoints.UNTRAINED: None} | {p.name: p for p in found}

    names = list(labels)
    remembered = (store or {}).get("ckpt_choice")
    index = names.index(remembered) if remembered in names else 0

    c1, c2 = st.columns([2, 3])
    choice = c1.selectbox("Checkpoint", names, index=index, key=f"{ns}_ckpt",
                          help=f"Files under `checkpoints/{stream_name}/`, newest first.")
    reference = c2.text_input(
        "or a W&B artifact", key=f"{ns}_wandb", value=(store or {}).get("wandb_ref", ""),
        placeholder="entity/project/name:v0",
        help="Pulled with the W&B API and cached under checkpoints/_wandb/. "
             "Takes precedence over the selection on the left.")
    if store is not None:
        store.update(ckpt_choice=choice, wandb_ref=reference)

    if reference.strip():
        try:
            with st.spinner("Downloading artifact…"):
                path = checkpoints.from_wandb(reference.strip())
            st.caption(f"Pulled `{path.name}` from `{reference.strip()}`.")
            return path
        except Exception as e:
            st.error(f"Could not pull that artifact: {e}")
            return None

    path = labels[choice]
    if path is None:
        if not found:
            st.caption(f"No checkpoints under `checkpoints/{stream_name}/`. The weights are "
                       "random, so the probability below is a plumbing check and not a "
                       "detection.")
        return None

    info = checkpoints.describe(path)
    if info["error"]:
        st.error(f"`{path.name}` could not be read: {info['error']}")
        return None
    detail = f"{info['tensors']} tensors"
    if info["config"]:
        detail += f"  ·  saved config: `{info['config']}`"
    st.caption(f"`{path}`  ·  {detail}")
    return path


def report_load(st, report: dict):
    """Say what the checkpoint did to the model. Silence would be worse than noise."""
    if report["clean"]:
        st.success(f"Loaded {report['matched']} tensors. The checkpoint matches this "
                   "architecture exactly.")
        return
    st.warning(
        f"Loaded {report['matched']} tensors, but the checkpoint does not match this "
        "configuration, so part of the model is still randomly initialised. Set the "
        "controls above to the architecture it was trained with.")
    if report["mismatched"]:
        lines = "\n".join(f"{name}: checkpoint {have} vs model {want}"
                          for name, have, want in report["mismatched"][:8])
        st.code(lines, language="text")
    for label, keys in (("missing from the file", report["missing"]),
                        ("in the file but not the model", report["unexpected"])):
        if keys:
            st.caption(f"{len(keys)} tensors {label}: `{', '.join(keys[:4])}`"
                       f"{' …' if len(keys) > 4 else ''}")


def render_disabled_model_box(st, name: str, role: str, note: str, key: str):
    """An encoder that is not built yet, shown as the box it will become.

    Greyed rather than absent, because the shape of the stream is the point of
    the page even before the weights exist.
    """
    with st.container(border=True):
        head, cfg = st.columns([1, 2])
        with head:
            st.markdown(f"### {name}")
            st.caption(role)
        with cfg:
            c1, c2 = st.columns(2)
            c1.selectbox("Weights", ["(not downloaded)"], key=f"{key}_weights", disabled=True)
            c2.slider("Embedding dim", 128, 512, 256, step=64, key=f"{key}_dim", disabled=True)
            st.button("Run encoder", key=f"{key}_run", disabled=True, help=note,
                      width="stretch")
        st.caption(note)


def render_label_context(st, row: dict | None):
    """What ground truth the visual stream's prediction is answerable to.

    A visual stream is trained on the VIDEO TRACK's authenticity, not the clip
    label: preprocessing/dataset.py maps FakeVideo-* to 1 and RealVideo-* to 0,
    because a stream that never hears the audio cannot be asked about it. The two
    disagree on every RealVideo-FakeAudio clip, where a cloned voice sits over
    untouched video: the clip is labelled fake, and a visual stream answering
    "real" is correct.

    Without this box that reads as the model being wrong, or the labels being
    inverted, which is exactly the conclusion the page invited before.
    """
    if not row:
        return
    mtype = row.get("manipulation_type") or "unknown"
    clip_fake = int(row.get("label", 0)) == 1
    visual_fake = mtype in VISUAL_FAKE_TYPES

    with st.container(border=True):
        st.markdown("**What this prediction is answerable to**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Video track", "fake" if visual_fake else "real",
                  help="What this stream is trained to predict: FakeVideo-* is fake, "
                       "RealVideo-* is real.")
        c2.metric("Whole clip", "fake" if clip_fake else "real",
                  help="The dataset's clip label, counting audio as well.")
        c3.metric("Manipulation", mtype)

    if clip_fake and not visual_fake:
        st.info(
            f"**This clip is labelled fake, and a low fake probability here is the right "
            f"answer.** `{mtype}` means the audio was replaced and the video was never "
            f"touched, so there is nothing for a visual stream to find. Catching it is the "
            f"lip-sync and emotion streams' job, which is why they exist.")


def render_checkpoint_metrics(st, checkpoint):
    """Held-out metrics for the loaded checkpoint, measured by evaluate_stream.

    Read from disk rather than computed here: these are a 300-clip pass and this
    page holds one clip. Falls back to the validation metrics stored inside the
    checkpoint, labelled as such, because validation selected the checkpoint and
    therefore cannot be an unbiased estimate of anything.
    """
    import torch
    from evaluation.evaluate_stream import load_metrics

    metrics, source, n_clips = load_metrics(checkpoint, "test"), "test", None
    if metrics is not None:
        n_clips = metrics.get("n_clips")
    else:
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except Exception:
            return
        metrics, source = state.get("val_metrics"), "validation"
        if not metrics:
            return

    with st.container(border=True):
        st.markdown(f"**Held-out performance**  ·  {source} split"
                    + (f", {n_clips} clips" if n_clips else ""))
        cols = st.columns(6)
        for col, (label, key, helptext) in zip(cols, (
                ("Accuracy", "accuracy", "Fraction of clips called correctly at threshold 0.5."),
                ("AUC-ROC", "auc_roc", "Threshold-free ranking quality. This is what selects the "
                                       "checkpoint, because it does not depend on where 0.5 falls."),
                ("Precision", "precision", "Of the clips called fake, how many were."),
                ("Recall", "recall", "Of the fake clips, how many were caught."),
                ("F1", "f1", "Harmonic mean of precision and recall."),
                ("EER", "eer", "Equal error rate: the rate where false accepts and false rejects "
                               "meet. Lower is better, and unlike the four to its left it does "
                               "not depend on the 0.5 threshold."))):
            value = metrics.get(key)
            col.metric(label, "n/a" if value is None else f"{float(value):.3f}", help=helptext)

        cm = metrics.get("confusion_matrix")
        if cm:
            (tn, fp), (fn, tp) = cm
            st.caption(f"Confusion matrix: {tp} fake caught, {fn} missed, "
                       f"{tn} real passed, {fp} real wrongly flagged. "
                       f"Fake here means a fake VIDEO track.")
        if source == "validation":
            st.caption("Validation selected this checkpoint, so these numbers are optimistic. "
                       "Run `python -m evaluation.evaluate_stream --stream <name>` for the "
                       "held-out test split and this box switches to it.")
