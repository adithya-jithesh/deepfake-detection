# Handoff — Audio-Visual Deepfake Detection

## What this project is
A deepfake detector for **FakeAVCeleb v1.2** that applies three detection principles to each
clip — visual artifacts, audio-visual synchrony, audio-visual affect — via **five streams** that
each emit an *embedding* (not a score), combined by **feature-level fusion**.
`docs/PROJECT_OVERVIEW.md` is the single source of truth (architecture, data, constraints, build
order); `README.md` is the operational quickstart. Stage plans live in `docs/stage-N-plan.md`.

Key design invariants (don't relitigate — §7/§14 of the overview):
- Streams hand embeddings to fusion, never scores.
- No standalone audio-only stream — the fake hides in cross-modal *mismatch*.
- **Identity-disjoint splits**, built once by `build_splits.py`; never re-split downstream.
- Val/test are **1:3 real:fake** (decided), so all metrics compare against that ratio.
- The dashboard **never trains** — training is a background script (Kaggle / GPU box), tracked in
  W&B; what returns is a checkpoint.
- Visual streams judge the **video track's** authenticity, so `RealVideo-FakeAudio` is correctly
  "real" to them.

## Where things stand (ahead of what the docs say)
`PROJECT_OVERVIEW.md` §14 still reads "Training: not written" — **that's stale**. Reality from the
git log + checkpoints:

| Component | State |
|---|---|
| Preprocessing (Stage 1) | Built. Shared pure ops in `preprocessing/ops/`, used by pipeline + dashboard. 5-point alignment removed. |
| Face detectors | MTCNN (default) + **YuNet** (vendored ONNX at `checkpoints/yunet/`), selectable. |
| Visual streams (Stage 2) | **Trained.** EfficientNet-B0: acc **0.977**, AUC **0.996**, F1 0.984, EER 0.018. Xception: acc **0.943**, AUC **0.990**. Checkpoints in `checkpoints/{efficientnet,xception}/best.pt` with `test_metrics.json`. |
| DINOv3 | Recently **dropped** (commit `21bd914`). Note: `dashboard/lib/stream_spec.py:18` still names it in the Visual blurb — a stale string worth cleaning. |
| Lip-sync / Emotion (Stages 4–5) | Designed, not built. Dashboard shows the real inputs + planned mechanism. |
| Fusion / Evaluation / Explainability (6, 7, 10) | Locked in the dashboard; designed, not built. |

## Uncommitted work in progress ⚠️
Two modified, **uncommitted, untested** files — this is the live edit:

1. **`dashboard/lib/inference.py`** — adds `test_split_clips()` (held-out test manifest as
   `(clip_id, path, visual_label)`) and `predict_clip_prob()` (forward one clip → P(video track
   fake)).
2. **`dashboard/pages/stream_visual.py`** — adds a **"Run the whole test split"** expander:
   batch-sweeps the held-out split through the loaded checkpoint, accumulating a TP/FP/TN/FN tally
   across passes with a sequential offset, and renders a confusion matrix + recall/specificity.
   Also adds a **zero-tensors-matched** error (a foreign checkpoint that loads no weights leaves
   the net at random init) and trims a stale "logit (dev head)" line from the shape ladder.

**Next actions for whoever picks this up:**
- Run the dashboard and exercise the new batch expander end-to-end (`streamlit run
  dashboard/app.py` → Streams → Visual → load a checkpoint → run a small batch).
- Run the suite: `pytest tests/` (there's no test for the new batch path yet — consider one).
- Commit. **Note:** no Claude attribution on commits/PRs in this repo.

## Setup / running (from README)
- `uv sync --extra cu130` (GPU) **or** `--extra cpu` — exactly one, never both.
- **Activate `.venv` and use plain `python`.** A bare `uv run python …` silently re-syncs to CPU
  torch — always pass the extra to `uv run`, or just activate.
- Dashboard: `uv run streamlit run dashboard/app.py`.
- Trainer: `training/train_visual_stream.py`. A landed constraint: it must **save config as a plain
  dict** (dashboard loads checkpoints `weights_only=True`).

## The one open decision that moves numbers
§5/§14 flags a contradiction that's since been **decided 1:3 in every split** — but be aware every
reported precision/recall/F1 depends on that ratio. The AUC-0.994 "bar" from the pre-reset build
was also measured under 1:3, so the new 0.996 EfficientNet number is a like-for-like re-clear of it.
