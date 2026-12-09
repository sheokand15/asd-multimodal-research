# Architecture

Diagram source: [`architecture.mmd`](architecture.mmd) (Mermaid).

```mermaid
%% see architecture.mmd for the maintained copy
flowchart LR
  B[Move4AS] --> D[Audit] --> G[Motion] & H[EEG]
  G <-.->|cue pairing| H
  G & H --> N[Early] & O[Intermediate / SEF-Net] & P[Late]
  N & O & P --> Q[Autistic vs non-autistic, participant-level CV]
```

## Components

| Component | Module | Input | Output | Notes / adaptations |
|---|---|---|---|---|
| Safe extraction | `scripts/prepare_datasets.py` | `Dataset/28296518.zip` | `Dataset/Move4AS/`, manifest | CRC test, path-traversal guard, idempotent, never touches the original archive |
| Download / verify | `scripts/download_move4as.py` | figshare API | `move4as_download_manifest.json` | size + MD5 against the API, Range resume, bounded retries, host allow-list |
| Preprocessing | `src/data/move4as.py`, `scripts/build_move4as.py` | `.mat` blocks | trial tensors and features, `alignment.csv` | per-recording / per-trial operations only (no statistics shared between people) |
| **Skeleton MAE** | `src/models/mae.py` | (N,T,V,C) + valid mask | encoder checkpoints, embeddings | temporal-patch tokens (4 frames x all joints), mask ratio 0.5, loss on masked and recorded coordinates only |
| **PoseFormerV2 adapter** | `src/models/poseformer.py` | (N,T,V,C) | logits / embedding | spatial joint Transformer + low-frequency DCT tokens + a few time-domain tokens fused by a temporal Transformer. The official model is a 17-joint 2D-to-3D lifter whose weights do not fit this skeleton, so this re-implements its ideas; it is **not** an exact reproduction. |
| **CTR-GCN** | `src/models/ctrgcn.py` | (N,T,V,C) | logits / embedding | official CTRGC, unit_gcn (3 subsets) and multi-scale TCN kept; depth 10 -> 4, width 64 -> 32, Move4AS 21-segment graph, one person |
| **EEG** | `src/models/eeg_cnn.py` + band-power LR | (N,14,500) at 125 Hz / 140 band-power features | P(ASD) | EEGNet-lite (1,345 parameters). Features: log and relative power in delta, theta, alpha, beta, gamma x 14 channels (Welch) |
| Early fusion | `src/fusion/fusion.py::EarlyFusion` | motion features (256) + EEG features (140) | P(ASD) | per-signal standardisation on the training fold, concatenation, L2 logistic regression |
| Intermediate fusion (SEF-Net) | `IntermediateFusion` | skeleton tensor + EEG tensor | P(ASD) | CTR-GCN encoder + EEGNet-lite encoder -> 32-d projections (Linear, LayerNorm, GELU) -> concat -> linear head, trained end to end (63,601 parameters) |
| Late fusion | `LateFusion` | two single-signal probabilities | P(ASD) | weight w in {0, 0.1, ..., 1} minimising log-loss on training-fold predictions |
| CV | `src/training/cv.py`, `deep_cv.py` | groups, labels | folds | StratifiedGroupKFold by participant; inner participant split for early stopping, thresholds and weights |
| Metrics | `src/evaluation/metrics.py` | y, P | binary and efficiency metrics | unavailable metrics stored as `null` with a reason |
| Report | `src/evaluation/report.py`, `plots.py` | out-of-fold predictions | CSV/JSON metrics, plots | participant level primary, trial level secondary, participant-bootstrap CIs |

## Fusion uses genuinely paired data only
Motion and EEG come from the same participant, recording block and trial. Pairing is verified with the
cue-sequence fingerprint: 147 of 155 blocks aligned, 2,709 trials in which both signals pass QC.

## Positive-class convention
Label 1 = autistic (Move4AS `P*` participants). Probabilities are P(label = 1).
