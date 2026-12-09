# Autism classification from paired 3D motion capture and EEG (Move4AS)

> **Academic research prototype. Not a clinically validated diagnostic system. Do not use for diagnosis.**

This repository holds the code for our project on classifying autistic and non-autistic adults from the
public **Move4AS** dataset, which records 3D motion capture and EEG at the same time while people copy
walking and dance movements. The main model, **SEF-Net** (skeleton–EEG fusion network), combines a
CTR-GCN graph network on the 21-segment skeleton with a small EEGNet-style network on 14 EEG channels and
trains both together (63,601 parameters). It is compared against six single-signal models and against
early and late fusion, all on the same people and folds.

Every result is computed **per person** under **participant-grouped 5-fold cross-validation**: no person
ever appears in both training and test data, and thresholds and fusion weights are chosen on training
people only.

## Results (full training, 33 people, 14 autistic)

Pooled out-of-fold predictions, one decision per person. Brackets: 95 % participant-bootstrap intervals.

| Model | Balanced accuracy | ROC-AUC | Sensitivity | Specificity | MCC |
|---|---|---|---|---|---|
| EEG: band power + LR | 0.654 [0.48, 0.82] | 0.602 [0.38, 0.79] | 0.571 | 0.737 | 0.312 |
| EEG: EEGNet-lite | 0.549 [0.38, 0.73] | 0.571 [0.37, 0.78] | 0.571 | 0.526 | 0.097 |
| Motion: kinematic features + LR | 0.867 [0.72, 0.97] | 0.985 [0.94, 1.00] | 0.786 | 0.947 | 0.753 |
| Motion: CTR-GCN | 0.938 [0.84, 1.00] | 0.992 [0.96, 1.00] | 0.929 | 0.947 | 0.876 |
| Motion: PoseFormerV2 adapter | 0.885 [0.76, 0.98] | 0.959 [0.88, 1.00] | 0.929 | 0.842 | 0.762 |
| Motion: skeleton MAE | 0.902 [0.78, 1.00] | 0.989 [0.95, 1.00] | 0.857 | 0.947 | 0.814 |
| Early fusion (features + LR) | 0.867 [0.73, 0.98] | 0.966 [0.90, 1.00] | 0.786 | 0.947 | 0.753 |
| **Intermediate fusion (SEF-Net)** | **0.974** [0.91, 1.00] | **0.992** [0.96, 1.00] | **1.000** | 0.947 | **0.940** |
| Late fusion (feature models) | 0.902 [0.78, 1.00] | 0.985 [0.94, 1.00] | 0.857 | 0.947 | 0.814 |
| Late fusion (deep models) | 0.938 [0.84, 1.00] | 0.992 [0.96, 1.00] | 0.929 | 0.947 | 0.876 |

Full tables (fold-wise, trial level, efficiency, confound checks): [`outputs/full/reports/results_tables.md`](outputs/full/reports/results_tables.md).
Figures: [`outputs/full/plots/`](outputs/full/plots/).

**Please read these caveats with the numbers.**
* SEF-Net's lead over the motion-only CTR-GCN is **one person** (32 vs 31 of 33 correct), and the intervals overlap.
* The EEG models alone are close to chance.
* The dataset authors' visual quality control rejected 34 % of control motion trials but only 6 % of autistic
  ones, so part of the motion signal may reflect recording conditions rather than autism. The confound checks
  (task mix, 40-fps recordings, tracking jitter, age and sex) in `scripts/run_move4as_sensitivity.py` do not
  explain the result, but this difference cannot be tested with the released data.

## Repository layout
```
configs/     default.yaml (SMOKE_TEST, 3 epochs) · full_training.yaml (100 epochs + early stopping; reported results)
scripts/     download_move4as · prepare_datasets · build_move4as · audit_datasets · run_move4as
             run_move4as_sensitivity · make_report · make_comparison_figures · export_colab_data
src/         data/ (Move4AS loading, pairing, preprocessing) · models/ (CTR-GCN, EEGNet-lite, PoseFormerV2 adapter, MAE)
             fusion/ (early, intermediate, late) · training/ (participant-level CV) · evaluation/ (metrics, plots, reports)
notebooks/   Move4AS_Colab.ipynb (self-contained Colab version: models, training and evaluation)
docs/        architecture.md · architecture.mmd · workflow.md
outputs/     audit/ · metrics/ · predictions/ · plots/ · reports/  (smoke test at top level, full training in outputs/full/)
```

## Setup (Windows, Python 3.12)
```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements.txt
```
Paths are set in `configs/default.yaml` (currently `E:/ASD Project/...`); change `paths:` to your own folder.

## Data
Move4AS is not redistributed here. Download `28296518.zip` ("Download all") from figshare and place it in `Dataset/`:
https://springernature.figshare.com/articles/dataset/Move4AS_A_Multimodal_Dataset_Addressing_Motor_Function_in_Autism/28296518
(CC BY 4.0). Check it against the official MD5 checksums (downloads only what is missing or corrupt, never deletes):
```powershell
.venv\Scripts\python scripts\download_move4as.py --verify-only
```

## Running the pipeline
```powershell
.venv\Scripts\python scripts\prepare_datasets.py            # CRC check + safe extraction
.venv\Scripts\python scripts\build_move4as.py --workers 4    # trials, EEG/motion pairing, tensors and features
.venv\Scripts\python scripts\audit_datasets.py
.venv\Scripts\python scripts\run_move4as.py --config configs\full_training.yaml
.venv\Scripts\python scripts\run_move4as_sensitivity.py configs\full_training.yaml
.venv\Scripts\python scripts\make_report.py configs\full_training.yaml
.venv\Scripts\python scripts\make_comparison_figures.py --config configs\full_training.yaml
```
Leave out `--config configs\full_training.yaml` for the 3-epoch smoke test. On an RTX 4060 Laptop GPU the full
Move4AS training takes about 15 minutes. Run the jobs one after another, not in parallel.

### Google Colab
`notebooks/Move4AS_Colab.ipynb` retrains all ten models from scratch on a Colab GPU. Open it in Colab, choose a
T4 GPU and run all cells: it downloads the preprocessed tensors (`move4as_processed.zip`, about 280 MB) from
[this Google Drive link](https://drive.google.com/file/d/1eGmKCx1MaMEHGclKbkJ8I3YADWQt18v1/view?usp=sharing)
by itself, so no upload or sign-in is needed. The zip is derived from Move4AS (CC BY 4.0).

To build the same zip yourself after `build_move4as.py`:
```powershell
.venv\Scripts\python scripts\export_colab_data.py
```
Then put `data/move4as_processed.zip` in your Google Drive under `MyDrive/Semester_Project/Move4AS/` and set
`DATA_LINK = ""` in the notebook's settings cell.

## Conventions
* Positive class = autistic (Move4AS `P*` participants, label 1). Probabilities are P(autistic).
* Participant-level CV everywhere (StratifiedGroupKFold, seed 42); fold assignments are saved per experiment.
* Metrics that cannot be computed are stored as `null` with a reason, never as 0.
* Experiment IDs `A_move4as` and `A_move4as_sensitivity` link configs, checkpoints, predictions, metrics and plots.

## Citation of the dataset
Move4AS: A Multimodal Dataset Addressing Motor Function in Autism. *Scientific Data* (2025),
doi:10.1038/s41597-025-05313-0.
