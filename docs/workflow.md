# Workflow

All commands run from the project root with the project venv (`.venv\Scripts\python`). Every step reads
`configs/default.yaml` (SMOKE_TEST, 3 epochs) unless `--config configs/full_training.yaml` is given.

| # | Step | Command / module | Inputs | Outputs | Fails when |
|---|---|---|---|---|---|
| 1 | Download / verify | `scripts/download_move4as.py --verify-only` | `Dataset/28296518.zip`, figshare API | `outputs/audit/move4as_download_manifest.json` | API unreachable (script prints manual steps), MD5 mismatch |
| 2 | Safe extraction | `scripts/prepare_datasets.py` | raw zip | `Dataset/Move4AS/`, `extract_manifest_move4as.json` | CRC failure, unsafe member path |
| 3 | Preprocessing and pairing | `scripts/build_move4as.py` (`align_by_cue_sequence`) | `.mat` blocks (EEG, motion, stim/cue registers) | `data/processed/move4as/`, `alignment.csv` | <20 overlapping trials or <95 % cue agreement -> block left out of fusion |
| 4 | Dataset audit | `scripts/audit_datasets.py` | extracted data + build tables | `move4as_audit.json`, `dataset_inventory.csv` | missing files |
| 5 | Participant-level splitting | `src/training/cv.py` | participant IDs, labels | `outputs/metrics/<exp>/fold_assignments.csv` | fewer participants than folds per class |
| 6 | Single-signal and fusion models | `scripts/run_move4as.py` | paired trials | out-of-fold predictions, checkpoints, metrics | CUDA out of memory -> lower batch size |
| 7 | Evaluation | `src/evaluation/report.py`, `plots.py` | out-of-fold predictions | fold CSVs, pooled JSON, bootstrap CIs, `outputs/plots/**` | metric undefined -> `null` + reason |
| 8 | Confound checks | `scripts/run_move4as_sensitivity.py` | paired features | `A_move4as_sensitivity/*` | - |
| 9 | Tables and figures | `scripts/make_report.py`, `scripts/make_comparison_figures.py` | all metrics / predictions | `outputs/reports/results_tables.md`, `outputs/plots/model_comparison/` | - |

## Leakage controls (applied everywhere)
1. Folds are formed on participants (StratifiedGroupKFold); an assertion checks that training and test
   participants never overlap.
2. Standardisation, class weights and similar statistics are fit on training-fold data only. Per-trial
   operations (filtering, hip-centring, body-size scaling, z-scoring) use no other participant.
3. Thresholds (Youden J on participant-mean probabilities) and late-fusion weights come from training-fold
   predictions (3-fold inner CV for sklearn models; 20 % inner-validation participants for deep models).
4. MAE pre-training uses only the outer-training participants of each fold.
5. The dataset authors' bone-length normalisation (`03_normalize.py`) averages over *all* participants and
   was deliberately **not** used.
