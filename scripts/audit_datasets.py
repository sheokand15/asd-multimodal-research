"""Move4AS audit -> outputs/audit/move4as_audit.json and dataset_inventory.csv.
Read-only with respect to raw data.

Run after scripts/prepare_datasets.py (extraction) and scripts/build_move4as.py (which produces the
QC/alignment tables that the audit summarises).
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import move4as as M  # noqa: E402
from src.utils.config import load_config, save_json  # noqa: E402


def inventory(dataset_root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(dataset_root.iterdir()):
        if not any(k in p.name for k in ("28296518", "Move4AS")):
            continue
        if p.is_file():
            rec = {"dataset_hint": "", "path": str(p), "kind": "archive" if p.suffix == ".zip" else "file",
                   "size_bytes": p.stat().st_size}
            if p.suffix == ".zip":
                try:
                    with zipfile.ZipFile(p) as z:
                        infos = z.infolist()
                        rec.update(n_members=len(infos), uncompressed_bytes=sum(i.file_size for i in infos),
                                   zip_open="ok")
                except zipfile.BadZipFile as e:
                    rec["zip_open"] = f"BAD: {e}"
            rows.append(rec)
        else:
            files = [f for f in p.rglob("*") if f.is_file()]
            rows.append({"path": str(p), "kind": "extracted_dir", "n_files": len(files),
                         "size_bytes": sum(f.stat().st_size for f in files)})
    df = pd.DataFrame(rows)
    hint = {"28296518": "Move4AS (figshare bundle)", "Move4AS": "Move4AS extracted"}
    df["dataset_hint"] = [next((v for k, v in hint.items() if k in Path(p).name), "") for p in df["path"]]
    return df


def audit_move4as(cfg) -> dict:
    root = cfg["paths"]["move4as"]
    proc = Path(cfg["paths"]["processed"]) / "move4as"
    blocks = M.list_blocks(root / "Dataset")
    parts = pd.read_excel(root / "Participants.xlsx", header=None, dtype=str)
    al = pd.read_csv(proc / "alignment.csv")
    trials = pd.read_csv(proc / "trials_all.csv")
    eI, mI = pd.read_csv(proc / "eeg_index.csv"), pd.read_csv(proc / "motion_index.csv")
    pids = sorted(blocks.participant.unique(), key=lambda s: (s[0], int(s[1:])))
    per = blocks.pivot_table(index="participant", columns="modality", values="block", aggfunc="count").fillna(0).astype(int)
    demo = parts.iloc[1:, :6]
    demo.columns = ["id", "age", "gender", "laterality", "AQ", "FSIQ"]
    demo = demo[demo.id.fillna("").str.match(r"^[SP]\d+$")].copy()
    demo["group"] = np.where(demo.id.str.startswith("P"), "ASD", "control")
    demo["age"] = pd.to_numeric(demo.age, errors="coerce")
    fps = al.assign(participant=al.block_id.str.extract(r"^([SP]\d+)")[0])
    tm = trials[(trials.modality == "motion") & trials.qc.isin(["ok", "not_selected_by_authors_qc", "short_or_gappy"])]
    rej = (tm.qc == "not_selected_by_authors_qc").groupby(tm.participant.str.startswith("P")).mean()
    qc_rej = (float(rej.get(False, np.nan)), float(rej.get(True, np.nan)))
    with open(root / "README.txt", encoding="utf-8", errors="replace") as fh:
        readme = fh.read()
    return {
        "dataset": "Move4AS (Scientific Data 2025, doi:10.1038/s41597-025-05313-0; figshare 28296518 v1)",
        "license": "CC BY 4.0 (figshare record)",
        "source_integrity": "28296518.zip and nested Dataset.zip CRC-tested OK; member sizes/MD5 checked by "
                            "scripts/download_move4as.py --verify-only against the figshare API",
        "label_definition": "folder prefix P* = autistic (clinical group), S* = neurotypical control (README)",
        "positive_class": "ASD (P*) = 1",
        "participants": {"total": len(pids), "ASD": sum(p.startswith("P") for p in pids),
                         "control": sum(p.startswith("S") for p in pids), "ids": pids},
        "readme_reported": "20 neurotypical + 14 autistic participants" if "20 Neurotypical" in readme else readme[:200],
        "files_per_participant": per.reset_index().to_dict(orient="records"),
        "file_counts": blocks.groupby("modality").size().to_dict(),
        "file_formats": {"eeg": "MATLAB .mat, eegDataT (n_ch+2, samples): n_ch EEG rows, stim row, cue row",
                         "mdata": "MATLAB .mat: per-frame rigidbodyData (7x21: xyz+quat), markerData (3x37), "
                                  "timestamp, stimRegister, cueRegister",
                         "imu": "MATLAB .mat imuDataT (5, samples) — not used (not requested; undocumented channels)"},
        "eeg": {"sampling_rate_hz": 250, "n_channels_by_block": al.eeg_n_ch.value_counts().to_dict(),
                "channels_used": M.COMMON_CH,
                "channel_note": "15-ch layout = 16-ch minus Oz; PO3 is noise for 14-usable-channel participants "
                                "(authors' script) -> 14 common channels used",
                "events": "stim codes 1 baseline, 2 instruction, 3 high beep, 4 execution (4 s), 5 low beep, 6 return",
                "trials_total": int((trials.modality == "eeg").sum()),
                "trials_qc": trials[trials.modality == "eeg"].qc.value_counts().to_dict(),
                "per_participant_observations": eI.participant.value_counts().sort_index().to_dict(),
                "observations_file": "EEG_Participants_info.xlsx (impedance/artifact notes)"},
        "motion": {"rigid_bodies": M.JOINTS, "edges": M.EDGES,
                   "fps_by_block": fps.motion_fps.value_counts().to_dict(),
                   "blocks_40fps": fps.loc[fps.motion_fps < 59, "block_id"].tolist(),
                   "participants_with_40fps_blocks": sorted(fps.loc[fps.motion_fps < 59, "participant"].unique().tolist()),
                   "mdata_blocks": int((blocks.modality == "mdata").sum()),
                   "participants_without_motion": sorted(set(pids) - set(blocks[blocks.modality == "mdata"].participant)),
                   "trial_qc": trials[trials.modality == "motion"].qc.value_counts().to_dict(),
                   "qc_sources": ["authors' blacklist (01_parse_and_extract_parts.py)",
                                  "authors' Selected Trials (3DMotion_Participants_info.xlsx)",
                                  "own: >=4 s execution, max frame gap <=0.25 s, <=20 % missing"],
                   "trials_ok": int(len(mI)), "participants_ok": int(mI.participant.nunique()),
                   "trials_ok_by_group_task": mI.groupby(["label", "task"]).size().rename(
                       index={0: "control", 1: "ASD"}, level=0).reset_index().to_dict(orient="records")},
        "alignment": {"method": "per block: execution onsets (stim==4) in both modalities; offset s chosen so "
                                "EEG trial k+s <-> motion trial k maximises cue agreement; accepted if >=95 % "
                                "agreement over >=20 trials",
                      "blocks_with_both": int(al.motion_onsets.notna().sum()),
                      "blocks_aligned": int(al.trial_level_aligned.fillna(False).astype(bool).sum()),
                      "shift_counts": al.align_shift.value_counts().to_dict(),
                      "unaligned_blocks": al.loc[al.motion_onsets.notna() & ~al.trial_level_aligned.fillna(False).astype(bool),
                                                 "block_id"].tolist(),
                      "timestamp_note": "motion timestamps irregular (effective 50-60 Hz) -> resampled on time grid"},
        "demographics": {g: {"n": int(len(d)), "age_mean": float(d.age.mean()), "age_sd": float(d.age.std()),
                             "female": int((d.gender.str.strip() == "Female").sum())}
                         for g, d in demo.groupby("group")},
        "clinical_scores": "AQ for controls only; ADOS-2 total/Com/SI for some ASD (NA or 'Positive' for others) "
                           "-> not used as features (group-specific availability would leak the label)",
        "confounds_found": [
            "task mix differs: controls 76 % dance trials vs ASD 59 % (motion QC-ok trials)",
            "4 control participants (S6, S8, S9, S10) recorded at 40 fps vs 60 fps for everyone else",
            "acceleration/jerk features differ strongly between groups even within task and at 60 fps -> "
            "possible acquisition/smoothing difference; see sensitivity analyses",
            "sex ratio differs (controls 7/20 female, ASD 2/14) and ASD group older on average",
            "authors' visual-inspection QC ('Selected Trials') rejects {:.0%} of control vs {:.0%} of ASD motion "
            "trials from usable blocks -> tracking quality differs systematically by group".format(*qc_rej),
        ],
        "duplicates": "none found (unique block ids)",
        "missing": {"S2": "no motion data (all sessions 'Data not available')",
                    "walk motion missing": ["P3", "P4", "P13"]},
    }



def main():
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    out = Path(cfg["paths"]["audit"])
    out.mkdir(parents=True, exist_ok=True)
    inv = inventory(cfg["paths"]["dataset_root"])
    inv.to_csv(out / "dataset_inventory.csv", index=False)
    m4 = audit_move4as(cfg)
    save_json(m4, out / "move4as_audit.json")
    print("audit written to", out)


if __name__ == "__main__":
    main()
