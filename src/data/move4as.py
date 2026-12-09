"""Move4AS preprocessing: trial extraction, motion/EEG alignment, features and tensors.

File layout (verified): Dataset/Move4AS/Dataset/<PID>/<walk|dance>/{eeg,imu,mdata}_<PID><task><block>.mat
  PID ``P*`` = autistic (label 1), ``S*`` = neurotypical control (label 0).

* ``eeg_*.mat``  -> ``eegDataT`` (n_ch + 2, n_samples) @ 250 Hz. Row -2 = stimulus register
  (1 baseline, 2 instruction, 3 high beep, 4 execution, 5 low beep, 6 return), row -1 = cue (1-3).
  n_ch is 15 (layout channelslocation14to15channels.ced) or 16 (channelslocation16channels.ced).
* ``mdata_*.mat`` -> per-frame ``rigidbodyData`` (7 x 21: xyz + quaternion of 21 OptiTrack
  segments), ``markerData`` (3 x 37), ``timestamp`` (~60 Hz), ``stimRegister``, ``cueRegister``.

A *trial* is one 4-s execution period (stim == 4).  EEG and motion are aligned per recording block by
execution-onset order, and the alignment is accepted only if both modalities report the same number
of onsets and the same cue sequence (checked and logged per block).

Leakage notes: every transformation in this module is per-trial or per-recording (filtering,
root-centring, body-size scaling, per-trial z-scoring).  No statistic is computed across
participants here — cross-participant normalisation happens inside CV folds.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import loadmat

# Segment order of the rigid bodies in the data (Skeletal_info.mat listing order, as in the
# authors' 03_normalize.py) and their parents (from Skeletal_info ParentID).
JOINTS = ["Hip", "Ab", "Chest", "Neck", "Head", "RShoulder", "RUArm", "RFArm", "RHand", "LShoulder", "LUArm",
          "LFArm", "LHand", "RThigh", "RShin", "RFoot", "LThigh", "LShin", "LFoot", "RToe", "LToe"]
PARENT = {"Hip": None, "Ab": "Hip", "Chest": "Ab", "Neck": "Chest", "Head": "Neck", "RShoulder": "Neck",
          "RUArm": "RShoulder", "RFArm": "RUArm", "RHand": "RFArm", "LShoulder": "Neck", "LUArm": "LShoulder",
          "LFArm": "LUArm", "LHand": "LFArm", "RThigh": "Hip", "RShin": "RThigh", "RFoot": "RShin",
          "LThigh": "Hip", "LShin": "LThigh", "LFoot": "LShin", "RToe": "RFoot", "LToe": "LFoot"}
EDGES = [(JOINTS.index(c), JOINTS.index(p)) for c, p in PARENT.items() if p]

CH16 = ["Fp1", "Fp2", "F3", "Fz", "F4", "T7", "C3", "Cz", "C4", "T8", "P3", "Pz", "P4", "PO3", "PO4", "Oz"]
CH15 = CH16[:15]
# PO3 is random noise in participants with 14 usable channels (authors' EEG script); Oz exists only in
# 16-channel recordings -> the 14 channels common and valid for everybody:
COMMON_CH = [c for c in CH16 if c not in ("PO3", "Oz")]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}

# Authors' visual-inspection blacklist (Preprocess_3DMotion_rawfiles/01_parse_and_extract_parts.py)
MOTION_BLACKLIST = {"mdata_S1walk4.mat", "mdata_S4walk4.mat", "mdata_S6walk2.mat", "mdata_S6walk3.mat",
                    "mdata_S6dance2.mat", "mdata_S7walk4.mat", "mdata_S12walk3.mat", "mdata_S13dance4.mat",
                    "mdata_S14walk2.mat", "mdata_S19walk3.mat", "mdata_S19dance4.mat", "mdata_S20dance3.mat",
                    "mdata_S20dance4.mat", "mdata_P1walk4.mat", "mdata_P2walk3.mat", "mdata_P8walk1.mat",
                    "mdata_P9walk2.mat", "mdata_P9walk3.mat", "mdata_P10dance1.mat", "mdata_P10dance2.mat",
                    "mdata_P13dance2.mat", "mdata_P14dance1.mat"}

FNAME_RE = re.compile(r"(eeg|imu|mdata)_([SP])(\d+)(walk|dance)(\d+)\.mat$")
EXEC_CODE = 4
TRIAL_S = 4.0


def pid_label(pid: str) -> int:
    return 1 if pid.startswith("P") else 0


def list_blocks(data_dir: Path) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(data_dir).rglob("*.mat")):
        m = FNAME_RE.search(p.name)
        if not m:
            continue
        mod, g, n, task, blk = m.groups()
        rows.append({"modality": mod, "participant": f"{g}{n}", "task": task, "block": int(blk),
                     "block_id": f"{g}{n}{task}{blk}", "path": str(p), "size": p.stat().st_size})
    return pd.DataFrame(rows)


def onsets(stim: np.ndarray, code: int = EXEC_CODE) -> np.ndarray:
    s = np.nan_to_num(np.asarray(stim, float).ravel(), nan=-1)
    prev = np.r_[-1, s[:-1]]
    return np.where((s == code) & (prev != code))[0]


def exec_spans(stim: np.ndarray, code: int = EXEC_CODE):
    s = np.nan_to_num(np.asarray(stim, float).ravel(), nan=-1)
    on = onsets(s, code)
    spans = []
    for o in on:
        e = o
        while e < len(s) and s[e] == code:
            e += 1
        spans.append((int(o), int(e)))
    return spans


# ----------------------------------------------------------------- EEG

def load_eeg_block(path: Path, sfreq: float = 250.0, band=(1.0, 45.0), notch: float = 50.0):
    x = loadmat(path)["eegDataT"]
    n_ch = x.shape[0] - 2
    names = {15: CH15, 16: CH16}.get(n_ch)
    if names is None:
        raise ValueError(f"unexpected EEG row count {x.shape[0]} in {path}")
    stim, cue = x[-2], x[-1]
    eeg = x[:n_ch].astype(np.float64)
    eeg = eeg[[names.index(c) for c in COMMON_CH]]
    # per-recording filtering (no cross-participant information)
    eeg = eeg - np.median(eeg, axis=1, keepdims=True)
    b, a = signal.iirnotch(notch, 30, fs=sfreq)
    eeg = signal.filtfilt(b, a, eeg, axis=1)
    sos = signal.butter(4, band, btype="bandpass", fs=sfreq, output="sos")
    eeg = signal.sosfiltfilt(sos, eeg, axis=1)
    return eeg.astype(np.float32), stim, cue, n_ch


def eeg_trials(eeg, stim, cue, sfreq=250.0, ptp_reject_uv=500.0):
    n = int(TRIAL_S * sfreq)
    out = []
    for k, (o, e) in enumerate(exec_spans(stim)):
        seg = eeg[:, o:o + n]
        rec = {"trial_idx": k, "onset": o, "cue": int(cue[o]) if np.isfinite(cue[o]) else -1,
               "exec_len_s": (e - o) / sfreq}
        if seg.shape[1] < n:
            rec["qc"] = "truncated"
        else:
            ptp = np.ptp(seg, axis=1)
            rec["qc"] = ("flat" if np.any(seg.std(axis=1) < 0.1) else
                         "artifact_ptp" if np.any(ptp > ptp_reject_uv) else "ok")
        rec["data"] = seg if seg.shape[1] == n else None
        out.append(rec)
    return out


def eeg_features(seg: np.ndarray, sfreq=250.0) -> np.ndarray:
    """log absolute + relative band power per channel (Welch, 2-s windows)."""
    f, pxx = signal.welch(seg, fs=sfreq, nperseg=int(2 * sfreq), axis=1)
    tot = pxx[:, (f >= 1) & (f < 45)].sum(axis=1) + 1e-12
    feats = []
    for lo, hi in BANDS.values():
        bp = pxx[:, (f >= lo) & (f < hi)].sum(axis=1) + 1e-12
        feats.append(np.log10(bp))
        feats.append(bp / tot)
    return np.concatenate(feats).astype(np.float32)


def eeg_feature_names():
    return [f"eeg_{kind}_{b}_{c}" for b in BANDS for kind in ("logpow", "relpow") for c in COMMON_CH]


# ----------------------------------------------------------------- motion

def load_motion_block(path: Path):
    m = loadmat(path)
    ts = m["timestamp"].ravel().astype(float)
    rb = np.stack([np.asarray(f, float) for f in m["rigidbodyData"].ravel()])  # (F, 7, 21)
    return ts, rb[:, :3, :], m["stimRegister"].ravel(), m["cueRegister"].ravel()


def _fill_nan(x: np.ndarray) -> np.ndarray:
    """Linear interpolation over time of missing (NaN) joint coordinates; x (T, 3, J)."""
    x = x.copy()
    t = np.arange(len(x))
    for c in range(x.shape[1]):
        for j in range(x.shape[2]):
            v = x[:, c, j]
            bad = ~np.isfinite(v)
            if bad.all():
                continue
            if bad.any():
                v[bad] = np.interp(t[bad], t[~bad], v[~bad])
    return x


def motion_trials(ts, pos, stim, cue, n_frames: int = 128, max_missing: float = 0.2):
    """Return per-trial arrays (n_frames, 21, 3), time-normalised to the 4-s execution window."""
    out = []
    for k, (o, e) in enumerate(exec_spans(stim)):
        rec = {"trial_idx": k, "onset": o, "cue": int(cue[o]) if np.isfinite(cue[o]) else -1,
               "exec_len_s": float(ts[min(e, len(ts)) - 1] - ts[o])}
        t0 = ts[o]
        sel = np.where((ts >= t0) & (ts <= t0 + TRIAL_S))[0]
        seg = pos[sel]  # (T,3,J)
        miss = float((~np.isfinite(seg)).any(axis=1).mean()) if len(seg) else 1.0
        rec["missing_frac"] = miss
        # timestamps are irregular (effective rate ~50-60 Hz), so check coverage in time, not frame count
        max_gap = float(np.max(np.diff(ts[sel]))) if len(sel) > 1 else np.inf
        rec["max_gap_s"] = max_gap
        if rec["exec_len_s"] < TRIAL_S - 0.05 or len(sel) < 30 * TRIAL_S or max_gap > 0.25:
            rec["qc"], rec["data"] = "short_or_gappy", None
        elif miss > max_missing or (~np.isfinite(seg)).all(axis=0).any():
            rec["qc"], rec["data"] = "missing", None
        else:
            seg = _fill_nan(seg)
            tt = ts[sel] - t0
            grid = np.linspace(0, TRIAL_S, n_frames)
            res = np.stack([[np.interp(grid, tt, seg[:, c, j]) for j in range(seg.shape[2])]
                            for c in range(3)])  # (3, J, n_frames)
            rec["qc"], rec["data"] = "ok", res.transpose(2, 1, 0).astype(np.float32)  # (T, J, 3)
        out.append(rec)
    return out


def normalise_skeleton(x: np.ndarray) -> np.ndarray:
    """Per-trial: pose relative to the hip, hip channel = displacement from its start position,
    all scaled by the trial's median hip-to-head distance (removes body-size, keeps kinematics)."""
    hip = x[:, 0:1, :]
    rel = x - hip
    scale = np.median(np.linalg.norm(x[:, JOINTS.index("Head")] - x[:, 0], axis=-1)) + 1e-6
    rel[:, 0, :] = (x[:, 0, :] - x[0, 0, :])
    return (rel / scale).astype(np.float32)


def motion_features(xn: np.ndarray, dt: float) -> np.ndarray:
    """Kinematic summary per joint from a normalised trial (T, J, 3)."""
    vel = np.diff(xn, axis=0) / dt
    acc = np.diff(vel, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    sp = np.linalg.norm(vel, axis=-1)          # (T-1, J)
    feats = [sp.mean(0), sp.std(0), np.linalg.norm(acc, axis=-1).mean(0),
             np.log1p(np.linalg.norm(jerk, axis=-1).mean(0)),
             np.ptp(xn, axis=0).reshape(-1),      # range of motion per joint & axis (J*3)
             xn.std(axis=0).reshape(-1)]
    # left/right symmetry of speed for limb pairs
    pairs = [("RHand", "LHand"), ("RFArm", "LFArm"), ("RFoot", "LFoot"), ("RShin", "LShin")]
    sym = [np.corrcoef(sp[:, JOINTS.index(a)], sp[:, JOINTS.index(b)])[0, 1] for a, b in pairs]
    feats.append(np.nan_to_num(np.array(sym), nan=0.0))
    return np.concatenate(feats).astype(np.float32)


def motion_feature_names():
    n = []
    for k in ("speed_mean", "speed_std", "acc_mean", "logjerk_mean"):
        n += [f"mot_{k}_{j}" for j in JOINTS]
    for k in ("rom", "posstd"):
        n += [f"mot_{k}_{j}_{a}" for j in JOINTS for a in "xyz"]
    n += [f"mot_sym_{a}" for a in ("hand", "farm", "foot", "shin")]
    return n


# ----------------------------------------------------------------- QC sheet

def parse_motion_qc_sheet(xlsx: Path) -> pd.DataFrame:
    """3DMotion_Participants_info.xlsx -> participant, session, n_available, selected (set|None), problem."""
    raw = pd.read_excel(xlsx, header=0, dtype=str)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw["Participant"] = raw["Participant"].ffill()
    rows = []
    for _, r in raw.iterrows():
        sess = str(r.get("Session", "")).strip()
        if not sess or sess == "nan":
            continue
        sel_raw = str(r.get("Selected Trials", "")).strip()
        sel = None
        if re.fullmatch(r"[\d,\s]+", sel_raw or "x"):
            sel = sorted({int(v) for v in re.findall(r"\d+", sel_raw)})
        prob = " ".join(str(r.get(c, "")) for c in ("Problems", "Observations")
                        if str(r.get(c, "")).strip() not in ("", "nan")).strip()
        if sel is None and sel_raw not in ("", "nan"):
            prob = (prob + " " + sel_raw).strip()
        rows.append({"participant": str(r["Participant"]).strip(), "session": sess,
                     "block_id": f"{str(r['Participant']).strip()}{sess}",
                     "n_available": r.get("Number of Trials Available"), "selected": sel, "problem": prob})
    return pd.DataFrame(rows)
