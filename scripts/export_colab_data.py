"""Package the preprocessed Move4AS tensors for notebooks/Move4AS_Colab.ipynb.

Run after scripts/build_move4as.py.  Writes data/move4as_processed.zip (about 280 MB, deflate) with the
seven files the Colab notebook reads.  Upload the zip to Google Drive; do not unzip it.

Usage:  .venv\\Scripts\\python scripts\\export_colab_data.py [--out path\\to\\move4as_processed.zip]
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.config import load_config  # noqa: E402

FILES = ["meta.json", "motion_X.npy", "motion_F.npy", "eeg_X.npy", "eeg_F.npy", "motion_index.csv", "eeg_index.csv"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    src = Path(cfg["paths"]["processed"]) / "move4as"
    missing = [f for f in FILES if not (src / f).exists()]
    if missing:
        print("missing in", src, ":", missing, "- run scripts/build_move4as.py first")
        return 1
    out = Path(args.out) if args.out else Path(cfg["paths"]["processed"]).parent / "move4as_processed.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(src / f, arcname=f)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
