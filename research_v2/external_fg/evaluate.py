"""Local/Colab entry point. Only aggregate audit and metrics go to stdout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import subprocess

import numpy as np
import pandas as pd
from cohort import TARGET, TARGET_HASH, prepare, require
from models import metrics
from replay import FEATURES, extract_windows
from training import train

PREFIXES = dict(quality="20261129T023210Z_de1f4d78", folds="20261129T074807Z_d2bb1bc0",
                model_e="20261129T151103Z_ec0274d4", extended="20261202T153906Z_e93f5e61",
                reference="卒論_FGモデル比較_再現結果", prior="卒論_天鳳位17人と5138対局の比較")


def inputs(folder):
    files = {}
    for key, prefix in PREFIXES.items():
        paths = sorted(Path(folder).glob(prefix+"*.zip"))
        require(len(paths) == 1, f"Place exactly one {prefix}*.zip in {folder}")
        files[key] = paths[0]
    return files


def archives(folder, work, indexed):
    """Use a local temporary directory for links even if ZIPs/cache live on Drive."""
    for n in range(1, 33):
        for name in (f"n{n}.zip", f"mjlog_pf4-20_n{n}.zip"):
            local = (folder / name).resolve()
            if local.is_file():
                (indexed / f"n{n}.zip").symlink_to(local)
                break
    target_name = f"n{TARGET}.zip"
    if (indexed / target_name).exists():
        return
    downloads = work / "public"
    downloads.mkdir(parents=True, exist_ok=True)
    target = downloads / target_name
    if not target.exists():
        url = f"https://cdn.tenhou.net/0/log/mjlog_pf4-20_n{TARGET}.zip"
        with tempfile.NamedTemporaryFile(dir=downloads, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "180",
                            "--output", str(tmp_path), url], check=True)
            require(hashlib.sha256(tmp_path.read_bytes()).hexdigest() == TARGET_HASH,
                    "Unexpected public ZIP")
            tmp_path.replace(target)
        finally:
            tmp_path.unlink(missing_ok=True)
    (indexed / target_name).symlink_to(target.resolve())


def run(args):
    files = inputs(args.inputs)
    models, training_ids = train(files)
    print("Historical selection and probabilities verified for both folds (6 models).", flush=True)
    with tempfile.TemporaryDirectory(prefix="fg-public-") as tmp:
        indexed = Path(tmp)
        archives(args.archives, args.work, indexed)
        windows, audit, archive = prepare(files["prior"], indexed, training_ids)
        archive = archive.resolve()
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    if not windows:
        return dict(audit=audit, models=[])
    matrix = pd.DataFrame(extract_windows(windows, archive, args.work / "counts", args.workers))
    require(len(matrix) == len(windows) and set(matrix.columns) == set(FEATURES) and
            not np.isinf(matrix.to_numpy()).any(), "Invalid external matrix")
    y = np.array([int(w.target_label.iloc[0]) for w in windows])
    rows = []
    for fold, name, booster in models:
        used = booster.feature_name()
        x = matrix.loc[:, used]
        require(x.columns.tolist() == used and x.notna().any(axis=1).all(), "Missing model inputs")
        p = booster.predict(x, num_threads=1, validate_features=True)
        require(len(p) == len(y) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
                "Invalid external probabilities")
        row = dict(fold=fold, model=name, columns=len(used), threshold=0.5,
                   all_nan_columns=x.columns[x.isna().all()].tolist(),
                   missing_cells=int(x.isna().sum().sum()), **metrics(y, p))
        rows.append(row)
    show = ["fold","model","columns","low","high","roc_auc","pr_auc_ap","balanced_accuracy",
            "recall_high","tn","fp","fn","tp","missing_cells","all_nan_columns"]
    print(pd.DataFrame(rows)[show].to_string(index=False), flush=True)
    return dict(audit=audit, models=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True, help="Local public ZIPs if available")
    parser.add_argument("--work", type=Path, required=True, help="Private writable cache outside Git")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 2))
    args = parser.parse_args()
    require(args.workers > 0, "worker count must be positive")
    require(not args.work.resolve().is_relative_to(Path(__file__).resolve().parents[2]),
            "Use a private work directory outside this repository")
    result = run(args)
    print(json.dumps(result, ensure_ascii=False, default=float, indent=2), flush=True)


if __name__ == "__main__":
    main()
