"""Refit the two historical train folds, then verify their saved predictions."""
import hashlib
import json
from contextlib import ExitStack
from zipfile import ZipFile

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from importlib.metadata import version

from cohort import END, csv, member_bytes, require
from models import PARAMS
from selection_fg import select_statistics, choose_g, usable_columns
from replay import BASE, IDS

NAMES = ("F100_none", "F118_none", "G2_top10_none")


def checked_table(z, name, expected):
    data = member_bytes(z, name)
    require(hashlib.sha256(data).hexdigest() == expected, "Input checksum mismatch: " + name)
    return csv(z, name)


def train(paths):
    with ExitStack() as stack:
        quality, old, model_e, ext, ref = [stack.enter_context(ZipFile(paths[k]))
                                          for k in ("quality", "folds", "model_e", "extended", "reference")]
        ep = json.loads(member_bytes(model_e, "protocol.json"))
        ap = json.loads(member_bytes(old, "protocol.json"))
        xp = json.loads(member_bytes(ext, "protocol.json"))
        require(ep["params"] == ap["params"] == PARAMS and ep["threshold"] == 0.5 and
                pd.Timestamp(ap["end"]) == END and xp["final_period_used"] is False,
                "Frozen settings mismatch")
        for package in ("lightgbm", "numpy", "pandas", "scikit-learn"):
            require(version(package) == ep["versions"][package], f"Version mismatch: {package}")
        hashes = {p.split("/")[-1]: h for p, h in ep["inputs"]["hashes"].items()}
        require(ep["inputs"]["hashes"] == xp["inputs"]["hashes"] == ap["inputs"]["hashes"],
                "Training source receipts disagree")
        members = checked_table(quality, "membership.csv", hashes["membership.csv"])
        original = checked_table(quality, "values.csv", hashes["values.csv"])
        xm = json.loads(member_bytes(ext, "complete.json"))["files"]
        extended = checked_table(ext, "all_window_values.csv", xm["all_window_values.csv"])
        fold_hash = json.loads(member_bytes(old, "complete.json"))["files"]["fold_membership.csv"]
        folds = checked_table(old, "fold_membership.csv", fold_hash)
        defs = pd.concat([checked_table(ext, name, xm[name]) for name in
                          ("existing_definitions.csv", "new_definitions.csv")])
        ref_predictions = csv(ref, "pinned_fg_predictions.csv")
        selection = csv(ref, "pinned_selection.csv")
    require(defs.feature.is_unique and set(defs.feature) == set(BASE) | set(IDS),
            "Feature definitions mismatch")
    require(pd.to_datetime(members.hour).le(END).all() and pd.to_datetime(extended.hour).le(END).all(),
            "Training cutoff violation")
    single = members[members.width == 1].copy()
    single.index = [json.loads(ids)[0] for ids in single.ids]
    require(single.index.is_unique and single.label.value_counts().to_dict() == {0:3467, 1:652},
            "Exploration registry mismatch")
    single.hour = pd.to_datetime(single.hour)
    windows = members[members.width == 10].set_index("window_id")
    require(windows.index.is_unique, "Duplicate training window")
    seen = set()
    for r in windows.itertuples():
        ids = json.loads(r.ids)
        part = single.loc[ids]
        require(len(set(ids)) == len(ids) == 10 and seen.isdisjoint(ids) and
                part.label.eq(r.label).all() and part.hour.is_monotonic_increasing and
                part.hour.max() == pd.Timestamp(r.hour), "Bad training window")
        seen.update(ids)
    original = original[original.width == 10]
    extended = extended[extended.width == 10]
    base = original.feature.unique().tolist()  # same column order as the historical replay
    new = defs[defs.feature.isin(IDS)].feature.tolist()
    cols = base + new
    require(set(base) == set(BASE) and len(cols) == len(set(cols)) == 118, "Bad schema")
    require(set(extended.window_id) == set(windows.index) and len(extended) == 118 * len(windows)
            and set(extended.feature) == set(cols), "Incomplete saved matrix")
    require(extended.label.eq(extended.window_id.map(windows.label)).all() and
            pd.to_datetime(extended.hour).eq(pd.to_datetime(extended.window_id.map(windows.hour))).all(),
            "Saved matrix labels/dates mismatch")
    x = extended.pivot(index="window_id", columns="feature", values="value")
    den = extended.pivot(index="window_id", columns="feature", values="opportunities")
    for key, matrix in [("value", x), ("denominator", den)]:
        check = original.pivot(index="window_id", columns="feature", values=key)
        require(check.shape == (len(windows), 100) and
                np.allclose(check, matrix.loc[check.index, check.columns], equal_nan=True,
                            atol=1e-12, rtol=1e-12), "Baseline training matrix mismatch")
    require(not np.isinf(x.to_numpy()).any() and not np.isinf(den.to_numpy()).any(), "Infinite value")
    fold10 = folds[folds.width == 10].copy()
    require(set(fold10.fold) == {1, 2, 3}, "Unexpected fold IDs")
    fold10[["start","end"]] = fold10[["start","end"]].apply(pd.to_datetime)
    for r in fold10.itertuples():
        ref = windows.loc[r.window_id]
        times = single.loc[json.loads(ref.ids)].hour
        require(r.ids == ref.ids and r.label == ref.label and
                r.start == times.min() and r.end == times.max(), "Fold membership mismatch")
    fold10["hours"] = fold10.ids.map(lambda ids: sorted(set(single.loc[json.loads(ids)].hour)))
    models = []
    for fold, group in fold10.groupby("fold", sort=True):
        tr = group[group.role == "train"].reset_index(drop=True)
        va = group[group.role == "validation"]
        require(tr.window_id.is_unique and va.window_id.is_unique and tr.end.max() < va.start.min(),
                "Fold leakage")
        if fold == 1:
            require(tr.label.eq(0).all(), "Unexpected fold 1 class")
            continue
        tx = x.loc[tr.window_id].reset_index(drop=True)
        td = den.loc[tr.window_id].reset_index(drop=True)
        stats, _, _, _ = select_statistics(tr, tx, td, defs.set_index("feature").kind.to_dict())
        selected = [base, cols, choose_g(stats, "G2", 10)]
        for name, features in zip(NAMES, selected):
            used, _ = usable_columns(tx, features)
            prev = selection[(selection.width == 10) & (selection.fold == fold) &
                             (selection.model == name) & selection.used]
            require(prev.feature.tolist() == used, "Historical selected features mismatch")
            booster = LGBMClassifier(**PARAMS, class_weight=None).fit(tx[used], tr.label).booster_
            ref = ref_predictions[(ref_predictions.width == 10) & (ref_predictions.fold == fold) &
                                  (ref_predictions.model == name)].set_index("window_id")
            p = booster.predict(x.loc[va.window_id, used], num_threads=1)
            require(ref.index.is_unique and set(ref.index) == set(va.window_id) and
                    np.array_equal(va.label, ref.loc[va.window_id].label) and
                    np.allclose(p, ref.loc[va.window_id].probability, rtol=0, atol=1e-12),
                    "Historical prediction mismatch")
            models.append((fold, name, booster))
    require(len(models) == 6, "Missing trained models")
    return models, set(single.index)
