"""Extract the exact 90 + 10 + 18 measurements from the fixed sources."""
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from cohort import PLAYER, ROOT, SNAP, TARGET_HASH, require
from features_100.extract import extract as baseline
from features_100.rules import IMPLEMENTED
from core import DEFINITIONS, PARENTS, extract as additions
from definitions_ext import IDS
from extract_ext import extract as extensions, new_counter, value

BASE = [*IMPLEMENTED, *DEFINITIONS]
FEATURES = [*BASE, *IDS]


def signature():
    paths = [Path(__file__), Path(__file__).with_name("cohort.py"), ROOT / "exploration_additions/core.py",
             *sorted((ROOT/"feature_extensions").glob("*ext.py")),
             *sorted((SNAP/"features_100").glob("*.py")), SNAP/"mahjong_research/tenhou.py",
             SNAP/"feature_design_100/feature_candidates_100.csv"]
    return hashlib.sha256(b"".join(p.read_bytes() for p in paths) + TARGET_HASH.encode()).hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def replay(task, player=PLAYER):
    archive, cache, sig, row = task
    gid, member, seat, dan = row
    key = digest([sig, gid, member, seat, dan])
    path = cache / (key + ".json")
    if path.exists():
        saved = json.loads(path.read_text())
        require(saved["key"] == key and digest(saved["counts"]) == saved["hash"], "Cache mismatch")
        return saved["counts"]
    with ZipFile(archive) as z:
        raw = z.read(member)
    args = (raw, player, seat, dan, gid, False)
    b = baseline(*args)
    require(b["rules_verified"], "Unverified GO profile")
    b = b["features"]
    a = additions(*args)["features"]
    e = extensions(*args)["features"]
    for f in PARENTS:
        require(b[f] == a[f], "Additional feature parent mismatch: " + f)
    parent = e["M01"]
    for k, v in [("numerator",parent["components"]["main"]["sum"]),
                 ("denominator",parent["components"]["main"]["n"]),
                 ("other",parent["components"]["main"]["other"]),
                 ("unknown",parent["unknown"]), ("censored",parent["censored"])]:
        require(b["M01"][k] == v, "Extension M01 parent mismatch")
    counts = {f: [b[f]["numerator"], b[f]["denominator"], b[f]["status"]] for f in IMPLEMENTED}
    counts.update({f:[a[f]["numerator"], a[f]["denominator"], a[f]["status"]] for f in DEFINITIONS})
    counts.update({f: [e[f]["unknown"], e[f]["components"]] for f in IDS})
    require(len(counts) == len(FEATURES) == 118, "Missing measurement")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(key=key, hash=digest(counts), counts=counts)))
    tmp.replace(path)
    return counts


def pool(games):
    require(len(games) == 10 and all(set(g) == set(FEATURES) for g in games), "Incomplete window")
    out = {}
    for f in BASE:
        rows = [g[f] for g in games]
        valid = all(status in ("ok", "no_opportunity") for _, _, status in rows)
        den = sum(r[1] for r in rows) if valid else 0
        out[f] = sum(r[0] for r in rows)/den if den else np.nan
    for f in IDS:
        c = new_counter(f)
        for g in games:
            unknown, parts = g[f]
            require(parts.keys() == c["components"].keys(), "Missing measurement component")
            c["unknown"] += unknown
            for part, totals in parts.items():
                for k in c["components"][part]:
                    c["components"][part][k] += totals[k]
        v = value(f, c)
        out[f] = np.nan if v is None else v
    return out


def extract_windows(windows, archive, cache, workers):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    sig = signature()
    tasks = [(archive, cache, sig, (r.game_id, r.member, int(r.seat), int(r.dan)))
             for w in windows for r in w.itertuples()]
    result = []
    with ProcessPoolExecutor(max_workers=workers) as pool_workers:
        for i, counts in enumerate(pool_workers.map(replay, tasks, chunksize=1), 1):
            result.append(counts)
            if i % 25 == 0 or i == len(tasks):
                print(f"replayed {i}/{len(tasks)} games", flush=True)
    return [pool(result[i:i+10]) for i in range(0, len(result), 10)]
