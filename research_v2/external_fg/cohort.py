"""Freeze public n27 before any replay. Read other ZIPs' directories only."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import hashlib
import io
from pathlib import Path
import re
import sys
from urllib.parse import unquote
import struct
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "fast_release_20261126/snapshot/research_v2"
sys.path[:0] = list(map(str, (SNAP, SNAP / "smoothing", ROOT / "feature_extensions",
                                 ROOT / "exploration_additions", ROOT / "exploration_models",
                                 ROOT / "model_e", ROOT / "models_fg")))
from study import make_blocks

PLAYER = "あまあん"
TARGET = 27
END = pd.Timestamp("2024-07-01 02:00")
TARGET_HASH = "33dd21d08665bd605cc8cb1115aee650bcb71bdc7c323bd85a3dd2432456e533"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def member_bytes(z, name):
    hits = [p for p in z.namelist() if Path(p).name == name]
    require(len(hits) == 1, f"Expected exactly one {name}")
    return z.read(hits[0])


def csv(z, name):
    return pd.read_csv(io.BytesIO(member_bytes(z, name)))


def game_id(member):
    return Path(member).name.split("&")[0].removesuffix(".mjlog")


def archive_index(z):
    names = [m for m in z.namelist() if m.endswith(".mjlog")]
    by_id = {game_id(m): m for m in names}
    require(len(names) == len(by_id), "Duplicate member ID")
    return by_id


def ranged(url, span, expected_size):
    with tempfile.NamedTemporaryFile() as tmp, tempfile.NamedTemporaryFile() as headers:
        r = subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "90",
                            "--range", span, "--max-filesize", str(expected_size),
                            "--output", tmp.name, "--dump-header", headers.name, "--write-out", "%{http_code}",
                            url], check=True, capture_output=True, text=True)
        data = Path(tmp.name).read_bytes()
        spans = re.findall(r"(?im)^content-range: *bytes (\d+)-(\d+)/(\d+) *$",
                           Path(headers.name).read_text(encoding="latin1"))
    require(r.stdout.strip() == "206" and spans and len(data) == expected_size,
            "Incomplete HTTP range or missing Content-Range")
    return data, tuple(map(int, spans[-1]))


def remote_index(url):
    """Read only the ZIP end record and central directory, including for n30."""
    trailer, (left, right, size) = ranged(url, "-22", 22)
    require((left, right) == (size-22, size-1), "Bad suffix response")
    magic, disk, cd_disk, count, total, length, offset, comment = struct.unpack("<4s4H2LH", trailer)
    require(magic == b"PK\x05\x06" and disk == cd_disk == comment == 0 and count == total
            and offset + length == size-22, "Unsupported ZIP layout; supply the local public ZIP")
    directory, bounds = ranged(url, f"{offset}-{left-1}", length)
    require(bounds == (offset, left-1, size), "Bad central directory range")
    # ZipFile accounts for the absent prefix; no game member is decompressed.
    with ZipFile(io.BytesIO(directory + trailer)) as z:
        return set(archive_index(z))


def header(z, member, player=PLAYER):
    with z.open(member) as raw:
        magic = raw.read(2)
        raw.seek(0)
        stream = gzip.GzipFile(fileobj=raw) if magic == b"\x1f\x8b" else raw
        go = None
        for _, node in ET.iterparse(stream, events=("start",)):
            if node.tag == "GO":
                go = int(node.attrib["type"])
            if node.tag == "UN" and "dan" in node.attrib:
                names = [unquote(node.attrib[f"n{i}"]) for i in range(4)]
                require(go is not None and names.count(player) == 1, "Player/GO mismatch")
                seat = names.index(player)
                dan = int(node.attrib["dan"].split(",")[seat])
                require(0 <= dan <= 20, "Invalid dan")
                return go, seat, dan
    raise ValueError("Missing GO/UN")


def prepare(prior_zip, archive_dir, training_ids):
    with ZipFile(prior_zip) as z:
        prior = set(csv(z, "eligible_years_metadata_only.csv").player)
        roster = csv(z, "archive_screen.csv").set_index("n")
    require(len(prior) == 17 and PLAYER not in prior | {"ウルトラ立直", "しょぼんｎ"},
            "Prior cohort mismatch")
    require(set(roster.index) == set(range(1, 33)) and roster.at[TARGET, "player"] == PLAYER,
            "Public archive roster mismatch")
    archive_dir = Path(archive_dir)
    path = archive_dir / f"n{TARGET}.zip"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == TARGET_HASH, "n27 ZIP mismatch")
    with ZipFile(path) as z:
        index = archive_index(z)
        rows = []
        for gid, name in index.items():
            hour = datetime.strptime(gid.split("gm")[0], "%Y%m%d%H")
            go, seat, dan = header(z, name)
            rows.append((gid, name, hour, go, seat, dan))
    def shared_with(n):
        local = archive_dir / f"n{n}.zip"
        official = f"https://cdn.tenhou.net/0/log/mjlog_pf4-20_n{n}.zip"
        require(roster.at[n, "archive_url"] == official, "Unexpected ranking URL")
        if local.is_file():
            with ZipFile(local) as z:
                ids = set(archive_index(z))
        else:
            ids = remote_index(official)
        require(len(ids) == roster.at[n, "unique_log_ids"], f"Public ZIP directory changed: n{n}")
        return index.keys() & ids

    with ThreadPoolExecutor(max_workers=4) as workers:
        other_ids = set().union(*workers.map(shared_with, sorted(set(roster.index) - {TARGET})))
    require(len(index) == roster.at[TARGET, "unique_log_ids"] and
            len(other_ids) == roster.at[TARGET, "shared_ids"], "Archive collision audit mismatch")
    d = pd.DataFrame(rows, columns=["game_id","member","hour","go","seat","dan"])
    d = d.sort_values(["hour","game_id"]).reset_index(drop=True)
    cut = d.iloc[1499].hour
    require(cut == pd.Timestamp(roster.at[TARGET, "cutoff_1500th_hour_resolved"]), "Cut mismatch")
    d["target_label"] = np.select([d.dan <= 16, d.dan >= 18], [0., 1.], default=np.nan)
    d.loc[d.go != 169, "target_label"] = np.nan
    blocked = other_ids | training_ids
    eligible = d.hour.gt(cut) & ~d.game_id.isin(blocked) & d.target_label.notna()
    starts = make_blocks(d, cut, blocked)["available"][10]
    windows = [d.iloc[s:s+10] for s in starts]
    games = [gid for w in windows for gid in w.game_id]
    require(len(games) == len(set(games)) and not blocked.intersection(games), "Window overlap")
    for w in windows:
        require(w.target_label.nunique(dropna=False) == 1 and eligible.loc[w.index].all() and
                len(w) == 10 and w.go.eq(169).all(), "Window composition mismatch")
    audit = dict(player=PLAYER, prior_players=len(prior), archive_games=len(d), cutoff=str(cut),
                 removed_initial=int(d.hour.le(cut).sum()), shared_public_ids=len(other_ids),
                 shared_training_ids=len(index.keys() & training_ids),
                 eligible_games=[int((eligible & d.target_label.eq(i)).sum()) for i in (0,1)],
                 window_counts=[sum(int(w.target_label.iloc[0]) == i for w in windows) for i in (0,1)],
                 date_ranges=[[str(min(w.hour.min() for w in windows if w.target_label.iloc[0]==i)),
                               str(max(w.hour.max() for w in windows if w.target_label.iloc[0]==i))]
                              if any(w.target_label.iloc[0]==i for w in windows) else None for i in (0,1)],
                 windows_after_training=sum(w.hour.min() > END for w in windows))
    return windows, audit, path
