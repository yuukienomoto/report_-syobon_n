"""Fixed populations and calendar boundaries. The shobon cutoff precedes every payload read."""
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external_fg"))
from cohort import END, archive_index, csv, header, make_blocks, remote_index, require
from evaluate import inputs

PLAYERS = {30:"しょぼんｎ", 27:"あまあん", 28:"☆孫燕姿☆"}
CONDS = ("baseline", "eight_low", "eight_high")
HASH = {10:"b367ada1dd2324e57cb94313fb4d6e1ed05ef3a87c12e2d6f97865e5c9e9a44b",
        30:"6dc6bacdafb9d6a3684f26283d090748fc3055a8ad0f69781c265169ee0aa05c",
        27:"33dd21d08665bd605cc8cb1115aee650bcb71bdc7c323bd85a3dd2432456e533",
        28:"9a24748db121acc99cb9b1c46524d69976bbe7303214eba592bc2be7c0fc24a5"}


def official(n):
    return f"https://cdn.tenhou.net/0/log/mjlog_pf4-20_n{n}.zip"


def local_archive(folder, n):
    return next((p for p in [folder/f"n{n}.zip", folder/f"mjlog_pf4-20_n{n}.zip"] if p.is_file()), None)


def archives(folder, work, files):
    with ZipFile(files["prior"]) as z:
        roster = csv(z,"archive_screen.csv").set_index("n")
        used = set(csv(z,"eligible_years_metadata_only.csv").n)
    require(len(used)==17 and used.isdisjoint({27,28}) and set(roster.index)==set(range(1,33)),
            "Prior cohort mismatch")
    paths, directories = {}, {}
    for n in range(1,33):
        p = local_archive(folder,n)
        if n in HASH:
            if p is None:
                p = work/f"n{n}.zip"
                if not p.exists():
                    with tempfile.NamedTemporaryFile(dir=work,delete=False) as tmp:
                        part = Path(tmp.name)
                    try:
                        subprocess.run(["curl","-fsSL","--retry","2","--max-time","300",
                                        "-o",str(part),official(n)], check=True)
                        require(hashlib.sha256(part.read_bytes()).hexdigest()==HASH[n],"ZIP checksum")
                        part.replace(p)
                    finally:
                        part.unlink(missing_ok=True)
            require(hashlib.sha256(p.read_bytes()).hexdigest()==HASH[n],"Unexpected target ZIP")
            paths[n] = p
        if p is None:
            directories[n] = remote_index(official(n))
        else:
            with ZipFile(p) as z:
                idx = archive_index(z)
                directories[n] = set(idx)
                if n==10:
                    usable_ultra = {gid for gid,m in idx.items() if z.getinfo(m).file_size>0}
        require(len(directories[n])==roster.at[n,"unique_log_ids"], f"ZIP directory changed n{n}")
    freq = Counter(i for ids in directories.values() for i in ids)
    blocked = {n:{i for i in directories[n] if freq[i]>1} for n in [27,28]}
    # The fixed training ledger excluded overlap with Ultra, not all Tenhoui players.
    # Every external window has already excluded all public cross-player matches.
    blocked[30] = directories[30] & usable_ultra
    return paths, blocked, roster


def hour_of(gid):
    return pd.Timestamp(datetime.strptime(gid.split("gm")[0],"%Y%m%d%H"))


def ledger(n, archive, roster):
    with ZipFile(archive) as z:
        index = archive_index(z)
        ordered = sorted((hour_of(gid),gid,member) for gid,member in index.items())
        cut = ordered[1499][0]
        require(cut == pd.Timestamp(roster.at[n,"cutoff_1500th_hour_resolved"]),"Initial boundary")
        rows = []
        for hour,gid,member in ordered:
            if n==30 and hour>END:
                break
            if hour<=cut:
                continue
            go,seat,dan=header(z,member,PLAYERS[n])
            require(not go & 16,"Unexpected three-player game")
            rows.append((gid,member,hour,go,seat,dan))
    return pd.DataFrame(rows,columns=["game_id","member","hour","go","seat","dan"]),cut


def windows(data, cut, blocked, n, condition):
    require(condition in CONDS,"Unknown condition")
    d=data.copy()
    d["target_label"]=np.select([d.dan<=16,d.dan>=18],[0.,1.],default=np.nan)
    if condition!="baseline":
        d.loc[d.dan.eq(17),"target_label"]=float(condition=="eight_high")
    if n!=30:
        d.loc[d.go.ne(169),"target_label"]=np.nan
    eligible=d.target_label.notna() & ~d.game_id.isin(blocked) & d.hour.gt(cut)
    out=[]
    for start in make_blocks(d,cut,blocked)["available"][10]:
        w=d.iloc[start:start+10]
        require(len(w)==10 and eligible.loc[w.index].all() and w.target_label.nunique()==1,"Invalid window")
        out.append(dict(ids=tuple(w.game_id),label=int(w.target_label.iloc[0]),start=w.hour.min(),
                        end=w.hour.max(),hours=sorted(set(w.hour))))
    counts=dict(games_low=int((eligible & d.target_label.eq(0)).sum()),
                games_high=int((eligible & d.target_label.eq(1)).sum()),
                eight_games=int((eligible & d.dan.eq(17)).sum()),
                windows_low=sum(w["label"]==0 for w in out),windows_high=sum(w["label"]==1 for w in out))
    return pd.DataFrame(out,columns=["ids","label","start","end","hours"]),counts


def prepare(files, folder, work):
    paths,blocked,roster=archives(folder,work,files)
    tables,ledgers,pop={},{},[]
    with ZipFile(files["quality"]) as z:
        old=csv(z,"membership.csv")
    one=old[old.width.eq(1)]
    old_single={json.loads(r.ids)[0]:r.label for r in one.itertuples()}
    for n in PLAYERS:
        data,cut=ledger(n,paths[n],roster)
        ledgers[n]=data
        for cond in CONDS:
            w,counts=windows(data,cut,blocked[n],n,cond)
            tables[n,cond]=w
            pop.append(dict(n=n,condition=cond,**counts))
            if n==30 and cond=="baseline":
                usable=data[~data.game_id.isin(blocked[n]) & data.dan.ne(17)]
                require(dict(zip(usable.game_id,usable.dan.ge(18).astype(int)))==old_single,
                        "Baseline exploration registry changed")
                ref={tuple(json.loads(r.ids)):r.label for r in old[old.width.eq(10)].itertuples()}
                require(dict(zip(w.ids,w.label))==ref,"Baseline training windows changed")
    for cond in CONDS:
        used=set()
        for n in PLAYERS:
            ids=[i for group in tables[n,cond].ids for i in group]
            require(used.isdisjoint(ids) and len(ids)==len(set(ids)),"Game overlap")
            used.update(ids)
    return paths,tables,ledgers,pd.DataFrame(pop)
