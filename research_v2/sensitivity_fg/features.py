"""Reuse exact historical windows, and replay each newly required game only once."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from population import CONDS, HASH, PLAYERS, csv, require
from replay import BASE, FEATURES, IDS, digest, pool, replay, signature


def historical(files):
    with ZipFile(files["quality"]) as z:
        m=csv(z,"membership.csv").query("width == 10")
        base=csv(z,"values.csv").query("width == 10").feature.unique().tolist()
    with ZipFile(files["extended"]) as z:
        frame=csv(z,"all_window_values.csv").query("width == 10")
        defs=pd.concat([csv(z,name) for name in ("existing_definitions.csv","new_definitions.csv")])
        new=csv(z,"new_definitions.csv").feature.tolist()
    x=frame.pivot(index="window_id",columns="feature",values="value")
    den=frame.pivot(index="window_id",columns="feature",values="opportunities")
    columns=base+new
    require(len(columns)==118 and set(columns)==set(FEATURES) and set(m.window_id)==set(x.index),
            "Saved feature schema")
    data={tuple(json.loads(r.ids)):(x.loc[r.window_id,columns].to_numpy(),den.loc[r.window_id,columns].to_numpy())
          for r in m.itertuples()}
    return data,columns,base,defs.set_index("feature").kind.to_dict()


def aggregate(games, columns):
    x=pool(games)
    d={}
    for f in BASE:
        stats=[g[f] for g in games]
        d[f]=sum(v[1] for v in stats) if all(v[2] in ("ok","no_opportunity") for v in stats) else np.nan
    for f in IDS:
        stats=[g[f] for g in games]
        d[f]=min(sum(v[1][part]["n"] for v in stats) for part in stats[0][1]) if not any(v[0] for v in stats) else np.nan
    return np.array([x[f] for f in columns]),np.array([d[f] for f in columns])


def feature_matrices(n, archive, ledger, tables, saved, columns, work, workers):
    measurements=dict(saved) if n==30 else {}
    keys=dict.fromkeys(ids for c in CONDS for ids in tables[n,c].ids)
    needed=[ids for ids in keys if ids not in measurements]
    # Cross-check a historical window for each rank before reusing the original tables.
    controls=[]
    if n==30:
        ref=tables[n,"baseline"]
        controls=[ref[ref.label.eq(i)].iloc[0].ids for i in (0,1)]
    ids=list(dict.fromkeys(i for w in [*controls,*needed] for i in w))
    cache=work/"counts"/str(n)
    cache.mkdir(parents=True,exist_ok=True)
    sig=digest([signature(),HASH[n],PLAYERS[n]])
    rows=ledger.set_index("game_id").loc[ids]
    tasks=[(archive,cache,sig,(gid,r.member,int(r.seat),int(r.dan))) for gid,r in rows.iterrows()]
    counts={}
    print(f"n{n}: {len(ids)} game caches required, {len(needed)} unique new windows",flush=True)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for j,(gid,packet) in enumerate(zip(ids,executor.map(partial(replay,player=PLAYERS[n]),tasks,chunksize=2)),1):
            counts[gid]=packet
            if j%100==0 or j==len(ids):
                print(f"n{n}: {j}/{len(ids)}",flush=True)
    for k in [*controls,*needed]:
        v,d=aggregate([counts[i] for i in k],columns)
        if k in controls:
            for actual,expected in zip((v,d),measurements[k]):
                require(np.allclose(actual,expected,rtol=1e-12,atol=1e-12,equal_nan=True),"Historical pooling mismatch")
        else:
            measurements[k]=v,d
    result={}
    for cond in CONDS:
        meta=tables[n,cond]
        values,opps=(pd.DataFrame([measurements[k][j] for k in meta.ids],columns=columns) for j in (0,1))
        require(not np.isinf(values.to_numpy()).any() and values.notna().any(axis=1).all(),"Invalid window values")
        result[cond]=(values,opps)
    return result
