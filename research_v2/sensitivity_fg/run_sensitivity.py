"""Three frozen target definitions, with exact common windows and staged private outputs."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from population import CONDS, PLAYERS, inputs, prepare, require
from features import feature_matrices, historical
from replay import digest, signature


def checksum(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def write_csv(frame,path):
    temp=path.with_suffix(".tmp")
    frame.to_csv(temp,index=False)
    temp.replace(path)


def matrices(n,paths,tables,ledgers,saved,cols,work,workers,input_sig):
    ids={c:tables[n,c].ids.tolist() for c in CONDS}
    here=Path(__file__).resolve().parent
    key=digest([input_sig,n,ids,cols,signature(),checksum(here/"features.py"),checksum(here/"population.py")])
    path=work/f"matrices-{n}-{key}.npz"
    receipt=path.with_suffix(".sha256")
    if path.is_file() and receipt.is_file() and receipt.read_text()==checksum(path):
        with np.load(path,allow_pickle=False) as arr:
            return {c:tuple(pd.DataFrame(arr[f"{c}_{j}"],columns=cols) for j in (0,1)) for c in CONDS}
    values=feature_matrices(n,paths[n],ledgers[n],tables,saved,cols,work,workers)
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**{f"{c}_{j}":v.to_numpy() for c,pair in values.items() for j,v in enumerate(pair)})
    tmp.replace(path)
    receipt.write_text(checksum(path))
    return values


def composition(tables,ledgers):
    rows=[]
    for (n,condition),table in tables.items():
        source=ledgers[n].set_index("game_id")
        for label,group in table.groupby("label"):
            ranks=[source.loc[list(ids),"dan"].eq(17).sum() for ids in group.ids]
            games=source.loc[[i for ids in group.ids for i in ids]]
            for go,subset in games.groupby("go"):
                rows.append(dict(n=n,condition=condition,label=label,go=go,contributing_games=len(subset),
                                 rank_eight_games=int(subset.dan.eq(17).sum()),first=subset.hour.min(),
                                 last=subset.hour.max(),group_windows=len(group),
                                 pure_eight_windows=sum(v==10 for v in ranks),
                                 mixed_eight_windows=sum(0<v<10 for v in ranks)))
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs",type=Path,required=True)
    ap.add_argument("--archives",type=Path,required=True)
    ap.add_argument("--work",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--prepare-only",action="store_true")
    args=ap.parse_args()
    require(args.workers>0 and not args.work.resolve().is_relative_to(Path(__file__).resolve().parents[2]),
            "Use a positive worker count and a private work directory outside the repository")
    work=args.work
    work.mkdir(parents=True,exist_ok=True)
    files=inputs(args.inputs)
    paths,tables,ledgers,pop=prepare(files,args.archives,work)
    write_csv(pop,work/"population.csv")
    write_csv(composition(tables,ledgers),work/"composition.csv")
    print(pop.to_string(index=False),flush=True)
    saved,cols,base,kinds=historical(files)
    input_sig=digest({k:checksum(p) for k,p in files.items()})
    values={n:matrices(n,paths,tables,ledgers,saved,cols,work,args.workers,input_sig) for n in PLAYERS}
    if not args.prepare_only:
        from scoring import evaluate
        evaluate(files,tables,values,base,cols,kinds,work,write_csv,input_sig)


if __name__=="__main__":
    main()
