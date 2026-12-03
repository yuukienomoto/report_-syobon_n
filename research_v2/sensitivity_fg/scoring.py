"""Fit on the historical training side and score fixed external rosters."""
import json
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from lightgbm import Booster, LGBMClassifier
from population import CONDS, PLAYERS, csv, require
from models import PARAMS, metrics
from selection_fg import choose_g, select_statistics, usable_columns
from training import NAMES, train
from selection import choose, rank_features
from cohort import member_bytes

EXTRA = "E_top10_none"


def keys(meta):
    return [(frozenset(r.ids),int(r.label)) for r in meta.itertuples()]


def masks(subsets):
    kk={c:keys(subsets[c]) for c in CONDS}
    sets={c:set(v) for c,v in kk.items()}
    common=set.intersection(*sets.values())
    out={}
    for c in CONDS:
        scopes={"all":np.ones(len(kk[c]),dtype=bool),
                "common_three":np.array([k in common for k in kk[c]],dtype=bool)}
        for alt in CONDS[1:]:
            if c in ("baseline",alt):
                pair=sets["baseline"] & sets[alt]
                scopes["common_base_"+alt]=np.array([k in pair for k in kk[c]],dtype=bool)
        out[c]=scopes
    return out


def score(y,p,reason):
    row=dict(low=int((y==0).sum()),high=int((y==1).sum()),roc_auc=np.nan,pr_auc_ap=np.nan,
             balanced_accuracy=np.nan,recall_high=np.nan,tn=None,fp=None,fn=None,tp=None)
    if reason or len(y)==0 or len(np.unique(y))<2:
        return dict(row,status=reason or ("empty" if not len(y) else "single evaluation class"))
    sc=metrics(y,p)
    return dict({k:sc[k] for k in row},status="ok")


def fit_fold(tr,x,den,base,cols,kinds):
    if tr.label.nunique()!=2:
        return {name:(None,[],"single training class") for name in (*NAMES,EXTRA)}
    stats,*_=select_statistics(tr,x,den,kinds)
    e_stats,_=rank_features(x[base],den[base],tr.label,kinds)
    choices=[base,cols,choose_g(stats,"G2",10),choose(e_stats,10)]
    result={}
    for name,candidates in zip((*NAMES,EXTRA),choices):
        # E uses its selected list directly, as in study_e.execute.
        used=candidates if name==EXTRA else usable_columns(x,candidates)[0]
        if used:
            model=LGBMClassifier(**PARAMS,class_weight=None).fit(x[used],tr.label).booster_
            result[name]=model,used,""
        else:
            result[name]=None,[],"no eligible training features"
    return result


def verify_ref(ref,fold,model,x,p):
    old=ref.get((fold,model))
    if old is None:
        require(p is None and fold==1,"Unexpected baseline model")
        return
    require(p is not None and old.feature_name()==x.columns.tolist(),"Baseline features changed")
    require(np.allclose(p,old.predict(x,num_threads=1),rtol=0,atol=1e-12),
            "Historical baseline probabilities changed")


def predict_windows(booster, design):
    # A complete schema may have no opportunities in any selected feature.
    # The pinned LightGBM uses native missing branches, including for such rows.
    require(design.columns.tolist()==booster.feature_name() and not np.isinf(design.to_numpy()).any(),
            "Invalid model input schema or infinite value")
    p=booster.predict(design,num_threads=1,validate_features=True)
    require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),"Invalid probabilities")
    return p


OUTPUTS=("metrics","fitted_columns","dates","private_predictions")


def scoring_key(input_sig):
    import replay
    from replay import digest
    parent=Path(__file__).resolve().parent
    return digest([input_sig,replay.signature(),*(hashlib.sha256((parent/name).read_bytes()).hexdigest()
                   for name in ("features.py","population.py","scoring.py","run_sensitivity.py"))])


def save_fold(folder,frames,write_csv):
    folder.mkdir(parents=True,exist_ok=True)
    hashes={}
    for name,frame in zip(OUTPUTS,frames):
        path=folder/(name+".csv")
        write_csv(frame,path)
        hashes[name]=hashlib.sha256(path.read_bytes()).hexdigest()
    tmp=folder/"complete.tmp"
    tmp.write_text(json.dumps(hashes))
    tmp.replace(folder/"complete.json")


def load_fold(folder):
    marker=folder/"complete.json"
    if not marker.is_file():
        return None
    hashes=json.loads(marker.read_text())
    frames=[]
    for name in OUTPUTS:
        path=folder/(name+".csv")
        require(hashlib.sha256(path.read_bytes()).hexdigest()==hashes[name],"Fold checkpoint mismatch")
        frames.append(pd.read_csv(path,float_precision="round_trip"))
    return frames


def evaluate(files,tables,values,base,cols,kinds,work,write_csv,input_sig):
    ref_models,_=train(files)  # also verifies reference selections and historical probabilities
    ref={(f,m):b for f,m,b in ref_models}
    with ZipFile(files["model_e"]) as z:
        old_e=csv(z,"predictions.csv").query("width==10 and model==@EXTRA")
        for fold in (2,3):
            stem=f"w10_fold{fold}_{EXTRA}"
            saved=Booster(model_str=member_bytes(z,stem+".txt").decode())
            settings=json.loads(member_bytes(z,stem+".json"))
            require(settings["features"]==saved.feature_name() and settings["parameters"]==PARAMS and
                    settings["threshold"]==.5 and settings["class_weight"] is None,"Prior E settings changed")
            ref[fold,EXTRA]=saved
    with ZipFile(files["folds"]) as z:
        boundaries=csv(z,"fold_audit.csv").query("width==10").sort_values("fold")
        prior_members=csv(z,"fold_membership.csv").query("width==10")
    require(boundaries.fold.tolist()==[1,2,3],"Missing original boundaries")
    all_folds=[]
    checkpoint=work/"fold_cache"/scoring_key(input_sig)
    for foldrow in boundaries.itertuples():
        fold=foldrow.fold
        folder=checkpoint/str(fold)
        frames=load_fold(folder)
        if frames is not None:
            print(f"Restored scored fold {fold}",flush=True)
            all_folds.append(frames)
            continue
        rows,features,dates,probs=[],[],[],[]
        cut,end=pd.Timestamp(foldrow.train_end),pd.Timestamp(foldrow.validation_end)
        sets={n:{} for n in PLAYERS}
        for c in CONDS:
            trainmeta=tables[30,c]
            sets[30][c]=trainmeta[trainmeta.start.gt(cut)&trainmeta.end.le(end)]
            for n in [27,28]:
                sets[n][c]=tables[n,c]
        scopes={n:masks(ss) for n,ss in sets.items()}
        for c in CONDS:
            m=tables[30,c]
            tr=m[m.end.le(cut)]
            va=sets[30][c]
            require(not set(i for ids in tr.ids for i in ids).intersection(i for ids in va.ids for i in ids),
                    "Source IDs cross validation boundary")
            if c=="baseline":
                for role,sub in [("train",tr),("validation",va)]:
                    old=prior_members[(prior_members.fold==fold)&(prior_members.role==role)]
                    require({(tuple(json.loads(r.ids)),r.label) for r in old.itertuples()}==
                            set(zip(sub.ids,sub.label)), "Historical fold membership mismatch")
            x,den=values[30][c]
            train_x=x.loc[tr.index].reset_index(drop=True)
            models=fit_fold(tr.reset_index(drop=True),train_x,den.loc[tr.index].reset_index(drop=True),base,cols,kinds)
            for name,(booster,used,reason) in models.items():
                features.append(dict(fold=fold,condition=c,model=name,used=len(used),
                                     columns=json.dumps(used),status=reason or "ok",
                                     train_low=int(tr.label.eq(0).sum()),train_high=int(tr.label.eq(1).sum()),
                                     train_end=str(cut),validation_end=str(end)))
                for n in PLAYERS:
                    meta=sets[n][c]
                    design=values[n][c][0].loc[meta.index,used]
                    y=meta.label.to_numpy()
                    p=None
                    if booster is not None and len(y):
                        p=predict_windows(booster,design)
                    if c=="baseline":
                        verify_ref(ref,fold,name,design,p)
                        if n==30 and name==EXTRA and p is not None:
                            old=prior_members[(prior_members.fold==fold)&prior_members.role.eq("validation")]
                            by_ids={tuple(json.loads(r.ids)):r.window_id for r in old.itertuples()}
                            expected=old_e[old_e.fold==fold].set_index("window_id").loc[[by_ids[k] for k in meta.ids]]
                            require(np.array_equal(y,expected.label) and np.allclose(
                                p,expected.probability,rtol=0,atol=1e-12),"Historical E probabilities changed")
                    if p is not None:
                        probs.extend(dict(n=n,condition=c,fold=fold,model=name,ids=json.dumps(ids),
                                          label=int(label),probability=float(prob))
                                     for ids,label,prob in zip(meta.ids,y,p))
                    for scope,mask in scopes[n][c].items():
                        ctx=dict(n=n,player=PLAYERS[n],condition=c,fold=fold,model=name,scope=scope)
                        rows.append(dict(ctx,all_selected_missing=(int(design.loc[mask].isna().all(axis=1).sum())
                                                                   if used else None),
                                         **score(y[mask],None if p is None else p[mask],reason)))
                        if name==NAMES[0]:
                            for group in [0,1]:
                                g=meta[mask & (y==group)]
                                dates.append(dict(n=n,condition=c,fold=fold,scope=scope,label=group,
                                                  windows=len(g),contributing_games=10*len(g),
                                                  start=g.start.min(),end=g.end.max(),
                                                  within_train_dates=int(g.end.le(cut).sum()),
                                                  straddles_train_end=int((g.start.le(cut)&g.end.gt(cut)).sum())))
            print(f"Scored fold {fold}, {c}",flush=True)
        frames=list(map(pd.DataFrame,(rows,features,dates,probs)))
        save_fold(folder,frames,write_csv)
        all_folds.append(frames)
    combined=[pd.concat(parts,ignore_index=True) for parts in zip(*all_folds)]
    for name,frame in zip(OUTPUTS,combined):
        write_csv(frame,work/(name+".csv"))
    main=combined[0].query("fold==3 and scope=='all'")
    print(main[["player","condition","model","low","high","roc_auc","pr_auc_ap","balanced_accuracy","recall_high"]]
          .to_string(index=False),flush=True)
