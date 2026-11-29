"""Fold-local quality/performance selection; outer validation is read only for scoring."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix
from data import split
PARAMS=dict(n_estimators=200,num_leaves=7,max_depth=3,min_child_samples=20,learning_rate=.03,
            reg_lambda=5.,objective='binary',random_state=20261129,n_jobs=1,verbosity=-1,
            deterministic=True,force_col_wise=True,use_missing=True,zero_as_missing=False)

def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p);pred=(p>=.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel();both=len(np.unique(y))==2
    low=tn/(tn+fp) if tn+fp else np.nan;high=tp/(tp+fn) if tp+fn else np.nan
    return dict(n=len(y),low=int((y==0).sum()),high=int((y==1).sum()),
      roc_auc=roc_auc_score(y,p) if both else np.nan,pr_auc_ap=average_precision_score(y,p) if both else np.nan,
      balanced_accuracy=(low+high)/2 if both else np.nan,accuracy=float((pred==y).mean()),
      f1=2*tp/(2*tp+fp+fn) if tp+fn and 2*tp+fp+fn else np.nan,
      precision=tp/(tp+fp) if tp+fp else np.nan,recall_high=high,recall_low=low,
      tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),prob_min=float(p.min()),prob_max=float(p.max()),prob_sd=float(p.std()),
      near_constant=bool(np.ptp(p)<.01),metric_note='' if both else '単一クラス: ROC/AP/BAはNaN、存在クラスの再現率等のみ')

def fit(x,y):return lgb.LGBMClassifier(**PARAMS).fit(x,y).booster_

def permutation(model,x,y,repeats=3,seed=29):
    """Block permutation, not IID p-values; ranking/importance is exploratory."""
    if len(np.unique(y))<2:return pd.DataFrame(dict(feature=x.columns,permutation_auc=np.nan,repeats=0))
    base=roc_auc_score(y,model.predict(x,num_threads=1));rng=np.random.default_rng(seed)
    # Fixed five-window chunks retain local adjacency; require two or more chunks.
    blocks=[np.arange(i,min(i+5,len(x))) for i in range(0,len(x),5)]
    if len(blocks)<2:return pd.DataFrame(dict(feature=x.columns,permutation_auc=np.nan,repeats=0))
    orders=[]
    for _ in range(repeats):
        order=rng.permutation(len(blocks))
        if np.array_equal(order,np.arange(len(blocks))):order=np.roll(order,1)
        orders.append(np.concatenate([blocks[i] for i in order]))
    rows=[]
    for f in x:
        drops=[]
        for order in orders:
            xx=x.copy();xx[f]=x[f].to_numpy()[order];drops.append(base-roc_auc_score(y,model.predict(xx,num_threads=1)))
        rows.append(dict(feature=f,permutation_auc=np.mean(drops),permutation_sd=np.std(drops),repeats=len(drops)))
    return pd.DataFrame(rows)

def quality_select(x,den,y,pool):
    rows=[];selected=[]
    for f in x:
        good=f in pool;reason=[] if good else ['R5独立照合の非ゼロ機会未確認']
        for label in (0,1):
            z=x.loc[np.asarray(y)==label,f];dd=den.loc[np.asarray(y)==label,f];valid=z.notna().sum();missing=z.isna().mean() if len(z) else 1.
            opp=dd.median();passed=valid>=10 and missing<=.2 and pd.notna(opp) and opp>=10
            good &= passed
            if not passed:reason.append(f'群{label}:有効>=10・欠損<=.2・機会中央値>=10を満たさない')
            rows.append(dict(feature=f,label=label,valid_n=valid,missing_rate=missing,median_opportunities=opp,measurement_reviewed=f in pool))
        if x[f].nunique(dropna=True)<2:good=False;reason.append('学習側で一定/全欠損')
        if good:selected.append(f)
        for r in rows[-2:]:r.update(selected=bool(good),reason=';'.join(reason) or '両群の測定被覆基準を満たす')
    return selected,pd.DataFrame(rows)

def performance_select(meta,x,y):
    """Selection entirely in the outer training prefix; no outer validation arguments."""
    importance=[];audits=[]
    for tr,va,a in split(meta,n=2):
        a=dict(a,role='inner');audits.append(a)
        if not a['fit_possible'] or not a['auc_possible'] or len(va)<10:continue
        print(f"  D 内側Fold {a['fold']}: {len(tr)}→{len(va)}窓",flush=True)
        booster=fit(x.iloc[tr],np.asarray(y)[tr]);imp=permutation(booster,x.iloc[va],np.asarray(y)[va]);imp['inner_fold']=a['fold'];importance.append(imp)
    if not importance:return [],pd.DataFrame(),pd.DataFrame(audits),'内側で両クラスを含む評価が成立しない'
    imp=pd.concat(importance,ignore_index=True);rank=imp.groupby('feature').permutation_auc.mean().sort_values(ascending=False,kind='stable')
    selected=rank[rank.gt(0)].head(20).index.tolist()
    return selected,imp,pd.DataFrame(audits),'' if selected else '内側平均Permutation AUC低下量>0の項目なし'
