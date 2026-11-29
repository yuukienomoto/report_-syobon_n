"""Small training-only search, threshold tuning and matched game aggregation."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from models import PARAMS,metrics as original_metrics
from data import split,require

GRID={'lgbm':[{},dict(n_estimators=150,num_leaves=3,max_depth=2,min_child_samples=30,reg_lambda=15.)],
      'logistic':[dict(C=1.),dict(C=.1)]}
THRESHOLDS=(.2,.3,.4,.5,.6,.7,.8)

def metrics(y,p,threshold=.5):
    y=np.asarray(y);p=np.asarray(p);m=original_metrics(y,p);q=p>=threshold
    tn,fp,fn,tp=confusion_matrix(y,q,labels=[0,1]).ravel();lo=tn/(tn+fp) if tn+fp else np.nan;hi=tp/(tp+fn) if tp+fn else np.nan
    m.update(threshold=threshold,accuracy=float((q==y).mean()),balanced_accuracy=(lo+hi)/2 if len(set(y))==2 else np.nan,
             precision=tp/(tp+fp) if tp+fp else np.nan,recall_low=lo,recall_high=hi,f1=2*tp/(2*tp+fp+fn) if tp+fn else np.nan,
             tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),tn_row_fraction=lo,fp_row_fraction=fp/(tn+fp) if tn+fp else np.nan,
             fn_row_fraction=fn/(fn+tp) if fn+tp else np.nan,tp_row_fraction=hi)
    return m

def fit(x,y,family,weighted,config):
    y=np.asarray(y);require(len(set(y))==2,'学習が単一クラス')
    available=x.columns[x.notna().any()].tolist();require(bool(available),'学習側が全特徴量欠損')
    cols=list(x.columns) if family=='lgbm' else available
    weight='balanced' if weighted else None
    if family=='lgbm':est=lgb.LGBMClassifier(**(PARAMS|GRID[family][config]),class_weight=weight)
    else:
        est=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(
            **GRID[family][config],class_weight=weight,solver='lbfgs',max_iter=2000,random_state=29))
    est.fit(x[cols],y)
    return dict(estimator=est,columns=cols,dropped_all_missing=[f for f in x if f not in cols],family=family,weighted=weighted,config=config)

def predict(model,x):return model['estimator'].predict_proba(x[model['columns']])[:,1]

def materialize(meta,x,single,unit,cols):
    if unit=='window':return x[cols].copy(),meta.label.to_numpy(),None
    ids=sum(meta.ids.tolist(),[]);require(len(ids)==len(set(ids)),'1対局モデルで同一対局重複')
    rows=single.loc[ids];labels=np.concatenate([np.repeat(r.label,len(r.ids)) for r in meta.itertuples()])
    require(np.array_equal(rows['label'],labels),'対局と窓の群不一致')
    return rows[cols].copy(),labels,[len(ids) for ids in meta.ids]

def aggregate(p,lengths):
    if lengths is None:return np.asarray(p)
    require(sum(lengths)==len(p),'確率と対局数不一致')
    return np.array([a.mean() for a in np.split(np.asarray(p),np.cumsum(lengths)[:-1])])

def tune_threshold(oof):
    if oof.empty:return .5,pd.DataFrame(), '内側検証不成立: 閾値0.5を維持'
    rows=[]
    for t in THRESHOLDS:
        values=[metrics(g.label,g.probability,t)['balanced_accuracy'] for _,g in oof.groupby('inner_fold')]
        values=[v for v in values if np.isfinite(v)]
        rows.append(dict(threshold=t,mean_balanced_accuracy=np.mean(values) if values else np.nan,valid_folds=len(values)))
    table=pd.DataFrame(rows);ok=table.dropna(subset=['mean_balanced_accuracy'])
    if ok.empty:return .5,table,'両群を含む内側検証なし: 閾値0.5'
    best=ok.mean_balanced_accuracy.max();ties=ok[np.isclose(ok.mean_balanced_accuracy,best,atol=1e-12)]
    t=sorted(ties.threshold,key=lambda v:(abs(v-.5),v))[0]
    return float(t),table,''

def search(meta,x,single,unit,cols,family,weighted):
    audits=[];parts={i:[] for i in range(len(GRID[family]))};evaluations=[]
    for tr,va,a in split(meta,n=2):
        audits.append(a)
        if not a['fit_possible'] or not a['auc_possible']:continue
        tm=meta.iloc[tr];vm=meta.iloc[va]
        xt,yt,_=materialize(tm,x.iloc[tr],single,unit,cols);xv,_,lengths=materialize(vm,x.iloc[va],single,unit,cols)
        for config in parts:
            model=fit(xt,yt,family,weighted,config);p=aggregate(predict(model,xv),lengths)
            evaluations.append(dict(config=config,inner_fold=a['fold'],**metrics(vm.label,p)))
            parts[config].append(pd.DataFrame(dict(inner_fold=a['fold'],window_id=vm.window_id,label=vm.label,probability=p)))
    oof={k:pd.concat(v,ignore_index=True) if v else pd.DataFrame() for k,v in parts.items()}
    table=pd.DataFrame(evaluations);chosen=0;reason='内側検証不成立: 固定設定を維持'
    if len(table):
        rank=table.groupby('config').roc_auc.mean().dropna();chosen=int(rank.idxmax());reason='内側平均ROC-AUC最大。同点は事前の固定設定順'
    return chosen,oof,table,pd.DataFrame(audits),reason

def diagnostic_rows(train,test,ytrain,ytest):
    rows=[]
    for f in train:
        sd=train[f].std();delta=test[f].mean()-train[f].mean()
        r=dict(feature=f,train_missing=train[f].isna().mean(),validation_missing=test[f].isna().mean(),
               train_mean=train[f].mean(),validation_mean=test[f].mean(),mean_shift_train_sd=delta/sd if sd>0 else np.nan)
        for name,x,y in [('train',train,ytrain),('validation',test,ytest)]:
            r[name+'_low_mean']=x.loc[np.asarray(y)==0,f].mean();r[name+'_high_mean']=x.loc[np.asarray(y)==1,f].mean()
            r[name+'_group_difference']=r[name+'_high_mean']-r[name+'_low_mean']
        r['group_difference_reversal']=r['train_group_difference']*r['validation_group_difference']<0
        rows.append(r)
    return rows
