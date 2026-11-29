import json,time,uuid,sys
from datetime import datetime,timezone
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from data import load,split,sha
from models import PARAMS,metrics,fit,quality_select,performance_select,permutation

def write(p,rows):pd.DataFrame(rows).to_csv(p,index=False,encoding='utf-8-sig')

def execute(blocks,base,all_features,pool,hours,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'models').mkdir(exist_ok=True);(out/'shap').mkdir(exist_ok=True)
    scores=[];pred=[];selection=[];imp=[];audits=[];inner=[];chosen=[];members=[];timer=time.perf_counter()
    for width,(meta,x,den) in blocks.items():
        for tr,va,a in split(meta,hours=hours):
            key=dict(width=width,fold=a['fold']);audits.append(dict(key,**{k:v for k,v in a.items() if k!='fold'}))
            for role,idx in [('train',tr),('validation',va)]:
                for r in meta.iloc[idx].itertuples():members.append(dict(key,role=role,window_id=r.window_id,label=r.label,start=str(r.start),end=str(r.end),ids=json.dumps(r.ids)))
            print(f"{width}対局 Fold {a['fold']}: 学習{a['train_low']}/{a['train_high']} 評価{a['validation_low']}/{a['validation_high']}（低/高）",flush=True)
            if not len(tr) or not len(va):
                for name in ['A','B','C','D','Majority']:scores.append(dict(key,model=name,status='skip',reason='学習/評価窓なし'))
                continue
            train=x.iloc[tr].reset_index(drop=True);dt=den.iloc[tr].reset_index(drop=True);mt=meta.iloc[tr].reset_index(drop=True);y=mt.label.to_numpy();yt=meta.iloc[va].label.to_numpy()
            # Majority baseline can still be reported with single-class training.
            majority=int(y.mean()>.5);prob=np.full(len(va),float(majority))
            scores.append(dict(key,model='Majority',status='ok',reason='',**metrics(yt,prob)))
            for wid,label,p in zip(meta.iloc[va].window_id,yt,prob):pred.append(dict(key,model='Majority',window_id=wid,label=int(label),probability=p))
            if not a['fit_possible']:
                for name in 'ABCD':scores.append(dict(key,model=name,status='skip',reason='学習期間が単一クラス'))
                continue
            c,quality=quality_select(train,dt,y,pool)
            for r in quality.to_dict('records'):selection.append(dict(key,model='C',**r))
            d,pi,ia,reason=performance_select(mt,train,y)
            for r in ia.to_dict('records'):inner.append(dict(width=width,outer_fold=a['fold'],**r))
            if len(pi):
                for r in pi.groupby('feature').permutation_auc.mean().items():selection.append(dict(key,model='D',feature=r[0],inner_permutation_auc=r[1],selected=r[0] in d,reason=reason))
            else:selection.append(dict(key,model='D',selected=False,reason=reason))
            for name,cols in [('A',base),('B',all_features),('C',c),('D',d)]:
                print(f'  {name}: {len(cols)}特徴量',flush=True)
                if not cols:
                    scores.append(dict(key,model=name,status='skip',reason=reason if name=='D' else '学習内の測定基準に適合する項目なし'));continue
                chosen.append(dict(key,model=name,features=json.dumps(cols)))
                booster=fit(train[cols],y);test=x.iloc[va][cols];p=booster.predict(test,num_threads=1)
                scores.append(dict(key,model=name,status='ok',reason='',features=len(cols),**metrics(yt,p)))
                for wid,label,pp in zip(meta.iloc[va].window_id,yt,p):pred.append(dict(key,model=name,window_id=wid,label=int(label),probability=float(pp)))
                stem=f'w{width}_fold{a["fold"]}_{name}';(out/'models'/f'{stem}.txt').write_text(booster.model_to_string(),encoding='utf8')
                (out/'models'/f'{stem}.json').write_text(json.dumps(dict(features=cols,params=PARAMS,threshold=.5,missing='native NaN',train_windows=meta.iloc[tr].window_id.tolist()),indent=2),encoding='utf8')
                gain=booster.feature_importance(importance_type='gain');pi=permutation(booster,test,yt)
                # LightGBM native TreeSHAP. Last column is expected raw log-odds.
                contributions=booster.predict(test,pred_contrib=True,num_threads=1)
                raw=booster.predict(test,raw_score=True,num_threads=1)
                if not np.allclose(contributions.sum(axis=1),raw,atol=1e-6):raise ValueError('SHAP加算性不一致')
                sh=pd.DataFrame(contributions,columns=[*cols,'expected_log_odds']);sh.insert(0,'window_id',meta.iloc[va].window_id.to_numpy());sh.insert(1,'label',yt);sh.to_csv(out/'shap'/f'{stem}.csv',index=False,encoding='utf-8-sig')
                xx=test.copy();xx.insert(0,'window_id',meta.iloc[va].window_id.to_numpy());xx.to_csv(out/'shap'/f'{stem}_values.csv',index=False,encoding='utf-8-sig')
                for j,f in enumerate(cols):
                    row=pi.set_index('feature').loc[f].to_dict();imp.append(dict(key,model=name,feature=f,gain=float(gain[j]),mean_abs_shap=float(np.abs(contributions[:,j]).mean()),**row))
            # Save at each completed outer fold, preserving partial work if interrupted.
            for fn,rr in [('model_metrics.csv',scores),('predictions.csv',pred),('feature_selection.csv',selection),('feature_importance.csv',imp),('fold_audit.csv',audits),('inner_fold_audit.csv',inner),('selected_features.csv',chosen),('fold_membership.csv',members)]:write(out/fn,rr)
    for fn,rr in [('model_metrics.csv',scores),('predictions.csv',pred),('feature_selection.csv',selection),('feature_importance.csv',imp),('fold_audit.csv',audits),('inner_fold_audit.csv',inner),('selected_features.csv',chosen),('fold_membership.csv',members)]:write(out/fn,rr)
    comparisons=[];frame=pd.DataFrame(scores)
    for width in blocks:
        for fold in (1,2,3):
            z=frame[(frame.width==width)&(frame.fold==fold)&(frame.status=='ok')].set_index('model')
            for a,b in [('B','A'),('C','A'),('D','A'),('D','B')]:
                if a not in z.index or b not in z.index:continue
                for metric in ['roc_auc','pr_auc_ap','balanced_accuracy','f1']:
                    comparisons.append(dict(width=width,fold=fold,contrast=a+'-'+b,metric=metric,difference=z.loc[a,metric]-z.loc[b,metric]))
    write(out/'model_comparison.csv',comparisons)
    from presentation import deliver
    deliver(out,frame,pd.DataFrame(imp))
    (out/'complete.json').write_text(json.dumps(dict(seconds=time.perf_counter()-timer,model_training='completed',files={p.name:sha(p) for p in out.glob('*.csv')}),indent=2),encoding='utf8')
    print('完了:',out,flush=True);return out

def run(c):
    blocks,base,features,pool,hours,receipt=load(c)
    out=Path(c['output'])/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]);out.mkdir(parents=True)
    protocol=dict(inputs=receipt,params=PARAMS,code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
      versions={n:version(n) for n in ('lightgbm','numpy','pandas','scikit-learn')},order_verified=False,full_history_confirmed=False,
      end='2024-07-01 02:00:00',selection='C R5 + training coverage; D inner 2 chronological splits, mean positive block permutation top20',
      split='3 expanding folds on equal counts of observed exploration hours; same boundaries for widths10/20; purge straddlers',
      caveat='全探索期間を過去に分析済み。今回CVも探索的で、未使用の最終評価ではない。')
    (out/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf8')
    return execute(blocks,base,features,pool,hours,out)

if __name__=='__main__':run(json.loads(Path(sys.argv[1]).read_text(encoding='utf8')))
